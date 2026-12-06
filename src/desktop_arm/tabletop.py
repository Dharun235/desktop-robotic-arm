"""Language-driven pick and place on a tabletop with the SO-101 + ParaFlex arm in MuJoCo.

    python -m desktop_arm.tabletop "put the toy lion on the brown saucer"
    python -m desktop_arm.tabletop            # interactive: type commands, 'look', 'quit'
    python -m desktop_arm.tabletop --scene animals   # another table (scenes/*.toml)

`TabletopSim` owns the simulated world and runs the modular pipeline (docs/HOW_IT_WORKS.md):
language -> perception (each survey is first split by depth into named segments; a typed
object is matched against those, else found with YOLOE prompts checked by SigLIP2) -> localize
(depth/3D, world frame) -> grounding -> planning -> control (`ArmController`) -> verify.
Objects can also be chosen by clicking a survey image (`select`, `spot`, `command_clicked`):
MobileSAM masks the clicked object and the same stages run from localize on. The web page
(`desktop_arm.web`) offers both.
The only sensors are the wrist camera (RGB-D) and the gripper load. The "side" camera is an
observer view for videos and is never used to decide anything. MuJoCo ground truth
(contacts, final pose) only scores the outcome.

Failure behavior: commands that cannot be grounded or reached raise `ValueError` with a
readable reason before the arm moves; a grasp or placement that fails is reported in
`CommandResult` and leaves the scene as physics left it.
"""

import argparse
import logging
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from math import cos, sin
from pathlib import Path

import mujoco
import numpy as np

from desktop_arm import (
    grounding,
    language,
    localize,
    monitor,
    paraflex,
    perception,
    planning,
    runlog,
)
from desktop_arm.frames import Camera
from desktop_arm.recording import Recorder
from desktop_arm.sim import (
    GRIP_FRICTION,
    REPO_ROOT,
    RESOURCES,
    SO101_JOINTS,
    SO101_PARK,
    ArmController,
    StepHook,
    add_tabletop,
    capture_rgbd,
    render,
    robot_pixels,
    save_ppm,
    viewer_hook,
)

log = logging.getLogger(__name__)

SCANNED_OBJECTS = RESOURCES / "scanned_objects" / "models"  # `make fetch-resources`
SCENES = REPO_ROOT / "scenes"  # what stands on the table; `load_scene`
DEFAULT_SCENE = SCENES / "tabletop.toml"
SURVEY_PIXELS = 960  # YOLOE found the toys at 960 px; small toys were missed at 480
ARM_KEEPOUT = 0.11  # m around the pan axis: the arm base is not an object
# Wrist camera looking down 0.33 m above the table, gripper closed so the fins stay compact.
SURVEY = np.array([0.0, -0.782, 0.291, 1.544, 0.0])
# Shoulder-pan angles of the survey sweep, rad. One view covers |y| < 0.21 m; an object put
# at y = 0.21 m was cut off by the image edge. +-0.45 rad extends cover to |y| < 0.27 m.
SURVEY_PANS = (0.0, 0.45, -0.45)
CAMERA_REACH = 0.25  # m from the pan axis in y: a goal further out is half outside the views
# (a 93 mm bus put at y = 0.246 m was cut by the image edge and could not be checked)
SURVEY_SECONDS = 2.0  # the jaw needs this long to close from fully open; at 1 s the fins
# still hid part of an object
MAX_ATTEMPTS = 3  # tries per command before giving up
MAX_ALIGN = 2  # wrist-camera grasp corrections per attempt
# A depth blob with more than this fraction of its pixels below localize.FLAT_HEIGHT and some
# above it is something standing on a dish: measured, lion on the orange saucer 0.81 low,
# bare saucers 1.00, lone toys 0.05-0.20.
MOSTLY_FLAT = 0.5


@dataclass(frozen=True)
class SceneObject:
    """A scanned household object (Google Scanned Objects, MJCF by kevinzakka, CC-BY 4.0)."""

    name: str
    asset: str  # folder under SCANNED_OBJECTS
    scale: float  # toys are shrunk to fit the 50 mm gripper; dishes to fit the reach
    xy: tuple[float, float]  # relative to the shoulder-pan axis, m
    yaw: float = 0.0
    mass: float = 0.03


def load_scene(scene: str | Path = DEFAULT_SCENE) -> tuple[SceneObject, ...]:
    """Read the objects of a scene file (`scenes/*.toml`, format in `scenes/tabletop.toml`).

    `scene` is a path, or a bare name such as "animals" for `scenes/animals.toml`. Raises
    FileNotFoundError for a missing file and ValueError naming the bad entry otherwise.
    """
    path = Path(scene)
    if path.suffix == "" and path.name == str(scene):
        path = SCENES / f"{scene}.toml"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in SCENES.glob("*.toml")))
        raise FileNotFoundError(f"scene {path} missing; scenes: {known}")
    entries = tomllib.loads(path.read_text()).get("object", [])
    if not entries:
        raise ValueError(f"{path}: no [[object]] entries")
    keys = {field.name for field in fields(SceneObject)}
    layout = []
    for entry in entries:
        unknown = set(entry) - keys
        missing = {"name", "asset", "scale", "xy"} - set(entry)
        if unknown or missing:
            raise ValueError(f"{path}: object {entry.get('name', '?')!r}: unknown keys "
                             f"{sorted(unknown)}, missing {sorted(missing)}")
        layout.append(SceneObject(**{**entry, "xy": tuple(entry["xy"])}))
    names = [obj.name for obj in layout]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: object names repeat: {names}")
    return tuple(layout)


def asset_sizes() -> dict[str, np.ndarray]:
    """Size (x, y, z; mm, scale 1) of every fetched scanned object, to choose a scale."""
    sizes = {}
    for folder in sorted(SCANNED_OBJECTS.iterdir()):
        model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        points = []
        for geom in np.flatnonzero((model.geom_group == 2)
                                   & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points.append(model.mesh_vert[start:start + count]
                          @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
        points = np.concatenate(points)
        sizes[folder.name] = (points.max(axis=0) - points.min(axis=0)) * 1000
    return sizes


DEFAULT_LAYOUT = load_scene()


@dataclass(frozen=True, eq=False)
class View:
    """One survey image: RGB, depth (m), camera pose and the pixels showing the robot."""

    rgb: np.ndarray
    depth: np.ndarray
    camera: Camera
    robot: np.ndarray  # bool, the robot's own pixels: its orange fins were taken for an
    # "orange android", and at the hover pose they hid the object from the detector


@dataclass(frozen=True, eq=False)
class Segment:
    """Something standing on the table in one survey view, found from depth alone, and named."""

    view: int
    pixels: np.ndarray  # (N, 2) row, col
    obj: localize.Object3D  # measured; labelled with its likeliest name
    names: tuple[str, ...]  # SigLIP2 picks from YOLOE's vocabulary, likeliest first
    embedding: object  # SigLIP2 image embedding; typed words are matched against it


@dataclass(frozen=True)
class CommandResult:
    """Outcome of one command. `success` and the measurements are MuJoCo ground truth."""

    success: bool
    summary: str
    grasped: bool
    lifted: bool
    error_mm: float  # final xy distance from the goal (0 when only picking)
    upright: bool
    disturbed_mm: float  # largest shift of any other object
    sensed: bool = True  # the robot's own verdict from gripper load and a camera re-look
    attempts: int = 1
    notes: tuple[str, ...] = ()  # sensed problems, one per failed attempt


def build_scene(layout: tuple[SceneObject, ...] = DEFAULT_LAYOUT) -> tuple[mujoco.MjModel,
                                                                           np.ndarray]:
    """Compile arm, table, objects and a side observer camera; return model and pan xy.

    Each object is a free body named after `SceneObject.name`. Raises FileNotFoundError
    when `make fetch-resources` has not been run.
    """
    if not paraflex.MODEL.exists():
        raise FileNotFoundError(f"{paraflex.MODEL} missing; run `make fetch-resources`")
    spec = mujoco.MjSpec.from_file(str(paraflex.MODEL))
    spec.visual.global_.offwidth = spec.visual.global_.offheight = SURVEY_PIXELS  # renderer
    pan_xy = add_tabletop(spec, "base", SO101_JOINTS[0])
    world = spec.worldbody
    world.add_camera(name="side", pos=[pan_xy[0] + 0.62, -0.42, 0.42],
                     xyaxes=[0.6, 0.8, 0, -0.4, 0.3, 0.87])
    for obj in layout:
        path = SCANNED_OBJECTS / obj.asset / "model.xml"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `make fetch-resources`")
        child = mujoco.MjSpec.from_file(str(path))
        for mesh in child.meshes:
            mesh.scale = [obj.scale] * 3
        body = child.body("model")
        collision = [g for g in body.geoms if g.group == 3]  # group 2 is the visual mesh
        for geom in collision:
            geom.mass = obj.mass / len(collision)
            geom.friction = list(GRIP_FRICTION)
            geom.condim = 4
        x, y = pan_xy + np.array(obj.xy)
        frame = world.add_frame(pos=[x, y, 0.001], quat=[cos(obj.yaw / 2), 0, 0, sin(obj.yaw / 2)])
        attached = frame.attach_body(body, f"{obj.name}/", "")  # prefix keeps mesh names unique
        attached.name = obj.name
        attached.add_freejoint()
    return spec.compile(), pan_xy


class TabletopSim:
    """A live tabletop scene that executes typed commands one after another.

    `on_step(model, data)` runs after every physics step (viewer, dataflow joint states);
    `on_stage(name)` runs when a pipeline or motion stage starts (progress display);
    `on_find(words, i, n, prompt, detection, match)` reports each detector prompt tried while
    finding an object (progress display, see `perception.find`).
    """

    def __init__(self, layout: tuple[SceneObject, ...] = DEFAULT_LAYOUT,
                 on_step: StepHook | None = None,
                 on_stage: Callable[[str], None] | None = None,
                 on_find: Callable[..., None] | None = None,
                 reader: language.TaskReader | None = None,
                 detector: perception.Detector | None = None,
                 verifier: perception.Verifier | None = None,
                 segmenter: perception.Segmenter | None = None):
        self.layout = layout
        self.reader, self.detector, self.verifier = reader, detector, verifier  # lazy if None
        self.segmenter = segmenter
        self.model, self.pan_xy = build_scene(layout)
        self.data = mujoco.MjData(self.model)
        self.arm = ArmController(self.model, self.data, SO101_JOINTS, paraflex.ACTUATOR,
                                 paraflex.SITE, paraflex.FIN_TIP_PAST_TCP, on_step)
        self.on_stage = on_stage or (lambda stage: None)
        self.on_find = on_find
        self.held: tuple[localize.Object3D, int] | None = None  # (as seen, body id)
        self.last_object: str | None = None  # words naming the last object, for "it"
        self.seen: list[localize.Object3D] = []  # objects the last plan used
        self.views: list[View] = []  # last survey
        self.segments: list[Segment] = []  # what stands on the table in those views
        self.clicked: dict[localize.Object3D, tuple[int, np.ndarray]] = {}  # view, pixels
        self.marked: list[tuple[int, np.ndarray, str]] = []  # last look: view, pixels, label
        # What the last command decided at each stage, for display (web page, logs):
        self.task: language.Task | None = None
        self.found: dict[str, perception.Found] = {}  # words -> find result
        self.goal: grounding.Goal | None = None
        self.waypoints: list[planning.Waypoint] = []
        self.aligned_mm: list[float] = []  # wrist-camera offset at each hover look
        self.grip_load: float | None = None  # gripper load after lifting
        self.arm.place_at(SO101_PARK, paraflex.servo_angle(paraflex.MAX_GAP))
        self.arm.settle(300)
        # Ground truth for scoring: each body's origin height resting on the table.
        self.table_z = {self.model.body(o.name).id: float(self.data.xpos[self.model.body(
            o.name).id][2]) for o in layout}

    def survey(self) -> list[View]:
        """Sweep the wrist camera over SURVEY_PANS and keep the images (stage 2 input).

        Moves the arm and closes the gripper; call only with nothing held.
        """
        views = []
        for index, pan in enumerate(SURVEY_PANS):
            pose = SURVEY.copy()
            pose[0] = pan
            self.arm.move(pose, paraflex.SERVO_MIN, SURVEY_SECONDS if index == 0 else 0.8)
            views.append(self._capture())
        self.views, self.segments = views, []
        return views

    def segment(self) -> list[Segment]:
        """Split the survey views into the things standing on the table; measure and name each.

        Depth only: connected pixels above the table, the robot's own pixels removed;
        whatever stands on a dish is split off as its own segment. Each
        segment's SigLIP2 embedding is computed once, so naming it and matching typed words
        later is cheap: 3.1 s for 14 segments in 3 views on an M2, then 0.34 s to score 8
        phrases against all of them.
        """
        self.load_models()
        keepout = [(*self.pan_xy, ARM_KEEPOUT)]
        self.segments = []
        for index, view in enumerate(self.views):
            heights = localize.heights(view.depth, view.camera)
            pieces = []
            for pixels in localize.blobs((heights > localize.MIN_HEIGHT) & ~view.robot):
                tall = heights[pixels[:, 0], pixels[:, 1]] >= localize.FLAT_HEIGHT
                if tall.any() and 1 - tall.mean() > MOSTLY_FLAT:
                    on_top = np.zeros(heights.shape, bool)
                    on_top[pixels[tall, 0], pixels[tall, 1]] = True
                    pieces += [pixels[~tall], *localize.blobs(on_top)]
                else:
                    pieces.append(pixels)
            for pixels in pieces:
                obj = localize.localize(perception.Detection2D("", pixels, 0.0, ""), view.depth,
                                        view.camera, keepout)
                if obj is None:
                    continue
                embedding = self.verifier.embed(view.rgb, pixels)
                names = tuple(self.verifier.names(embedding, self.detector.labels()))
                self.segments.append(Segment(index, pixels, replace(obj, label=names[0]), names,
                                             embedding))
        for obj in self.objects():
            log.info("on the table: %s", runlog.describe(obj))
        return self.segments

    def objects(self) -> list[localize.Object3D]:
        """One object per thing on the table: the segments merged across views, named."""
        merged: list[localize.Object3D] = []
        for seg in sorted(self.segments, key=lambda seg: -len(seg.pixels)):  # least hidden
            if all(not _same_place(seg.obj, obj) for obj in merged):
                merged.append(seg.obj)
        return merged

    def find(self, words: str, text: str) -> localize.Object3D:
        """Stages 2-4 for one object: find `words` in the survey views, then measure it.

        Raises ValueError naming every prompt tried when no detection passes the check.
        """
        self.load_models()
        quick = self._find_segment(words)
        if quick is not None:
            return quick
        names = self.detector.shortlist(words)
        prompts = perception.candidates(words, names,
                                        self.reader.rank(text, [n for n, _ in names]))
        report = None if self.on_find is None else \
            (lambda *step: self.on_find(words, *step))
        found = perception.find(self.detector, self.verifier, words, prompts,
                                [v.rgb for v in self.views], [v.robot for v in self.views],
                                report)
        self.found[words] = found
        log.info("find %r: tried %s; %s", words, ", ".join(found.tried),
                 f"accepted {found.detection.prompt!r} in view {found.view} "
                 f"(match {found.match:.3f})" if found.detection else "nothing passed the check")
        if found.detection is None:
            raise ValueError(f"I can't find the {words} (tried: {', '.join(found.tried)})")
        objects = localize.merge_views([[o for o, _ in self._sightings(
            words, found.detection.prompt)]])
        if not objects:
            raise ValueError(f"the {words} is at the edge of every view; I can't measure it")
        if len(objects) > 1:
            raise ValueError(f"which {words}? I see {len(objects)}: " + ", ".join(
                f"one at ({o.x - self.pan_xy[0]:.2f}, {o.y - self.pan_xy[1]:.2f})"
                for o in objects))
        return objects[0]

    def _find_segment(self, words: str) -> localize.Object3D | None:
        """`words` matched against the segments already seen; None when none clearly is it.

        Clearly = the best SigLIP2 score reaches perception.MIN_MATCH and nothing elsewhere
        reaches LOOK_ALIKE of it; otherwise the detector prompts decide. Measured on the
        default scene: "toy lion" 0.19 on the lion vs <= 0.003 elsewhere, "little plumber
        figure" 0.64 vs 0.004; but "brown saucer" scored 0.85 on the orange saucer and 0.87
        on the brown one, so colour words on look-alikes go to the detector.
        """
        if not self.segments:
            return None
        scores = self.verifier.scores([seg.embedding for seg in self.segments], words)
        top = self.segments[int(np.argmax(scores))]
        same = [_same_place(seg.obj, top.obj) for seg in self.segments]
        best = float(scores.max())
        rival = max((float(sc) for sc, here in zip(scores, same, strict=True) if not here),
                    default=0.0)
        log.info("segments for %r: best %.3f (%s), elsewhere %.3f", words, best, top.obj.label,
                 rival)
        if best < perception.MIN_MATCH or rival >= perception.LOOK_ALIKE * best:
            return None
        chosen = max((seg for seg, here in zip(self.segments, same, strict=True) if here),
                     key=lambda seg: len(seg.pixels))
        obj = replace(chosen.obj, label=words, prompt="")
        self.clicked[obj] = (chosen.view, chosen.pixels)  # looked for again like a click
        detection = perception.Detection2D(words, chosen.pixels, best, "")
        self.found[words] = perception.Found(detection, chosen.view, best,
                                             ("objects already seen",))
        if self.on_find is not None:
            self.on_find(words, 1, 1, "objects already seen", detection, best)
        return obj

    def look(self, named: list[localize.Object3D]) -> list[localize.Object3D]:
        """The `named` objects plus every unnamed object standing on the table (obstacles)."""
        keepout = [(*self.pan_xy, ARM_KEEPOUT)]
        masks = [[] for _ in self.views]
        self.marked = []
        on_dishes = [[] for _ in self.views]  # whatever stands on a named dish is an obstacle
        for obj in named:
            for index, view in enumerate(self.views):
                for pixels in self._masks(obj, index):
                    if obj.kind == "flat":
                        height = localize.heights(view.depth, view.camera)[pixels[:, 0],
                                                                           pixels[:, 1]]
                        on_dish = perception.Detection2D(
                            localize.OBSTACLE, pixels[height >= localize.FLAT_HEIGHT], 0.0, "")
                        pixels = pixels[height < localize.FLAT_HEIGHT]
                        if len(on_dish.pixels):
                            on_dishes[index].append(
                                localize.localize(on_dish, view.depth, view.camera, keepout))
                    masks[index].append(pixels)
                    self.marked.append((index, pixels, obj.label))
        others = localize.merge_views([localize.obstacles(
            v.depth, v.camera, masks[i], v.robot, keepout) + [o for o in on_dishes[i] if o]
            for i, v in enumerate(self.views)])
        others = [o for o in others if all(  # an object one view missed is no obstacle
            np.hypot(o.x - n.x, o.y - n.y) > localize.MERGE_DISTANCE
            for n in named if n.kind != "flat")]
        return named + others

    def frame(self) -> np.ndarray:
        """Side observer view and wrist camera view side by side."""
        return render(self.model, self.data, ("side", "wrist_cam"), 360, 360)

    def plan(self, text: str) -> grounding.Goal:
        """Stages 1-5: ground `text` in a fresh survey. Raises ValueError if it cannot."""
        self._stage("read")
        self.load_models()
        self.task = task = self.reader.read(text, self.last_object)
        self.found = {}
        log.info("command %r read as %s", text, task)
        if self.held is not None and task.obj != self.held[0].label:
            raise ValueError(f"I am holding the {self.held[0].label}; put it down first")
        self._stage("detect")
        # While holding, the survey pose would need the gripper closed on air: reuse the
        # pre-grasp views.
        if self.held is None:
            self.survey()
            self.segment()
        obj = self.held[0] if self.held is not None else self.find(task.obj, text)
        target = self.find(task.target, text) if task.target else None
        if target is not None and np.hypot(target.x - obj.x, target.y - obj.y) < \
                localize.MERGE_DISTANCE:
            raise ValueError(f"the {task.obj} and the {task.target} look like the same object")
        return self._decide(obj, target, lambda seen: grounding.resolve(
            task, seen[0], target and seen[1], seen, planning.MAX_OBJECT_WIDTH))

    def execute(self, goal: grounding.Goal) -> CommandResult:
        """Stages 6-8, one attempt: plan, move while monitoring, check with the camera.

        Sensed problems (no grip after lifting, grip lost while carrying, object not seen at
        the goal) end the attempt early and are returned in `CommandResult.notes`; `sensed`
        is what the robot concluded. The other fields are MuJoCo ground truth, for scoring
        only. Raises ValueError (before moving) if IK fails.
        """
        self._stage("plan")
        holding = self.held is not None
        if holding and not monitor.holding(self._load()):
            self.held = None
            return CommandResult(False, goal.summary, False, False, 0.0, False, 0.0,
                                 sensed=False, notes=("object no longer in the gripper",))
        self.waypoints = waypoints = planning.plan(goal, self.seen, self.arm, self.pan_xy,
                                                   holding)
        self.aligned_mm, self.grip_load = [], None
        log.info("planned %d waypoints: %s", len(waypoints),
                 " ".join(dict.fromkeys(w.stage for w in waypoints)))
        if not holding:
            goal, waypoints, problem = self._align(goal, waypoints)
            if problem is not None:
                return CommandResult(False, goal.summary, False, False, 0.0, True, 0.0,
                                     sensed=False, notes=(problem,))
        body = self.held[1] if holding else self._body_at(goal.obj)
        others = [self.model.body(o.name).id for o in self.layout if
                  self.model.body(o.name).id != body]
        before = {b: self.data.xpos[b][:2].copy() for b in others}
        rest_z = self.table_z[body]
        grasped = lifted = holding
        problem = None
        watch = None  # drop check, active while the object is carried
        outer = self.arm.on_step

        def step_hook(model: mujoco.MjModel, data: mujoco.MjData) -> None:
            if outer is not None:
                outer(model, data)
            if watch is not None:
                watch()

        self.arm.on_step = step_hook
        try:
            for index, step in enumerate(waypoints):
                if index == 0 or waypoints[index - 1].stage != step.stage:
                    self._stage(step.stage)
                watch = monitor.drop_watch(self._load) if step.stage in ("carry", "place") \
                    else None
                self.arm.move(step.joints, step.grip, step.seconds)
                if step.stage == "grasp":
                    grasped = paraflex.jaw_contacts(self.model, self.data, body) == 2
                elif step.stage == "lift":
                    lifted = float(self.data.xpos[body][2]) - rest_z > 0.02
                    self.grip_load = self._load()
                    log.info("grasp: jaw contacts %s, lifted %s, grip load %.3f", grasped,
                             lifted, self.grip_load)
                    if not monitor.holding(self.grip_load):
                        problem = "grasp missed: no gripper load after lifting"
                        break
        except monitor.GraspLost as error:
            problem = str(error)
        finally:
            self.arm.on_step = outer
        if problem is not None:
            log.warning("problem: %s", problem)
        if goal.place_xy is None or problem is not None:
            self.held = (goal.obj, body) if problem is None else None
            return CommandResult(grasped and lifted and problem is None, goal.summary, grasped,
                                 lifted, 0.0, True, self._max_shift(before),
                                 sensed=problem is None, notes=(problem,) if problem else ())
        self.held = None
        self._stage("check")
        self.survey()
        self.seen = [o for o, _ in self._sightings(goal.obj.label, goal.obj.prompt)] \
            if goal.obj.prompt else self._sightings_at(goal)
        sensed = monitor.find_placed(goal, self.seen) is not None
        final = self.data.xpos[body]
        error = float(np.hypot(*(final[:2] - goal.place_xy))) * 1000
        upright = bool(self.data.xmat[body].reshape(3, 3)[2, 2] > 0.95)
        # Body origin is the object's base; on a dish it may sink below the rim height.
        resting = rest_z - 0.003 < float(final[2]) < rest_z + goal.support_top + 0.006
        shift = self._max_shift(before, exclude=goal)
        success = grasped and lifted and upright and resting and error < 10 and shift < 5
        return CommandResult(success, goal.summary, grasped, lifted, round(error, 1),
                             upright and resting, shift, sensed=sensed,
                             notes=() if sensed else ("not seen at the goal after placing",))

    def command(self, text: str) -> CommandResult:
        """Closed loop: look, plan, act, check; on a sensed problem recover and try again.

        Up to MAX_ATTEMPTS attempts, each from a fresh camera look. Refusals (ValueError from
        grounding or planning) are raised, not retried.
        """
        return self._retry(lambda attempt: self.plan(text))

    def select(self, view: int, points: list[tuple[int, int, bool]]
               ) -> tuple[localize.Object3D, list[str]]:
        """The object clicked at `points` (row, col, keep) in survey view `view`, and names.

        MobileSAM masks it (keep=False points cut parts away), stage 3 measures it, SigLIP2
        suggests names; the first name becomes its label. ValueError when it cannot be measured.
        """
        self.load_models()
        shown = self.views[view]
        pixels = self.segmenter.mask(shown.rgb, points, shown.robot)
        obj = localize.localize(perception.Detection2D("object", pixels, 1.0, ""), shown.depth,
                                shown.camera, [(*self.pan_xy, ARM_KEEPOUT)]) \
            if len(pixels) else None
        if obj is None:
            raise ValueError("I can't measure that: nothing standing on the table there, or it "
                             "is cut off by the image edge")
        names = self.verifier.names(self.verifier.embed(shown.rgb, pixels),
                                    self.detector.labels())
        obj = replace(obj, label=names[0])
        self.clicked[obj] = (view, pixels)
        log.info("clicked view %d at %s: %d pixels, names %s; %s", view, points, len(pixels),
                 names, runlog.describe(obj))
        return obj, names

    def spot(self, view: int, row: int, col: int) -> tuple[float, float] | None:
        """World (x, y) of a clicked pixel showing bare table, or None if something is there."""
        shown = self.views[view]
        point = shown.camera.to_world(shown.camera.back_project(shown.depth)[row, col])
        return None if point[2] > localize.MIN_HEIGHT else (float(point[0]), float(point[1]))

    def plan_clicked(self, obj: localize.Object3D | None, target: localize.Object3D | None,
                     xy: tuple[float, float] | None) -> grounding.Goal:
        """Stages 3-5 for clicked choices: `obj` (None = the one held) on `target` or at `xy`."""
        self.task, self.found = None, {}
        if self.held is not None and obj is not None:
            raise ValueError(f"I am holding the {self.held[0].label}; put it down first")
        obj = obj or (self.held[0] if self.held is not None else None)
        if obj is None:
            raise ValueError("click the object to pick first")
        if target is not None and np.hypot(target.x - obj.x, target.y - obj.y) < \
                localize.MERGE_DISTANCE:
            raise ValueError(f"the {obj.label} and the {target.label} look like the same object")
        return self._decide(obj, target, lambda seen: grounding.place_at(
            seen[0], target and seen[1], xy, seen, planning.MAX_OBJECT_WIDTH))

    def _decide(self, obj: localize.Object3D, target: localize.Object3D | None,
                ground: Callable[[list[localize.Object3D]], grounding.Goal]) -> grounding.Goal:
        """Stages 3 and 5: measure everything on the table, then `ground` it into a goal."""
        self._stage("measure")
        self.seen = self.look([o for o in (obj, target) if o is not None])
        for seen in self.seen:
            log.info("measured %s", runlog.describe(seen))
        self._stage("decide")
        self.goal = goal = ground(self.seen)
        log.info("goal: %s, place at %s on a %.0f mm support", goal.summary,
                 goal.place_xy and f"({goal.place_xy[0]:.3f}, {goal.place_xy[1]:.3f})",
                 goal.support_top * 1000)
        if goal.place_xy is not None and \
                abs(goal.place_xy[1] - self.pan_xy[1]) + goal.obj.size / 2 > CAMERA_REACH:
            raise ValueError(f"{goal.summary} would put it outside what the camera can check")
        self.last_object = goal.obj.label
        return goal

    def command_clicked(self, obj: localize.Object3D | None, target: localize.Object3D | None,
                        xy: tuple[float, float] | None) -> CommandResult:
        """`command` for clicked choices: retries re-find the objects where they were seen."""
        def goal(attempt: int) -> grounding.Goal:
            nonlocal obj, target
            if attempt > 1:
                self.survey()
                obj, target = self._relocate(obj), target and self._relocate(target)
            return self.plan_clicked(obj, target, xy)

        return self._retry(goal)

    def _retry(self, goal_for: Callable[[int], grounding.Goal]) -> CommandResult:
        """Plan with `goal_for(attempt)` and execute, up to MAX_ATTEMPTS; log the outcome."""
        notes: list[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            log.info("attempt %d of %d", attempt, MAX_ATTEMPTS)
            try:
                result = self.execute(goal_for(attempt))
            except ValueError as error:
                log.warning("refused: %s", error)
                raise
            notes += [f"attempt {attempt}: {note}" for note in result.notes]
            if result.sensed:
                break
            self._recover()
        result = replace(result, attempts=attempt, notes=tuple(notes))
        log.info("result: %s", _report(result).replace("\n", ";"))
        return result

    def look_wrist(self, obj: localize.Object3D) -> list[localize.Object3D]:
        """Where `obj` is now, from the current pose: the blob standing on the table nearest it.

        Depth only, robot pixels masked: at the hover pose YOLOE missed a toy lion it had
        found from the survey pose, while the depth blob was clear. Oblique close view:
        trust the position, not the footprint.
        """
        view = self._capture()
        # Above dish height, so a toy touching or inside a dish is its own blob.
        low = localize.heights(view.depth, view.camera) < localize.FLAT_HEIGHT
        found = localize.obstacles(view.depth, view.camera, [], view.robot | low)
        return [replace(o, label=obj.label, prompt=obj.prompt) for o in found]

    def _capture(self) -> View:
        """Wrist camera RGB-D with the robot's own pixels marked."""
        rgb, depth, camera = capture_rgbd(self.model, self.data, "wrist_cam", SURVEY_PIXELS)
        return View(rgb, depth, camera,
                    robot_pixels(self.model, self.data, "wrist_cam", "base", SURVEY_PIXELS))

    def _sightings(self, words: str, prompt: str) -> list[tuple[localize.Object3D, float]]:
        """`prompt` detections in the survey views passing the check, measured, with scores.

        Every detection, not only the best per view, so a look-alike is not missed. Sightings
        are grouped per object (MERGE_DISTANCE); objects whose best check is under LOOK_ALIKE
        of the best object's are dropped as different things.
        """
        found = []
        for view in self.views:
            for detection in self.detector.detect(view.rgb, [prompt], view.robot, label=words,
                                                  every=True):
                match = self.verifier.match(view.rgb, detection.pixels, words)
                if match < perception.MIN_MATCH:
                    continue
                obj = localize.localize(detection, view.depth, view.camera,
                                        [(*self.pan_xy, ARM_KEEPOUT)])
                if obj is not None:
                    found.append((obj, match))
        best_of = [max(m for p, m in found if np.hypot(p.x - o.x, p.y - o.y)
                       < localize.MERGE_DISTANCE) for o, _ in found]
        best = max(best_of, default=0.0)
        return [hit for hit, own in zip(found, best_of, strict=True)
                if own >= perception.LOOK_ALIKE * best]

    def _masks(self, obj: localize.Object3D, index: int) -> list[np.ndarray]:
        """Pixel masks of `obj` in survey view `index`: its detector prompt, its click mask,
        or for a clicked object in another view MobileSAM at where it stands."""
        view = self.views[index]
        if obj.prompt:
            return [d.pixels for d in self.detector.detect(view.rgb, [obj.prompt], view.robot,
                                                            label=obj.label)]
        clicked = self.clicked.get(obj)
        if clicked is not None and clicked[0] == index:
            return [clicked[1]]
        pixels = self._mask_at(view, obj)
        return [pixels] if len(pixels) else []

    def _mask_at(self, view: View, obj: localize.Object3D) -> np.ndarray:
        """MobileSAM mask at where `obj` stands in `view`; empty when it is out of view.

        A flat object is prompted on a ring inside its rim: its centre may hold another object.
        """
        if obj.kind == "flat":
            ring = 0.3 * obj.size
            places = [(obj.x + dx, obj.y + dy, obj.top) for dx, dy in
                      ((ring, 0), (-ring, 0), (0, ring), (0, -ring))]
        else:
            places = [(obj.x, obj.y, (obj.base + obj.top) / 2)]
        pixels = [view.camera.project(np.array(p)) for p in places]
        points = [(r, c, True) for r, c in (p for p in pixels if p is not None)
                  if not view.robot[r, c]]
        return self.segmenter.mask(view.rgb, points, view.robot) if points \
            else np.zeros((0, 2), int)

    def _sightings_at(self, goal: grounding.Goal) -> list[localize.Object3D]:
        """A clicked object looked for at its goal in every survey view (MobileSAM there)."""
        x, y = goal.place_xy
        return self._seen_at(replace(goal.obj, x=x, y=y, base=goal.support_top,
                                     top=goal.support_top + goal.obj.height))

    def _relocate(self, obj: localize.Object3D) -> localize.Object3D:
        """A clicked object found again in a fresh survey near where it was last seen."""
        found = monitor.find_target(obj, localize.merge_views([self._seen_at(obj)]))
        if found is None:
            raise ValueError(f"I lost the {obj.label}; click it again")
        return found

    def _seen_at(self, obj: localize.Object3D) -> list[localize.Object3D]:
        """`obj` measured in each survey view from a MobileSAM mask at where it should be."""
        found = []
        for view in self.views:
            pixels = self._mask_at(view, obj)
            seen = localize.localize(perception.Detection2D(obj.label, pixels, 1.0, ""),
                                     view.depth, view.camera, [(*self.pan_xy, ARM_KEEPOUT)]) \
                if len(pixels) else None
            if seen is not None:
                found.append(seen)
        return found

    def load_models(self) -> None:
        """Load the language model, detector, checker and segmenter on first use (25 s)."""
        self.reader = self.reader or language.TaskReader()
        self.detector = self.detector or perception.Detector()
        self.verifier = self.verifier or perception.Verifier()
        self.segmenter = self.segmenter or perception.Segmenter()

    def _align(self, goal: grounding.Goal, waypoints: list[planning.Waypoint]
               ) -> tuple[grounding.Goal, list[planning.Waypoint], str | None]:
        """Hover above the target and correct the grasp from the wrist camera.

        Moves to the first (hover) waypoint, finds the target in the wrist view and re-plans
        from the seen position until it is within ALIGN_TOLERANCE (at most MAX_ALIGN
        re-plans). Returns the corrected goal, the remaining waypoints and a problem or None.
        """
        self._stage("approach")
        for _ in range(MAX_ALIGN + 1):
            hover = waypoints[0]
            self.arm.move(hover.joints, hover.grip, hover.seconds)
            self._stage("align")
            seen = monitor.find_target(goal.obj, self.look_wrist(goal.obj))
            if seen is None:
                log.warning("align: the %s is not in the wrist view", goal.obj.label)
                return goal, waypoints, f"the {goal.obj.label} is not in the wrist camera view"
            offset = np.hypot(seen.x - goal.obj.x, seen.y - goal.obj.y)
            self.aligned_mm.append(float(offset) * 1000)
            log.info("align: wrist camera sees the %s %.1f mm off", goal.obj.label,
                     offset * 1000)
            if offset < monitor.ALIGN_TOLERANCE:
                return goal, waypoints[1:], None
            goal = replace(goal, obj=replace(goal.obj, x=seen.x, y=seen.y))
            waypoints = planning.plan(goal, self.seen, self.arm, self.pan_xy, False)
        return goal, waypoints, f"the {goal.obj.label} keeps moving (wrist camera)"

    def _load(self) -> float:
        """Gripper servo load (the sim stand-in for the STS3215 present-load register)."""
        return float(self.data.actuator_force[self.arm.tool])

    def _stage(self, name: str) -> None:
        """Log a pipeline stage and pass it to the `on_stage` hook."""
        log.info("stage %s", name)
        self.on_stage(name)

    def _recover(self) -> None:
        """After a failed attempt: open the gripper and park clear of the objects."""
        self._stage("recover")
        opened = paraflex.servo_angle(paraflex.MAX_GAP)
        self.arm.move(self.arm.arm_q, opened, 0.6)
        self.arm.move(SO101_PARK, opened, 1.2)
        self.held = None

    def _body_at(self, obj: localize.Object3D) -> int:
        """Ground-truth body nearest a seen object (for measuring the outcome only)."""
        ids = [self.model.body(o.name).id for o in self.layout]
        return min(ids, key=lambda b: np.hypot(*(self.data.xpos[b][:2] - (obj.x, obj.y))))

    def _max_shift(self, before: dict[int, np.ndarray],
                   exclude: grounding.Goal | None = None) -> float:
        """Largest xy shift (mm) of the other objects; a placed-on support may move 3 mm."""
        shifts = []
        for body, xy in before.items():
            shift = float(np.hypot(*(self.data.xpos[body][:2] - xy))) * 1000
            on_support = exclude is not None and exclude.support_top > 0 and \
                np.hypot(*(xy - exclude.place_xy)) < 0.01
            shifts.append(max(0.0, shift - 3) if on_support else shift)
        return round(max(shifts, default=0.0), 1)


def _same_place(a: localize.Object3D, b: localize.Object3D) -> bool:
    """Two sightings of one thing: same kind, footprint centres within MERGE_DISTANCE."""
    return a.kind == b.kind and np.hypot(a.x - b.x, a.y - b.y) < localize.MERGE_DISTANCE


def _report(result: CommandResult) -> str:
    """One-line PASS/FAIL report."""
    return (f"{'PASS' if result.success else 'FAIL'} {result.summary}: grasped={result.grasped}"
            f" lifted={result.lifted} error={result.error_mm} mm upright={result.upright}"
            f" others moved {result.disturbed_mm} mm, attempts={result.attempts}"
            + "".join(f"\n  {note}" for note in result.notes))


def _progress(words: str, i: int, n: int, prompt: str,
              detection: perception.Detection2D | None, match: float) -> None:
    """Print one `perception.find` try as a progress bar line."""
    if detection is None:
        state = "not seen"
    else:
        verdict = "PASS" if match >= perception.MIN_MATCH else "reject"
        state = f"seen ({detection.score:.2f}), check {match:.3f} {verdict}"
    print(f"  finding the {words} [{'#' * i}{'-' * (n - i)}] {i}/{n} '{prompt}': {state}",
          flush=True)


def main() -> int:
    """CLI: run commands from arguments, or an interactive prompt when none are given."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commands", nargs="*", help='e.g. "put the red cube on the white plate"')
    parser.add_argument("--viewer", action="store_true", help="watch live (needs mjpython)")
    parser.add_argument("--save-frames", type=Path, help="directory for a frame per command")
    parser.add_argument("--record", type=Path, help="write an MP4 with captions, e.g. demo.mp4")
    parser.add_argument("--scene", default=DEFAULT_SCENE,
                        help="scene name in scenes/ (e.g. animals) or a .toml path")
    parser.add_argument("--assets", action="store_true",
                        help="list the scanned objects a scene can use, with sizes, and exit")
    args = parser.parse_args()
    if args.assets:
        for name, size in asset_sizes().items():
            print(f"{name:45s} {size[0]:4.0f} x {size[1]:4.0f} x {size[2]:4.0f} mm at scale 1")
        return 0
    print(f"log: {runlog.start('tabletop')}")
    window = recorder = None
    sim = TabletopSim(load_scene(args.scene), on_find=_progress)
    hooks = []
    if args.viewer:
        from mujoco import viewer

        window = viewer.launch_passive(sim.model, sim.data)
        hooks.append(viewer_hook(window))
    if args.record:
        recorder = Recorder(sim.model, args.record, ("side", "wrist_cam"), 400)
        hooks.append(recorder.hook)
        recorder.hook(sim.model, sim.data)
    if hooks:
        def run_hooks(model: mujoco.MjModel, data: mujoco.MjData) -> None:
            for hook in hooks:
                hook(model, data)

        sim.arm.on_step = run_hooks
    interactive = not args.commands
    commands = iter(args.commands) if args.commands else iter(lambda: input("arm> "), "quit")
    if interactive:
        print("Type a command ('look' lists objects, 'quit' exits).")
    failures = 0
    for index, text in enumerate(commands):
        if text.strip() == "look":
            if sim.held is None:
                sim.survey()
            sim.segment()
            print("\n".join(f"  {runlog.describe(obj)}" for obj in sim.objects()))
            continue
        if recorder:
            recorder.caption(f"> {text}")
            recorder.hold(1.5)
        try:
            result = sim.command(text)
        except ValueError as error:
            print(f"cannot: {error}")
            if recorder:
                recorder.caption(f"> {text}\nrefused: {error}")
                recorder.hold(3.0)
            failures += 1
            continue
        print(_report(result))
        if recorder:
            recorder.caption(f"> {text}\n{'PASS' if result.success else 'FAIL'}: "
                             f"{result.summary}, error {result.error_mm} mm")
            recorder.hold(1.5)
        failures += not result.success
        if args.save_frames:
            save_ppm(args.save_frames / f"{index:02d}.ppm", sim.frame())
    if window is not None:
        window.close()
    if recorder:
        print(f"video: {recorder.close()}")
    return 1 if failures and not interactive else 0


if __name__ == "__main__":
    raise SystemExit(main())
