"""Language-driven pick and place on a tabletop with the SO-101 + ParaFlex arm in MuJoCo.

    python -m desktop_arm.tabletop "put the toy lion on the brown saucer"
    python -m desktop_arm.tabletop            # interactive: type commands, 'look', 'quit'

`TabletopSim` owns the simulated world and runs the modular pipeline (docs/ARCHITECTURE.md):
language -> perception (find each named object: YOLOE prompts checked by SigLIP2) -> localize
(depth/3D, world frame) -> grounding -> planning -> control (`ArmController`) -> verify.
The only sensors are the wrist camera (RGB-D) and the gripper load. The "side" camera is an
observer view for videos and is never used to decide anything. MuJoCo ground truth
(contacts, final pose) only scores the outcome.

Failure behavior: commands that cannot be grounded or reached raise `ValueError` with a
readable reason before the arm moves; a grasp or placement that fails is reported in
`CommandResult` and leaves the scene as physics left it.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import cos, sin
from pathlib import Path

import mujoco
import numpy as np

from desktop_arm import grounding, language, localize, monitor, paraflex, perception, planning
from desktop_arm.frames import Camera
from desktop_arm.recording import Recorder
from desktop_arm.sim import (
    GRIP_FRICTION,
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

SCANNED_OBJECTS = RESOURCES / "scanned_objects" / "models"  # `make fetch-resources`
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


@dataclass(frozen=True)
class SceneObject:
    """A scanned household object (Google Scanned Objects, MJCF by kevinzakka, CC-BY 4.0)."""

    name: str
    asset: str  # folder under SCANNED_OBJECTS
    scale: float  # toys are shrunk to fit the 50 mm gripper; dishes to fit the reach
    xy: tuple[float, float]  # relative to the shoulder-pan axis, m
    yaw: float = 0.0
    mass: float = 0.03


DEFAULT_LAYOUT = (
    SceneObject("bus", "SCHOOL_BUS", 1.0, (0.20, -0.07)),  # 32 x 98 x 38 mm
    SceneObject("mario", "Nintendo_Mario_Action_Figure", 0.5, (0.25, 0.03)),  # 32 x 27 x 51
    SceneObject("lion", "Schleich_Lion_Action_Figure", 0.6, (0.27, -0.12), 0.5),  # 69 x 25 x 42
    SceneObject("android", "Android_Figure_Orange", 0.6, (0.17, 0.07)),  # 40 x 28 x 49
    SceneObject("orange_saucer", "Cole_Hardware_Saucer_Glazed_6", 0.55, (0.19, 0.16), mass=0.1),
    SceneObject("brown_saucer", "Ecoforms_Plant_Saucer_S14MOCHA", 0.55, (0.15, -0.17),
                mass=0.1),
)


@dataclass(frozen=True, eq=False)
class View:
    """One survey image: RGB, depth (m), camera pose and the pixels showing the robot."""

    rgb: np.ndarray
    depth: np.ndarray
    camera: Camera
    robot: np.ndarray  # bool, the robot's own pixels: its orange fins were taken for an
    # "orange android", and at the hover pose they hid the object from the detector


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

    `on_step(model, data)` runs after every physics step (viewer, ROS joint states);
    `on_stage(name)` runs when a pipeline or motion stage starts (ROS action feedback);
    `on_find(words, i, n, prompt, detection, match)` reports each detector prompt tried while
    finding an object (progress display, see `perception.find`).
    """

    def __init__(self, layout: tuple[SceneObject, ...] = DEFAULT_LAYOUT,
                 on_step: StepHook | None = None,
                 on_stage: Callable[[str], None] | None = None,
                 on_find: Callable[..., None] | None = None,
                 reader: language.TaskReader | None = None,
                 detector: perception.Detector | None = None,
                 verifier: perception.Verifier | None = None):
        self.layout = layout
        self.reader, self.detector, self.verifier = reader, detector, verifier  # lazy if None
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
        self.views = views
        return views

    def find(self, words: str, text: str) -> localize.Object3D:
        """Stages 2-4 for one object: find `words` in the survey views, then measure it.

        Raises ValueError naming every prompt tried when no detection passes the check.
        """
        self._load_models()
        names = self.detector.shortlist(words)
        prompts = perception.candidates(words, names,
                                        self.reader.rank(text, [n for n, _ in names]))
        report = None if self.on_find is None else \
            (lambda *step: self.on_find(words, *step))
        found = perception.find(self.detector, self.verifier, words, prompts,
                                [v.rgb for v in self.views], [v.robot for v in self.views],
                                report)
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

    def look(self, named: list[localize.Object3D]) -> list[localize.Object3D]:
        """The `named` objects plus every unnamed object standing on the table (obstacles)."""
        keepout = [(*self.pan_xy, ARM_KEEPOUT)]
        masks = [[] for _ in self.views]
        on_dishes = [[] for _ in self.views]  # whatever stands on a named dish is an obstacle
        for obj in named:
            for index, view in enumerate(self.views):
                for d in self.detector.detect(view.rgb, [obj.prompt], view.robot, label=obj.label):
                    pixels = d.pixels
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
        self.on_stage("read")
        self._load_models()
        task = self.reader.read(text, self.last_object)
        if self.held is not None and task.obj != self.held[0].label:
            raise ValueError(f"I am holding the {self.held[0].label}; put it down first")
        self.on_stage("detect")
        # While holding, the survey pose would need the gripper closed on air: reuse the
        # pre-grasp views.
        if self.held is None:
            self.survey()
        obj = self.held[0] if self.held is not None else self.find(task.obj, text)
        target = self.find(task.target, text) if task.target else None
        if target is not None and np.hypot(target.x - obj.x, target.y - obj.y) < \
                localize.MERGE_DISTANCE:
            raise ValueError(f"the {task.obj} and the {task.target} look like the same object")
        seen = self.look([o for o in (obj, target) if o is not None])
        goal = grounding.resolve(task, seen[0], target and seen[1], seen,
                                 planning.MAX_OBJECT_WIDTH)
        if goal.place_xy is not None and \
                abs(goal.place_xy[1] - self.pan_xy[1]) + goal.obj.size / 2 > CAMERA_REACH:
            raise ValueError(f"{goal.summary} would put it outside what the camera can check")
        self.seen = seen
        self.last_object = goal.obj.label
        return goal

    def execute(self, goal: grounding.Goal) -> CommandResult:
        """Stages 6-8, one attempt: plan, move while monitoring, check with the camera.

        Sensed problems (no grip after lifting, grip lost while carrying, object not seen at
        the goal) end the attempt early and are returned in `CommandResult.notes`; `sensed`
        is what the robot concluded. The other fields are MuJoCo ground truth, for scoring
        only. Raises ValueError (before moving) if IK fails.
        """
        self.on_stage("plan")
        holding = self.held is not None
        if holding and not monitor.holding(self._load()):
            self.held = None
            return CommandResult(False, goal.summary, False, False, 0.0, False, 0.0,
                                 sensed=False, notes=("object no longer in the gripper",))
        waypoints = planning.plan(goal, self.seen, self.arm, self.pan_xy, holding)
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
                    self.on_stage(step.stage)
                watch = monitor.drop_watch(self._load) if step.stage in ("carry", "place") \
                    else None
                self.arm.move(step.joints, step.grip, step.seconds)
                if step.stage == "grasp":
                    grasped = paraflex.jaw_contacts(self.model, self.data, body) == 2
                elif step.stage == "lift":
                    lifted = float(self.data.xpos[body][2]) - rest_z > 0.02
                    if not monitor.holding(self._load()):
                        problem = "grasp missed: no gripper load after lifting"
                        break
        except monitor.GraspLost as error:
            problem = str(error)
        finally:
            self.arm.on_step = outer
        if goal.place_xy is None or problem is not None:
            self.held = (goal.obj, body) if problem is None else None
            return CommandResult(grasped and lifted and problem is None, goal.summary, grasped,
                                 lifted, 0.0, True, self._max_shift(before),
                                 sensed=problem is None, notes=(problem,) if problem else ())
        self.held = None
        self.on_stage("check")
        self.survey()
        self.seen = [o for o, _ in self._sightings(goal.obj.label, goal.obj.prompt)]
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
        notes: list[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result = self.execute(self.plan(text))
            notes += [f"attempt {attempt}: {note}" for note in result.notes]
            if result.sensed:
                break
            self._recover()
        return replace(result, attempts=attempt, notes=tuple(notes))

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

    def _load_models(self) -> None:
        """Load the language model, detector and checker on first use (about 25 s)."""
        self.reader = self.reader or language.TaskReader()
        self.detector = self.detector or perception.Detector()
        self.verifier = self.verifier or perception.Verifier()

    def _align(self, goal: grounding.Goal, waypoints: list[planning.Waypoint]
               ) -> tuple[grounding.Goal, list[planning.Waypoint], str | None]:
        """Hover above the target and correct the grasp from the wrist camera.

        Moves to the first (hover) waypoint, finds the target in the wrist view and re-plans
        from the seen position until it is within ALIGN_TOLERANCE (at most MAX_ALIGN
        re-plans). Returns the corrected goal, the remaining waypoints and a problem or None.
        """
        self.on_stage("approach")
        for _ in range(MAX_ALIGN + 1):
            hover = waypoints[0]
            self.arm.move(hover.joints, hover.grip, hover.seconds)
            self.on_stage("align")
            seen = monitor.find_target(goal.obj, self.look_wrist(goal.obj))
            if seen is None:
                return goal, waypoints, f"the {goal.obj.label} is not in the wrist camera view"
            offset = np.hypot(seen.x - goal.obj.x, seen.y - goal.obj.y)
            if offset < monitor.ALIGN_TOLERANCE:
                return goal, waypoints[1:], None
            goal = replace(goal, obj=replace(goal.obj, x=seen.x, y=seen.y))
            waypoints = planning.plan(goal, self.seen, self.arm, self.pan_xy, False)
        return goal, waypoints, f"the {goal.obj.label} keeps moving (wrist camera)"

    def _load(self) -> float:
        """Gripper servo load (the sim stand-in for the STS3215 present-load register)."""
        return float(self.data.actuator_force[self.arm.tool])

    def _recover(self) -> None:
        """After a failed attempt: open the gripper and park clear of the objects."""
        self.on_stage("recover")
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
    args = parser.parse_args()
    window = recorder = None
    sim = TabletopSim(on_find=_progress)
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
            sim.survey()
            sim._load_models()
            print("\n".join(f"  {d.label:8s} at ({d.x:.3f}, {d.y:.3f}) top {d.top * 1000:.0f} mm"
                            f" {d.width * 1000:.0f} x {d.length * 1000:.0f} mm"
                            for d in sim.look([])))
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
