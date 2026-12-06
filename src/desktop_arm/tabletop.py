"""Language-driven pick and place on a tabletop with the SO-101 + ParaFlex arm in MuJoCo.

    python -m desktop_arm.tabletop "put the red cube on the white plate"
    python -m desktop_arm.tabletop            # interactive: type commands, 'look', 'quit'

`TabletopSim` owns the simulated world and runs the modular pipeline (docs/ARCHITECTURE.md):
language -> perception -> localize (depth/3D, world frame) -> grounding -> planning -> control
(`ArmController`) -> verify. The only sensors are the wrist camera (RGB-D) and the gripper
load. The "side" camera is an observer view for videos and is never used to decide anything.
MuJoCo ground truth (contacts, final pose) only scores the outcome.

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
from desktop_arm.recording import Recorder
from desktop_arm.sim import (
    GRIP_FRICTION,
    SO101_JOINTS,
    SO101_PARK,
    ArmController,
    StepHook,
    add_tabletop,
    capture_rgbd,
    render,
    save_ppm,
    viewer_hook,
)

# Orange is deep: a lit (0.95, 0.5, 0.08) surface was detected as yellow.
RGBA = {"red": (0.85, 0.12, 0.10, 1), "orange": (0.90, 0.30, 0.02, 1),
        "yellow": (0.95, 0.85, 0.10, 1), "green": (0.15, 0.70, 0.20, 1),
        "blue": (0.10, 0.30, 0.90, 1), "purple": (0.55, 0.20, 0.75, 1),
        "white": (0.95, 0.95, 0.95, 1)}
ARM_KEEPOUT = 0.11  # m around the pan axis: the arm base is not an object
# Wrist camera looking down 0.33 m above the table, gripper closed so the fins stay out of
# view. Measured on DEFAULT_LAYOUT: all 6 objects found, positions within 0.3 mm.
SURVEY = np.array([0.0, -0.782, 0.291, 1.544, 0.0])
# Shoulder-pan angles of the survey sweep, rad. One view covers |y| < 0.21 m; an object put
# at y = 0.21 m was cut off by the image edge. +-0.45 rad extends cover to |y| < 0.27 m.
SURVEY_PANS = (0.0, 0.45, -0.45)
SURVEY_SECONDS = 2.0  # the jaw needs this long to close from fully open; at 1 s the fins
# still hid the yellow cylinder's top (seen as a block, 5.5 mm off)
MAX_ATTEMPTS = 3  # tries per command before giving up
MAX_ALIGN = 2  # wrist-camera grasp corrections per attempt


@dataclass(frozen=True)
class SceneObject:
    """A graspable or flat object. size: box half extents or (radius, half height)."""

    name: str
    color: str
    kind: str  # MuJoCo primitive: "box" or "cylinder"
    size: tuple[float, ...]
    xy: tuple[float, float]  # relative to the shoulder-pan axis, m
    yaw: float = 0.0
    mass: float = 0.02


DEFAULT_LAYOUT = (
    SceneObject("red_cube", "red", "box", (0.015, 0.015, 0.015), (0.20, -0.07), 0.3),
    SceneObject("blue_cube", "blue", "box", (0.0125, 0.0125, 0.0125), (0.25, 0.03)),
    SceneObject("yellow_cylinder", "yellow", "cylinder", (0.014, 0.0225), (0.17, 0.07)),
    SceneObject("green_cylinder", "green", "cylinder", (0.012, 0.0175), (0.26, -0.03)),
    SceneObject("white_plate", "white", "cylinder", (0.04, 0.0015), (0.20, 0.15), mass=0.1),
    SceneObject("purple_plate", "purple", "cylinder", (0.035, 0.0015), (0.15, -0.17), mass=0.1),
)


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

    Raises FileNotFoundError when `make fetch-resources` has not been run.
    """
    if not paraflex.MODEL.exists():
        raise FileNotFoundError(f"{paraflex.MODEL} missing; run `make fetch-resources`")
    spec = mujoco.MjSpec.from_file(str(paraflex.MODEL))
    pan_xy = add_tabletop(spec, "base", SO101_JOINTS[0])
    world = spec.worldbody
    world.add_camera(name="side", pos=[pan_xy[0] + 0.62, -0.42, 0.42],
                     xyaxes=[0.6, 0.8, 0, -0.4, 0.3, 0.87])
    for obj in layout:
        half_height = obj.size[-1]
        x, y = pan_xy + np.array(obj.xy)
        body = world.add_body(name=obj.name, pos=[x, y, half_height],
                              quat=[cos(obj.yaw / 2), 0, 0, sin(obj.yaw / 2)])
        body.add_freejoint()
        geom_type = {"box": mujoco.mjtGeom.mjGEOM_BOX,
                     "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}[obj.kind]
        body.add_geom(type=geom_type, size=[*obj.size, 0][:3], mass=obj.mass,
                      rgba=RGBA[obj.color], friction=list(GRIP_FRICTION), condim=4)
    return spec.compile(), pan_xy


class TabletopSim:
    """A live tabletop scene that executes typed commands one after another.

    `on_step(model, data)` runs after every physics step (viewer, ROS joint states);
    `on_stage(name)` runs when a pipeline or motion stage starts (ROS action feedback).
    """

    def __init__(self, layout: tuple[SceneObject, ...] = DEFAULT_LAYOUT,
                 on_step: StepHook | None = None,
                 on_stage: Callable[[str], None] | None = None):
        self.layout = layout
        self.model, self.pan_xy = build_scene(layout)
        self.data = mujoco.MjData(self.model)
        self.arm = ArmController(self.model, self.data, SO101_JOINTS, paraflex.ACTUATOR,
                                 paraflex.SITE, paraflex.FIN_TIP_PAST_TCP, on_step)
        self.on_stage = on_stage or (lambda stage: None)
        self.held: tuple[localize.Object3D, int] | None = None  # (as seen, body id)
        self.last_ref: language.Ref | None = None
        self.seen: list[localize.Object3D] = []  # objects the last plan used
        self.arm.place_at(SO101_PARK, paraflex.servo_angle(paraflex.MAX_GAP))
        self.arm.settle(300)

    def look(self) -> list[localize.Object3D]:
        """Stages 2-4: sweep the wrist camera over SURVEY_PANS and fuse the views (world frame).

        Moves the arm and closes the gripper; call only with nothing held.
        """
        views = []
        for index, pan in enumerate(SURVEY_PANS):
            pose = SURVEY.copy()
            pose[0] = pan
            self.arm.move(pose, paraflex.SERVO_MIN, SURVEY_SECONDS if index == 0 else 0.8)
            rgb, depth, camera = capture_rgbd(self.model, self.data, "wrist_cam")
            found = perception.detect(rgb, localize.above_table(depth, camera))
            views.append(localize.localize(found, depth, camera, [(*self.pan_xy, ARM_KEEPOUT)]))
        return localize.merge_views(views)

    def frame(self) -> np.ndarray:
        """Side observer view and wrist camera view side by side."""
        return render(self.model, self.data, ("side", "wrist_cam"), 360, 360)

    def plan(self, text: str, llm: str | None = None) -> grounding.Goal:
        """Stages 1-5: ground `text` in the current view. Raises ValueError if it cannot."""
        self.on_stage("detect")
        # While holding, the survey pose would need the gripper closed on air: reuse the
        # pre-grasp view.
        seen = self.look() if self.held is None else self.seen
        try:
            task = language.parse(text, self.last_ref)
        except ValueError:
            if llm is None:
                raise
            task = language.parse_with_llm(text, [o.label for o in seen], llm)
        goal = grounding.resolve(task, seen, planning.MAX_OBJECT_WIDTH)
        self.seen = seen
        if self.held is not None and goal.obj is not self.held[0]:
            raise ValueError(f"I am holding the {self.held[0].label}; put it down first")
        self.last_ref = language.Ref(goal.obj.color, goal.obj.kind)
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
        rest_z = float(self.data.xpos[body][2])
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
        self.seen = self.look()
        sensed = monitor.find_placed(goal, self.seen) is not None
        final = self.data.xpos[body]
        error = float(np.hypot(*(final[:2] - goal.place_xy))) * 1000
        upright = bool(self.data.xmat[body].reshape(3, 3)[2, 2] > 0.95)
        resting = abs(float(final[2]) - (goal.support_top + goal.obj.height / 2)) < 0.006
        shift = self._max_shift(before, exclude=goal)
        success = grasped and lifted and upright and resting and error < 10 and shift < 5
        return CommandResult(success, goal.summary, grasped, lifted, round(error, 1),
                             upright and resting, shift, sensed=sensed,
                             notes=() if sensed else ("not seen at the goal after placing",))

    def command(self, text: str, llm: str | None = None) -> CommandResult:
        """Closed loop: look, plan, act, check; on a sensed problem recover and try again.

        Up to MAX_ATTEMPTS attempts, each from a fresh camera look. Refusals (ValueError from
        grounding or planning) are raised, not retried.
        """
        notes: list[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result = self.execute(self.plan(text, llm))
            notes += [f"attempt {attempt}: {note}" for note in result.notes]
            if result.sensed:
                break
            self._recover()
        return replace(result, attempts=attempt, notes=tuple(notes))

    def look_wrist(self) -> list[localize.Object3D]:
        """Stages 2-4 from the current pose (oblique: trust positions and heights, not kind)."""
        rgb, depth, camera = capture_rgbd(self.model, self.data, "wrist_cam")
        return localize.localize(perception.detect(rgb, localize.above_table(depth, camera)),
                                 depth, camera)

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
            seen = monitor.find_target(goal.obj, self.look_wrist())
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


def main() -> int:
    """CLI: run commands from arguments, or an interactive prompt when none are given."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commands", nargs="*", help='e.g. "put the red cube on the white plate"')
    parser.add_argument("--llm", help="Ollama model for free-form phrasing, e.g. qwen2.5:1.5b")
    parser.add_argument("--viewer", action="store_true", help="watch live (needs mjpython)")
    parser.add_argument("--save-frames", type=Path, help="directory for a frame per command")
    parser.add_argument("--record", type=Path, help="write an MP4 with captions, e.g. demo.mp4")
    args = parser.parse_args()
    window = recorder = None
    sim = TabletopSim()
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
            print("\n".join(f"  {d.label:14s} at ({d.x:.3f}, {d.y:.3f}) top {d.top * 1000:.0f} mm"
                            f" width {d.width * 1000:.0f} mm" for d in sim.look()))
            continue
        if recorder:
            recorder.caption(f"> {text}")
            recorder.hold(1.5)
        try:
            result = sim.command(text, args.llm)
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
