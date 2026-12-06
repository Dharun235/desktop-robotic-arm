"""Shared MuJoCo pieces: repo paths, tabletop scene, rendering, RGB-D capture, arm controller.

`ArmController` is the control stage (7) for every simulation in this package: IK pose search
(nearest previous pose, lean and seed fallbacks) and smooth actuator interpolation with a
per-step hook, so a viewer, a logger or a ROS node can observe the state.
"""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import numpy as np

from desktop_arm.frames import Camera
from desktop_arm.ik import solve_ik

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCES = REPO_ROOT / "resources"
SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SO101_PARK = np.array([0.0, -1.7, 1.55, 1.0, 0.0])  # folded back, clear of the objects
ARM_RISER = 0.10  # printed block under the arm: the ParaFlex body clears the shoulder link
GRIP_FRICTION = (1.0, 0.02, 0.002)  # sliding, torsional, rolling: printed PLA/TPU contacts
StepHook = Callable[[mujoco.MjModel, mujoco.MjData], None]


def configure_physics(spec: mujoco.MjSpec) -> None:
    """Set the solver options every scene uses (stable grasps at a 2 ms step)."""
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 3


def pan_axis_xy(spec: mujoco.MjSpec, pan_joint: str) -> np.ndarray:
    """World xy of the shoulder-pan axis, from a throwaway compile of `spec`."""
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return data.xanchor[model.joint(pan_joint).id][:2].copy()


def add_tabletop(spec: mujoco.MjSpec, base: str, pan_joint: str) -> np.ndarray:
    """Raise arm body `base` onto the riser, add light, table and riser; return pan-axis xy."""
    configure_physics(spec)
    spec.body(base).pos = [0, 0, ARM_RISER]
    pan_xy = pan_axis_xy(spec, pan_joint)
    world = spec.worldbody
    world.add_light(pos=[0.15, -0.2, 0.8], dir=[0, 0.25, -1],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01],
                   rgba=[0.32, 0.33, 0.35, 1], friction=[0.6, 0.01, 0.001])
    world.add_geom(name="riser", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.055, 0.05, ARM_RISER / 2],
                   pos=[pan_xy[0] - 0.03, pan_xy[1], ARM_RISER / 2], rgba=[0.2, 0.2, 0.22, 1])
    return pan_xy


def render(model: mujoco.MjModel, data: mujoco.MjData, cameras: Sequence[str],
           height: int = 480, width: int = 480) -> np.ndarray:
    """RGB views from `cameras` side by side; cameras the model lacks are skipped."""
    views = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for camera in cameras:
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
                continue
            renderer.update_scene(data, camera=camera)
            views.append(renderer.render())
    if not views:
        raise ValueError(f"model has none of the cameras {list(cameras)}")
    return np.hstack(views)


def capture_rgbd(model: mujoco.MjModel, data: mujoco.MjData, camera: str,
                 size: int = 480) -> tuple[np.ndarray, np.ndarray, Camera]:
    """Render RGB (uint8), depth (m along the view axis) and the pose of model camera `camera`."""
    cam = model.camera(camera)
    with mujoco.Renderer(model, height=size, width=size) as renderer:
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera)
        depth = renderer.render()
    return rgb, depth, Camera(float(model.cam_fovy[cam.id]), size, size,
                              data.cam_xpos[cam.id].copy(),
                              data.cam_xmat[cam.id].reshape(3, 3).copy())


def robot_pixels(model: mujoco.MjModel, data: mujoco.MjData, camera: str, root: str,
                 size: int = 480) -> np.ndarray:
    """Pixels (bool, size x size) of camera `camera` that show the robot rooted at body `root`.

    The wrist camera sees the gripper at a fixed place for a given jaw opening; on the real
    arm this mask is calibrated once per opening with nothing on the table.
    """
    with mujoco.Renderer(model, height=size, width=size) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        geom = renderer.render()[..., 0]
    robot_root = model.body_rootid[model.body(root).id]
    is_robot = np.append(model.body_rootid[model.geom_bodyid] == robot_root, False)
    return is_robot[np.where(geom >= 0, geom, -1)]


def save_ppm(path: Path, rgb: np.ndarray) -> None:
    """Write an HxWx3 uint8 image as binary PPM (opens in Preview), creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode() + rgb.tobytes())


def viewer_hook(window) -> StepHook:
    """Step hook that syncs a passive viewer every 10 steps at real-time pace."""
    start, steps = perf_counter(), 0

    def hook(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        nonlocal steps
        steps += 1
        if steps % 10 == 0:
            window.sync()
            sleep(max(0.0, start + steps * model.opt.timestep - perf_counter()))

    return hook


class ArmController:
    """Plan IK poses for and drive one arm with position actuators plus one tool actuator.

    Arm actuators must share the joint names. `on_step(model, data)` runs after every
    physics step of `move` / `settle`.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, joints: Sequence[str],
                 tool: str, site: str, tip_offset: float, on_step: StepHook | None = None):
        self.model, self.data = model, data
        self.joints, self.site, self.tip_offset = tuple(joints), site, tip_offset
        self.qpos = np.array([int(model.joint(n).qposadr[0]) for n in joints])
        self.arm_act = np.array([model.actuator(n).id for n in joints])
        self.tool = model.actuator(tool).id
        self.on_step = on_step

    @property
    def arm_q(self) -> np.ndarray:
        """Current arm joint angles."""
        return self.data.qpos[self.qpos].copy()

    def solve(self, position, axes_for_tilt: Callable[[float], Iterable[np.ndarray]],
              tilts: Sequence[float], reference: np.ndarray,
              seeds: Sequence[np.ndarray | None] = (None,),
              reject: Callable[[np.ndarray], bool] | None = None) -> np.ndarray:
        """IK pose for the grip point at `position`, nearest `reference` (max joint change).

        Tries leans in `tilts` order, and per lean the seeds in order (None = current qpos);
        stops at the first (lean, seed) where any jaw axis from `axes_for_tilt(tilt)` works.
        Solutions where `reject(joints)` is true are dropped. Raises ValueError if none.
        """
        saved = self.data.qpos[self.qpos].copy()
        failure = ValueError(f"no IK solution at {np.round(position, 3)}")
        options: list[np.ndarray] = []
        try:
            for tilt in tilts:
                for seed in seeds:
                    self.data.qpos[self.qpos] = saved if seed is None else seed
                    for axis in axes_for_tilt(tilt):
                        try:
                            joints = solve_ik(self.model, self.data, position, axis, tilt,
                                              self.joints, self.site, self.tip_offset)
                        except ValueError as error:
                            failure = error
                            continue
                        if reject is not None and reject(joints):
                            failure = ValueError(f"self-collision at {np.round(position, 3)}")
                            continue
                        options.append(joints)
                    if options:
                        break
                if options:
                    break
        finally:
            self.data.qpos[self.qpos] = saved
        if not options:
            raise failure
        return min(options, key=lambda joints: np.abs(joints - reference).max())

    def place_at(self, joints: np.ndarray, tool: float) -> None:
        """Teleport the arm to `joints` with matching commands (episode start only)."""
        self.data.qpos[self.qpos] = joints
        self.data.ctrl[self.arm_act], self.data.ctrl[self.tool] = joints, tool
        mujoco.mj_forward(self.model, self.data)

    def settle(self, steps: int) -> None:
        """Step physics `steps` times with the current commands."""
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step(self.model, self.data)

    def move(self, joints: np.ndarray, tool: float, seconds: float, settle_steps: int = 100):
        """Smoothstep commands to (`joints`, `tool`) over `seconds`, then settle."""
        initial = self.data.ctrl.copy()
        goal = initial.copy()
        goal[self.arm_act], goal[self.tool] = joints, tool
        steps = max(1, round(seconds / self.model.opt.timestep))
        for step in range(1, steps + 1):
            blend = (step / steps) ** 2 * (3 - 2 * step / steps)
            self.data.ctrl[:] = initial + blend * (goal - initial)
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step(self.model, self.data)
        self.settle(settle_steps)
