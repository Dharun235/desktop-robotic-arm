"""The simulated world: the SO-101 + ParaFlex arm on its riser at a table, and what stands on it.

What stands on the table is data (`scenes/*.toml`, format in `scenes/tabletop.toml`).
`write_mjcf` writes the whole world as one MJCF file for `mujoco_ros2_control`, which runs
the physics and serves the joints and the wrist camera to ROS. `OwnBody` draws the arm alone
at given joint readings, so perception can ignore the robot's own pixels.

    python -m desktop_arm.scene --scene animals     # writes resources/moveit/scene.xml
    python -m desktop_arm.scene --assets            # scanned objects with their sizes
"""

import argparse
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, fields
from math import cos, sin
from pathlib import Path

import mujoco
import numpy as np

from desktop_arm import paraflex
from desktop_arm.frames import Camera
from desktop_arm.paths import REPO_ROOT, RESOURCES

SCANNED_OBJECTS = RESOURCES / "scanned_objects" / "models"
SCENES = REPO_ROOT / "scenes"
DEFAULT_SCENE = SCENES / "tabletop.toml"
OUT = RESOURCES / "moveit" / "scene.xml"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JAW_JOINTS = ("paraflex_left_jaw", "paraflex_right_jaw")  # the right jaw follows the left
PARK = np.array([0.0, -1.7, 1.55, 1.0, 0.0])  # folded back, clear of the objects
ARM_RISER = 0.10  # printed block under the arm: the ParaFlex body clears the shoulder link
GRIP_FRICTION = (1.0, 0.02, 0.002)  # sliding, torsional, rolling: printed PLA/TPU contacts
CAMERA = "wrist_cam"
CAMERA_PIXELS = 960  # YOLOE found the toys at 960 px; small toys were missed at 480


@dataclass(frozen=True)
class SceneObject:
    """A thing on the table: a scanned household object or a plain box.

    Scans are Google Scanned Objects (MJCF by kevinzakka, CC-BY 4.0); `asset = "box"` is a
    solid box of `size` (full x, y, z, m) and `color` (RGB, 0-1), for blocks.
    """

    name: str
    asset: str  # folder under SCANNED_OBJECTS, or "box"
    xy: tuple[float, float]  # relative to the shoulder-pan axis, m
    scale: float = 1.0  # toys are shrunk to fit the 50 mm gripper; dishes to fit the reach
    yaw: float = 0.0
    mass: float = 0.03
    size: tuple[float, float, float] | None = None  # box only
    color: tuple[float, float, float] | None = None  # box only


def load(scene: str | Path = DEFAULT_SCENE) -> tuple[SceneObject, ...]:
    """Read the objects of a scene file; `scene` is a path or a bare name such as "animals".

    Raises FileNotFoundError for a missing file and ValueError naming the bad entry otherwise.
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
        missing = {"name", "asset", "xy"} - set(entry)
        if entry.get("asset") == "box":
            missing |= {"size", "color"} - set(entry)
        if unknown or missing:
            raise ValueError(f"{path}: object {entry.get('name', '?')!r}: unknown keys "
                             f"{sorted(unknown)}, missing {sorted(missing)}")
        layout.append(SceneObject(**{**entry, **{key: tuple(entry[key]) for key in
                                                 ("xy", "size", "color") if key in entry}}))
    names = [obj.name for obj in layout]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: object names repeat: {names}")
    return tuple(layout)


def installed() -> tuple[mujoco.MjSpec, np.ndarray]:
    """The arm on its riser at the table with nothing on it, and the pan axis's world xy.

    Mesh and texture paths are made absolute so the spec can be written anywhere.
    """
    spec = paraflex.spec()
    _absolute(spec, paraflex.MODEL.parent)
    spec.option.timestep = 0.002  # stable grasps at a 2 ms step
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 3
    spec.visual.global_.offwidth = spec.visual.global_.offheight = CAMERA_PIXELS
    spec.camera(CAMERA).resolution = [CAMERA_PIXELS, CAMERA_PIXELS]
    spec.body("base").pos = [0, 0, ARM_RISER]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    pan_xy = data.xanchor[model.joint(ARM_JOINTS[0]).id][:2].copy()
    world = spec.worldbody
    world.add_light(pos=[0.15, -0.2, 0.8], dir=[0, 0.25, -1],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01],
                   rgba=[0.32, 0.33, 0.35, 1], friction=[0.6, 0.01, 0.001])
    world.add_geom(name="riser", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.055, 0.05, ARM_RISER / 2],
                   pos=[pan_xy[0] - 0.03, pan_xy[1], ARM_RISER / 2], rgba=[0.2, 0.2, 0.22, 1])
    _jaw_in_metres(spec)
    return spec, pan_xy


def build(layout: Sequence[SceneObject]) -> tuple[mujoco.MjSpec, np.ndarray]:
    """`installed()` plus each object as a free body named after it, and an observer camera.

    The arm starts parked with the jaws open (keyframe "park"). Raises FileNotFoundError when
    `make fetch-resources` has not been run.
    """
    spec, pan_xy = installed()
    world = spec.worldbody
    world.add_camera(name="side", pos=[pan_xy[0] + 0.62, -0.42, 0.42],
                     xyaxes=[0.6, 0.8, 0, -0.4, 0.3, 0.87], resolution=[640, 480])
    for obj in layout:
        x, y = pan_xy + np.array(obj.xy)
        quat = [cos(obj.yaw / 2), 0, 0, sin(obj.yaw / 2)]
        if obj.asset == "box":
            half = np.array(obj.size) / 2 * obj.scale
            body = world.add_body(name=obj.name, pos=[x, y, half[2] + 0.001], quat=quat)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=obj.mass,
                          rgba=[*obj.color, 1], friction=list(GRIP_FRICTION), condim=4)
            body.add_freejoint()
            continue
        path = SCANNED_OBJECTS / obj.asset / "model.xml"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `make fetch-resources`")
        child = mujoco.MjSpec.from_file(str(path))
        _absolute(child, path.parent)
        for mesh in child.meshes:
            mesh.scale = [obj.scale] * 3
        body = child.body("model")
        collision = [g for g in body.geoms if g.group == 3]  # group 2 is the visual mesh
        for geom in collision:
            geom.mass = obj.mass / len(collision)
            geom.friction = list(GRIP_FRICTION)
            geom.condim = 4
        frame = world.add_frame(pos=[x, y, 0.001], quat=quat)
        attached = frame.attach_body(body, f"{obj.name}/", "")  # prefix keeps mesh names unique
        attached.name = obj.name
        attached.add_freejoint()
    model = spec.compile()
    qpos, ctrl = model.qpos0.copy(), np.zeros(model.nu)
    for name, value in zip((*ARM_JOINTS, *JAW_JOINTS),
                           (*PARK, paraflex.JAW_OPEN, paraflex.JAW_OPEN), strict=True):
        qpos[model.joint(name).qposadr[0]] = value
    for name, value in zip((*ARM_JOINTS, JAW_JOINTS[0]), (*PARK, paraflex.JAW_OPEN),
                           strict=True):
        ctrl[model.actuator(name).id] = value
    spec.add_key(name="park", qpos=qpos, ctrl=ctrl)
    return spec, pan_xy


def write_mjcf(layout: Sequence[SceneObject], out: Path = OUT) -> Path:
    """Write the world with `layout` on the table as one MJCF file; returns `out`."""
    spec, _ = build(layout)
    spec.compile()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(spec.to_xml())
    return out


def _absolute(spec: mujoco.MjSpec, folder: Path) -> None:
    """Point the spec's mesh and texture files at absolute paths under `folder`."""
    meshdir = folder / spec.meshdir
    texturedir = folder / spec.texturedir
    for mesh in spec.meshes:
        if mesh.file:  # the fins' meshes are inline vertices
            mesh.file = str(meshdir / mesh.file)
    for texture in spec.textures:
        if texture.file:
            texture.file = str(texturedir / texture.file)
    spec.meshdir = spec.texturedir = ""


def _jaw_in_metres(spec: mujoco.MjSpec) -> None:
    """Drive the jaw slide in metres, as `mujoco_ros2_control` commands a joint's position.

    The upstream actuator takes the servo angle (gear 86.24 rad per m of jaw travel, plus an
    offset); this position actuator has the same stiffness, damping and force limit at the
    jaw, so the dynamics are unchanged. ctrl = jaw slide position, m.
    """
    servo = spec.actuator(paraflex.ACTUATOR)
    gear = servo.gear[0]
    kp, kv = servo.gainprm[0] * gear ** 2, -servo.biasprm[2] * gear ** 2
    force = servo.forcerange[1] * gear
    low, high = spec.joint(JAW_JOINTS[0]).range
    spec.delete(servo)
    jaw = spec.add_actuator()
    jaw.name, jaw.target, jaw.trntype = JAW_JOINTS[0], JAW_JOINTS[0], mujoco.mjtTrn.mjTRN_JOINT
    jaw.set_to_position(kp=kp, kv=kv)
    jaw.ctrlrange, jaw.ctrllimited = [low, high], True
    jaw.forcerange, jaw.forcelimited = [-force, force], True


def capture(model: mujoco.MjModel, data: mujoco.MjData, camera: str, size: int
            ) -> tuple[np.ndarray, np.ndarray, Camera]:
    """Render model camera `camera`: RGB (uint8), true depth (m along the view axis), pose.

    The depth is MuJoCo's ground truth, for tests that score stereo against it.
    """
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


class OwnBody:
    """The robot's own pixels in its camera, drawn from its model at its joint readings.

    Uses the robot as installed (arm, riser, table plane) with nothing on the table: a real
    robot draws its URDF and mount the same way. Only the joint angles its encoders report
    go in; soft parts (the ParaFlex fins) are drawn unbent.
    """

    def __init__(self):
        model = installed()[0].compile()
        self.model, self.data = model, mujoco.MjData(model)
        robot = model.body_rootid[model.body("base").id]
        self.is_robot = np.append(model.body_rootid[model.geom_bodyid] == robot, False)

    def pixels(self, readings: dict[str, float]) -> np.ndarray:
        """Bool (CAMERA_PIXELS square) mask of the robot for joint `readings` by name."""
        for name in (*ARM_JOINTS, *JAW_JOINTS):
            self.data.joint(name).qpos[0] = readings[name]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        # A renderer per call: a kept one returned garbage ids once other sims had rendered
        with mujoco.Renderer(self.model, CAMERA_PIXELS, CAMERA_PIXELS) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(self.data, camera=CAMERA)
            geom = renderer.render()[..., 0]
        return self.is_robot[np.where(geom >= 0, geom, -1)]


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


def main() -> int:
    """Write a scene's MJCF, or list the scanned objects."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", default=DEFAULT_SCENE, help="name in scenes/ or a .toml path")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--assets", action="store_true", help="list scanned objects and exit")
    args = parser.parse_args()
    if args.assets:
        for name, size in asset_sizes().items():
            print(f"{name:45s} {size[0]:4.0f} x {size[1]:4.0f} x {size[2]:4.0f} mm at scale 1")
        return 0
    print(write_mjcf(load(args.scene), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
