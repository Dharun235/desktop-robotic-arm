"""Dataflow node `viewer`: shows everything the arm publishes in Rerun.

One timeline, `sim` (simulated seconds, from each message's `sim_time`). Entities:

- `world/scene/...`: the robot and objects (visual meshes of a replica of the MuJoCo scene,
  posed from `qpos`): ground truth, shown for reference only.
- `world/perceived/table`: what the robot measured on the table (`segments` merged across
  views), boxes named by SigLIP2; `world/perceived/task`: the objects the last command
  measured, with the user's words; `world/goal`: where the object should end up.
- `world/gripper_path`: the gripper's path during the current command.
- `world/wrist_cam`: the wrist camera pose; `.../image` its field of view and image (3D, 2D).
- `survey/view<k>`: the survey images with each segment's box and name.
- `joints/<name>`, `grip_load`: time series; `log`: stages and results.

Env `RERUN_SAVE=<file.rrd>` records to a file instead of spawning the Rerun viewer.

    dora run dataflow/tabletop.yml      # starts this node with the arm
"""

import os

import mujoco
import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from dora import Node

from desktop_arm import paraflex, tabletop
from desktop_arm.dataflow import messages
from desktop_arm.localize import OBSTACLE
from desktop_arm.sim import SO101_JOINTS

VISUAL_GROUPS = (0, 2)  # MuJoCo geom groups drawn: table (0) and visual meshes (2); group 3
# holds the 241 collision meshes and 5 the gripper's contact pads
PERCEIVED = (240, 200, 40)  # boxes of what the robot measured
TASK = (60, 200, 90)  # objects named by the command
GOAL = (70, 140, 255)


class Viewer:
    """Logs dataflow messages to the current Rerun recording."""

    def __init__(self, layout: tuple[tabletop.SceneObject, ...] = tabletop.DEFAULT_LAYOUT):
        self.model, self.pan_xy = tabletop.build_scene(layout)  # the arm builds the same
        self.data = mujoco.MjData(self.model)
        self.bodies = _log_geometry(self.model)
        self.tcp = self.model.site(paraflex.SITE).id
        self.path: list[np.ndarray] = []
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    def handle(self, output: str, value: pa.Array, metadata: dict) -> None:
        """Log one message from the arm node (`messages` describes them)."""
        rr.set_time("sim", duration=metadata.get("sim_time", 0.0))
        if output == "qpos":
            self._pose(value.to_numpy())
        elif output == "joints":
            for name, angle in zip((*SO101_JOINTS, "jaw_m"), value.to_pylist(), strict=True):
                rr.log(f"joints/{name}", rr.Scalars(angle))
            rr.log("grip_load", rr.Scalars(metadata["grip_load"]))
        elif output == "wrist_image":
            _camera("world/wrist_cam", *messages.read_image(value, metadata))
        elif output == "survey_image":
            rgb, _ = messages.read_image(value, metadata)
            rr.log(f"survey/view{metadata['view']}", rr.Image(rgb))
        elif output == "segments":
            self._segments(value.to_pylist())
        elif output == "table":
            _boxes("world/perceived/table", messages.read_objects(value), PERCEIVED)
        elif output == "measured":
            _boxes("world/perceived/task", messages.read_objects(value), TASK)
        elif output == "goal":
            goal = value.to_pylist()[0]
            if np.isnan(goal["x"]):
                rr.log("world/goal", rr.Clear(recursive=False))
            else:
                rr.log("world/goal", rr.Points3D([[goal["x"], goal["y"], goal["support_top"]]],
                                                 radii=0.006, colors=[GOAL],
                                                 labels=[goal["summary"]]))
        elif output == "stage":
            stage = value[0].as_py()
            if stage == "read":
                self.path = []  # a new command
            rr.log("log", rr.TextLog(f"stage: {stage}", level="DEBUG"))
        elif output == "result":
            result = value.to_pylist()[0]
            text = f"{result['command']!r}: {result['summary']}" + "".join(
                f"; {note}" for note in result["notes"])
            if result["error_mm"]:
                text += f" ({result['error_mm']} mm from the goal)"
            rr.log("log", rr.TextLog(text, level="INFO" if result["ok"] else "WARN"))

    def _pose(self, qpos: np.ndarray) -> None:
        """Pose every drawn body from the full state; extend the gripper path."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        for body, entity in self.bodies.items():
            rr.log(entity, rr.Transform3D(translation=self.data.xpos[body],
                                          quaternion=_xyzw(self.data.xquat[body])))
        self.path.append(self.data.site_xpos[self.tcp].copy())
        if len(self.path) > 1:
            rr.log("world/gripper_path", rr.LineStrips3D([self.path], radii=0.0015,
                                                         colors=[GOAL]))

    def _segments(self, rows: list[dict]) -> None:
        """Each segment's box and likeliest name on its survey image."""
        for view in range(len(tabletop.SURVEY_PANS)):  # clear views with none
            mine = [row for row in rows if row["view"] == view]
            rr.log(f"survey/view{view}/segments", rr.Boxes2D(
                mins=[(row["box"][1], row["box"][0]) for row in mine],
                sizes=[(row["box"][3] - row["box"][1], row["box"][2] - row["box"][0])
                       for row in mine],
                labels=[row["names"][0] for row in mine], colors=[PERCEIVED]))


def blueprint(pan_xy: np.ndarray) -> rrb.Blueprint:
    """Layout: 3D world left; wrist camera, survey images, plots and the log right.

    The 3D eye starts where the "side" observer camera is, looking at the workspace (the
    whole 1.2 m floor would otherwise be framed and the toys look tiny).
    """
    eye = rrb.EyeControls3D(position=(pan_xy[0] + 0.62, -0.42, 0.42),
                            look_target=(pan_xy[0] + 0.2, pan_xy[1], 0.0), eye_up=(0, 0, 1))
    return rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial3DView(origin="world", name="world", eye_controls=eye),
        rrb.Vertical(
            rrb.Horizontal(rrb.Spatial2DView(origin="world/wrist_cam/image", name="wrist camera"),
                           rrb.TextLogView(origin="log", name="log")),
            rrb.Horizontal(*(rrb.Spatial2DView(origin=f"survey/view{k}", name=f"survey {k}")
                             for k in range(len(tabletop.SURVEY_PANS)))),
            rrb.Horizontal(rrb.TimeSeriesView(origin="joints", name="joints"),
                           rrb.TimeSeriesView(origin="grip_load", name="grip load")),
            row_shares=[2, 2, 1]),
        column_shares=[3, 2]), rrb.TimePanel(timeline="sim"), collapse_panels=True)


def _log_geometry(model: mujoco.MjModel) -> dict[int, str]:
    """Log the visual geoms once (static), each under its body; return body id -> entity."""
    bodies: dict[int, str] = {}
    for geom in range(model.ngeom):
        if model.geom_group[geom] not in VISUAL_GROUPS:
            continue
        body = int(model.geom_bodyid[geom])
        name = model.body(body).name or f"body{body}"
        bodies.setdefault(body, f"world/scene/{name}")
        entity = f"{bodies[body]}/geom{geom}"
        rr.log(entity, rr.Transform3D(translation=model.geom_pos[geom],
                                      quaternion=_xyzw(model.geom_quat[geom])), static=True)
        rr.log(entity, _shape(model, geom), static=True)
    return bodies


def _shape(model: mujoco.MjModel, geom: int) -> object:
    """Rerun archetype for one geom in its own frame."""
    kind, size, colour = model.geom_type[geom], model.geom_size[geom], _colour(model, geom)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        faces = model.mesh_face[model.mesh_faceadr[mesh]:
                                model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        return rr.Mesh3D(vertex_positions=model.mesh_vert[start:start + count],
                         triangle_indices=faces, albedo_factor=colour)
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return rr.Boxes3D(half_sizes=[size], colors=[colour], fill_mode="solid")
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        half = size[:2] if size[0] > 0 else (0.5, 0.5)  # 0 = infinite plane
        return rr.Boxes3D(half_sizes=[(*half, 0.0)], colors=[colour], fill_mode="solid")
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return rr.Cylinders3D(lengths=[2 * size[1]], radii=[size[0]], colors=[colour],
                              fill_mode="solid")
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return rr.Capsules3D(lengths=[2 * size[1]], radii=[size[0]], colors=[colour],
                             translations=[(0, 0, -size[1])])
    return rr.Ellipsoids3D(half_sizes=[size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID
                                       else [size[0]] * 3], colors=[colour], fill_mode="solid")


def _colour(model: mujoco.MjModel, geom: int) -> tuple[int, int, int, int]:
    """RGBA 0-255: the material's, or its texture's mean colour when textured."""
    rgba = model.geom_rgba[geom]
    material = model.geom_matid[geom]
    if material >= 0:
        rgba = model.mat_rgba[material]
        texture = model.mat_texid[material].max()
        if texture >= 0:
            start = model.tex_adr[texture]
            size = model.tex_height[texture] * model.tex_width[texture] * \
                model.tex_nchannel[texture]
            pixels = model.tex_data[start:start + size].reshape(-1, model.tex_nchannel[texture])
            rgba = np.append(pixels[:, :3].mean(axis=0) / 255, rgba[3])
    return tuple(int(round(255 * float(v))) for v in rgba)


def _boxes(entity: str, found: list, colour: tuple[int, int, int]) -> None:
    """Measured objects as boxes: footprint width x length turned by yaw, base to top."""
    rr.log(entity, rr.Boxes3D(
        centers=[(o.x, o.y, (o.base + o.top) / 2) for o in found],
        half_sizes=[(o.width / 2, o.length / 2, max(o.top - o.base, 0.002) / 2) for o in found],
        rotation_axis_angles=[rr.RotationAxisAngle((0, 0, 1), radians=o.yaw) for o in found],
        labels=["" if o.label == OBSTACLE else o.label for o in found], colors=[colour],
        show_labels=True))


def _camera(entity: str, rgb: np.ndarray, camera) -> None:
    """A camera in 3D: pose, pinhole (MuJoCo looks along -z, image up = +y) and image."""
    rr.log(entity, rr.Transform3D(translation=camera.position, mat3x3=camera.rotation))
    focal = float(camera.height / 2 / np.tan(np.radians(camera.fovy_deg) / 2))  # square px
    intrinsics = [[focal, 0.0, camera.width / 2], [0.0, focal, camera.height / 2],
                  [0.0, 0.0, 1.0]]
    rr.log(f"{entity}/image", rr.Pinhole(image_from_camera=intrinsics,
                                         resolution=[camera.width, camera.height],
                                         image_plane_distance=0.05,
                                         camera_xyz=rr.ViewCoordinates.RUB))
    rr.log(f"{entity}/image", rr.Image(rgb))


def _xyzw(wxyz: np.ndarray) -> list[float]:
    """MuJoCo quaternion (w, x, y, z) -> Rerun (x, y, z, w)."""
    return [float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0])]


def main() -> int:
    """Open Rerun (or a recording file) and log every message until the dataflow stops."""
    rr.init("desktop_arm")
    if os.environ.get("RERUN_SAVE"):
        rr.save(os.environ["RERUN_SAVE"])
    else:
        rr.spawn()
    viewer = Viewer(tabletop.load_scene(os.environ.get("SCENE", tabletop.DEFAULT_SCENE)))
    rr.send_blueprint(blueprint(viewer.pan_xy))
    for event in Node():
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            viewer.handle(event["id"], event["value"], event["metadata"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
