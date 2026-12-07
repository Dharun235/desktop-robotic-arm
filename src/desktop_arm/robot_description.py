"""Write the ParaFlex arm's URDF, SRDF and meshes for MoveIt, from the MuJoCo model.

The MJCF (`paraflex.MODEL`) stays the one source of truth: links, joints, limits, meshes and
the frames of the grasp point and wrist camera are read from the compiled model, so the two
can never drift apart. The soft Fin Ray fins are folded into their jaw at rest, since MoveIt
plans with rigid links. Self-collision pairs MoveIt may skip are found by sampling poses in
MuJoCo, as the MoveIt Setup Assistant does.

    python -m desktop_arm.robot_description          # writes resources/moveit/
"""

import argparse
import struct
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from desktop_arm import paraflex, scene
from desktop_arm.paths import RESOURCES

OUT = RESOURCES / "moveit"
LINKS = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper",
         "paraflex_left_jaw", "paraflex_right_jaw")
JAW, MIMIC = "paraflex_left_jaw", "paraflex_right_jaw"  # MJCF couples them 1:1 by equality
# STS3215 no-load speed 0.222 s per 60 deg at 7.4 V (Feetech datasheet) = 4.7 rad/s.
JOINT_SPEED = 4.7  # rad/s
SAMPLES = 10_000  # random poses for the self-collision matrix, the Setup Assistant default
ALWAYS = 0.95  # pairs touching in more than this share of poses are never checked


def _pose(pos: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """4x4 transform from a position and a 3x3 (or flat 9) rotation."""
    out = np.eye(4)
    out[:3, :3] = np.asarray(mat).reshape(3, 3)
    out[:3, 3] = pos
    return out


def _quat_pose(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """4x4 transform from a position and a MuJoCo (w, x, y, z) quaternion."""
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, float))
    return _pose(pos, mat)


def _origin(parent: ET.Element, pose: np.ndarray) -> None:
    """Add a URDF <origin> (xyz + fixed-axis roll-pitch-yaw) for a 4x4 transform."""
    rot = pose[:3, :3]
    pitch = np.arcsin(-np.clip(rot[2, 0], -1, 1))
    if abs(np.cos(pitch)) > 1e-9:
        roll, yaw = np.arctan2(rot[2, 1], rot[2, 2]), np.arctan2(rot[1, 0], rot[0, 0])
    else:  # gimbal lock: fold yaw into roll
        roll, yaw = np.arctan2(-rot[1, 2], rot[1, 1]), 0.0
    ET.SubElement(parent, "origin", xyz=" ".join(f"{v:.9g}" for v in pose[:3, 3]),
                  rpy=f"{roll:.9g} {pitch:.9g} {yaw:.9g}")


def _write_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a binary STL of a triangle mesh."""
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    with path.open("wb") as out:
        out.write(b"\0" * 80 + struct.pack("<I", len(faces)))
        for n, t in zip(normal, tri, strict=True):
            out.write(struct.pack("<12fH", *n, *t.ravel(), 0))


def _link_of(model: mujoco.MjModel) -> np.ndarray:
    """Index into LINKS of the link each body belongs to (fins fold into their jaw), or -1."""
    link = np.full(model.nbody, -1)
    for body in range(model.nbody):
        walk = body
        while walk and model.body(walk).name not in LINKS:
            walk = model.body_parentid[walk]
        if model.body(walk).name in LINKS:
            link[body] = LINKS.index(model.body(walk).name)
    return link


def _collides(model: mujoco.MjModel, geom: int) -> bool:
    """True for geoms MuJoCo collides (the meshes in group 3), not visuals or fin capsules."""
    return bool(model.geom_contype[geom] | model.geom_conaffinity[geom])


def urdf(model: mujoco.MjModel, mesh_dir: Path, jaw_speed: float) -> str:
    """URDF text for the arm as installed (`scene.installed`); meshes go to `mesh_dir`.

    The root link `world` is MuJoCo's world and carries the table and riser, so MoveIt
    avoids them and Foxglove draws them. Meshes are referenced by absolute file:// URI, which
    robot_state_publisher, MoveIt and Foxglove all resolve without a ROS package.
    `jaw_speed` is the jaw slide limit, m/s.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)  # camera poses are not set by mj_kinematics
    link_of = _link_of(model)
    world = {name: _pose(data.body(name).xpos, data.body(name).xmat) for name in LINKS}
    robot = ET.Element("robot", name="so101_paraflex")
    _mount(model, ET.SubElement(robot, "link", name="world"))
    mount = ET.SubElement(robot, "joint", name="world_joint", type="fixed")
    _origin(mount, world["base"])
    ET.SubElement(mount, "parent", link="world")
    ET.SubElement(mount, "child", link="base")
    written = set()
    for index, name in enumerate(LINKS):
        link = ET.SubElement(robot, "link", name=name)
        body = model.body(name)
        inertial = ET.SubElement(link, "inertial")
        _origin(inertial, _quat_pose(body.ipos, body.iquat))
        ET.SubElement(inertial, "mass", value=f"{max(body.mass[0], 1e-4):.9g}")
        ixx, iyy, izz = np.maximum(body.inertia, 1e-9)
        ET.SubElement(inertial, "inertia", ixx=f"{ixx:.9g}", iyy=f"{iyy:.9g}",
                      izz=f"{izz:.9g}", ixy="0", ixz="0", iyz="0")
        for geom in range(model.ngeom):
            if link_of[model.geom_bodyid[geom]] != index or model.geom_type[geom] != 7:
                continue
            collides = _collides(model, geom)
            if not collides and model.geom_group[geom] != 2:
                continue
            mesh = model.geom_dataid[geom]
            file = f"{model.mesh(mesh).name}.stl"
            if file not in written:
                adr, num = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                fadr, fnum = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
                _write_stl(mesh_dir / file, model.mesh_vert[adr:adr + num],
                           model.mesh_face[fadr:fadr + fnum])
                written.add(file)
            pose = np.linalg.inv(world[name]) @ _pose(data.geom_xpos[geom], data.geom_xmat[geom])
            fin = model.body(model.geom_bodyid[geom]).name != name
            # The fins' visual is a deformable skin, not a geom: show their collision meshes.
            kinds = ("collision", "visual") if collides and fin else (
                ("collision",) if collides else ("visual",))
            for kind in kinds:
                element = ET.SubElement(link, kind)
                _origin(element, pose)
                shape = ET.SubElement(element, "geometry")
                ET.SubElement(shape, "mesh", filename=f"file://{mesh_dir.resolve()}/{file}")
    for frame, pose in _frames(model, data, world["gripper"]).items():
        ET.SubElement(robot, "link", name=frame)
        joint = ET.SubElement(robot, "joint", name=f"{frame}_joint", type="fixed")
        _origin(joint, pose)
        ET.SubElement(joint, "parent", link="gripper")
        ET.SubElement(joint, "child", link=frame)
    for name in LINKS[1:]:
        body = model.body(name)
        jid = body.jntadr[0]
        kind = {mujoco.mjtJoint.mjJNT_HINGE: "revolute",
                mujoco.mjtJoint.mjJNT_SLIDE: "prismatic"}[mujoco.mjtJoint(model.jnt_type[jid])]
        joint = ET.SubElement(robot, "joint", name=model.joint(jid).name, type=kind)
        _origin(joint, _quat_pose(body.pos, body.quat))
        ET.SubElement(joint, "parent", link=model.body(body.parentid[0]).name)
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "axis", xyz=" ".join(f"{v:.9g}" for v in model.jnt_axis[jid]))
        low, high = model.jnt_range[jid]
        speed = JOINT_SPEED if kind == "revolute" else jaw_speed
        ET.SubElement(joint, "limit", lower=f"{low:.9g}", upper=f"{high:.9g}",
                      effort="3.35", velocity=f"{speed:.9g}")
        if name == MIMIC:
            ET.SubElement(joint, "mimic", joint=JAW, multiplier="1", offset="0")
    _ros2_control(robot)
    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode")


def _mount(model: mujoco.MjModel, link: ET.Element) -> None:
    """Add the table (a plane in MuJoCo, a thin slab here) and riser boxes to `link`."""
    for name in ("table", "riser"):
        geom = model.geom(name)
        size = 2 * geom.size
        pose = _pose(geom.pos, np.eye(3))
        if geom.type[0] == mujoco.mjtGeom.mjGEOM_PLANE:
            size[2], pose[2, 3] = 0.01, -0.005
        for kind in ("collision", "visual"):
            element = ET.SubElement(link, kind, name=name)
            _origin(element, pose)
            ET.SubElement(ET.SubElement(element, "geometry"), "box",
                          size=" ".join(f"{v:.9g}" for v in size))


def _ros2_control(robot: ET.Element) -> None:
    """Add the <ros2_control> block: MuJoCo runs `scene.OUT` and serves joints and camera.

    The arm joints and the left jaw take position commands (jaw in metres); the right jaw is
    coupled to it by an MJCF equality, so it only reports state.
    """
    control = ET.SubElement(robot, "ros2_control", name="MujocoSystem", type="system")
    hardware = ET.SubElement(control, "hardware")
    ET.SubElement(hardware, "plugin").text = "mujoco_ros2_control/MujocoSystemInterface"
    for name, value in (("mujoco_model", str(scene.OUT)), ("headless", "true"),
                        ("initial_keyframe", "park")):
        ET.SubElement(hardware, "param", name=name).text = value
    for name in (*scene.ARM_JOINTS, JAW, MIMIC):
        joint = ET.SubElement(control, "joint", name=name)
        if name != MIMIC:
            ET.SubElement(joint, "command_interface", name="position")
        ET.SubElement(joint, "state_interface", name="position")
        ET.SubElement(joint, "state_interface", name="velocity")
    camera = ET.SubElement(control, "sensor", name=scene.CAMERA)  # must match the MJCF camera
    for name, value in (("frame_name", f"{scene.CAMERA}_optical"),
                        ("image_topic", f"/{scene.CAMERA}/image_raw"),
                        ("info_topic", f"/{scene.CAMERA}/camera_info")):
        ET.SubElement(camera, "param", name=name).text = value


def _frames(model: mujoco.MjModel, data: mujoco.MjData, gripper: np.ndarray
            ) -> dict[str, np.ndarray]:
    """Fixed frames on the gripper link: the grasp point and the camera's optical frame."""
    site = data.site(paraflex.SITE)
    camera = data.cam(scene.CAMERA)
    # MuJoCo cameras look down -z with y up; ROS optical frames look down +z with y down.
    optical = np.diag([1.0, -1.0, -1.0, 1.0])
    inv = np.linalg.inv(gripper)
    return {"tcp": inv @ _pose(site.xpos, site.xmat),
            f"{scene.CAMERA}_optical": inv @ _pose(camera.xpos, camera.xmat) @ optical}


def skip_pairs(model: mujoco.MjModel, samples: int = SAMPLES, seed: int = 0
               ) -> dict[tuple[str, str], str]:
    """Link pairs MoveIt need not check, with the Setup Assistant's reason for each."""
    link_of = _link_of(model)
    work = paraflex.spec().compile()
    for geom in range(work.ngeom):
        on = _collides(work, geom) and link_of[work.geom_bodyid[geom]] >= 0
        work.geom_contype[geom] = work.geom_conaffinity[geom] = int(on)
    work.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
    data = mujoco.MjData(work)
    rng = np.random.default_rng(seed)
    moving = [work.joint(name).id for name in (*scene.ARM_JOINTS, JAW, MIMIC)]
    seen: Counter[frozenset[str]] = Counter()
    for _ in range(samples):
        data.qpos[:] = work.qpos0
        for jid in moving:
            data.qpos[work.jnt_qposadr[jid]] = rng.uniform(*work.jnt_range[jid])
        data.qpos[work.jnt_qposadr[work.joint(MIMIC).id]] = \
            data.qpos[work.jnt_qposadr[work.joint(JAW).id]]
        mujoco.mj_forward(work, data)
        touching = set()
        for contact in data.contact[:data.ncon]:
            a, b = (link_of[work.geom_bodyid[g]] for g in contact.geom)
            if a != b and contact.dist < 0:
                touching.add(frozenset((LINKS[a], LINKS[b])))
        seen.update(touching)
    adjacent = {frozenset((name, model.body(model.body(name).parentid[0]).name))
                for name in LINKS[1:]}
    adjacent.add(frozenset((JAW, MIMIC)))  # share the gripper link's rack
    pairs = {("base", "world"): "Adjacent"}  # the base stands on the riser
    for i, first in enumerate(LINKS):
        for second in LINKS[i + 1:]:
            pair = frozenset((first, second))
            if pair in adjacent:
                pairs[first, second] = "Adjacent"
            elif seen[pair] == 0:
                pairs[first, second] = "Never"
            elif seen[pair] > ALWAYS * samples:
                pairs[first, second] = "Default"
    return pairs


def srdf(pairs: dict[tuple[str, str], str]) -> str:
    """SRDF: the arm and gripper groups, the park pose and the self-collision pairs to skip."""
    robot = ET.Element("robot", name="so101_paraflex")
    arm = ET.SubElement(robot, "group", name="arm")
    ET.SubElement(arm, "chain", base_link="base", tip_link="tcp")
    gripper = ET.SubElement(robot, "group", name="gripper")
    ET.SubElement(gripper, "joint", name=JAW)
    ET.SubElement(gripper, "joint", name=MIMIC)
    park = ET.SubElement(robot, "group_state", name="park", group="arm")
    for name, value in zip(scene.ARM_JOINTS, scene.PARK, strict=True):
        ET.SubElement(park, "joint", name=name, value=f"{value:.6g}")
    ET.SubElement(robot, "end_effector", name="paraflex", parent_link="tcp",
                  group="gripper", parent_group="arm")
    for (first, second), reason in sorted(pairs.items()):
        ET.SubElement(robot, "disable_collisions", link1=first, link2=second, reason=reason)
    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode")


def write(out: Path = OUT) -> Path:
    """Write so101_paraflex.urdf, .srdf and meshes/ into `out`; returns `out`."""
    # The jaw rack is driven by the same servo: gear = servo rad per m of jaw travel.
    jaw_speed = JOINT_SPEED / paraflex.spec().actuator(paraflex.ACTUATOR).gear[0]
    model = scene.installed()[0].compile()
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    (out / "so101_paraflex.urdf").write_text(urdf(model, out / "meshes", jaw_speed))
    (out / "so101_paraflex.srdf").write_text(srdf(skip_pairs(model)))
    return out


def main() -> int:
    """Write the MoveIt robot description."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    print(write(parser.parse_args().out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
