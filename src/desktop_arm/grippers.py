"""Compare three SO-101 end effectors on the same pick-and-place set in MuJoCo.

Grippers (all on the same 100 mm riser, same STS3215 arm actuators):
- paraflex: upstream ParaFlex MJCF (parallel jaws, compliant TPU Fin Ray fins, wrist camera).
- robonine: Robonine parallel gripper, converted from its upstream URDF. Its CAD-density link
  masses are replaced by the SO-101 masses (ParaFlex model) plus 225 g for the gripper
  (170 g printed assembly per spec + 55 g servo). Hard printed fingers (the Fin Ray remix
  only swaps the fingers).
- suction: the ParaFlex model with the jaws removed and a 30 mm cup on the TCP, driven by a
  MuJoCo adhesion actuator (15 N: 30 mm cup at -50 kPa is ~35 N, halved for leaks).

Each gripper tries each object: hover, descend, grip, lift 50 mm, carry 100 mm sideways,
place, release, retreat. A grasp that the hardware could not make (object wider than the
stroke, too low for the fingers, no flat top for the cup) is reported as infeasible instead
of simulated, because MuJoCo adhesion has no notion of seal area.

Pass: object lifted > 20 mm, placed within 10 mm, orientation changed < 15 degrees.
"""

import argparse
import re
from dataclasses import dataclass
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from desktop_arm import chess_sim, paraflex
from desktop_arm.sim import (
    GRIP_FRICTION,
    RESOURCES,
    SO101_JOINTS,
    ArmController,
    add_tabletop,
    render,
    save_ppm,
)

PICK = np.array([0.20, -0.05])  # object start, relative to the shoulder-pan axis
PLACE = np.array([0.20, 0.05])
LIFT, CLEARANCE = 0.05, 0.008
TILTS = tuple(np.radians(t) for t in (0, 10, -10, 20, -20))  # approach lean fallbacks
CUP_RADIUS = 0.015
SUCTION_N = 15.0  # 30 mm cup at -50 kPa is ~35 N, halved for leaks
ROBONINE_GRIPPER_KG = 0.225  # 170 g printed assembly per spec + 55 g servo
ROBONINE_STROKE = 0.0375  # per jaw, m
_CLAMP_ORIGINS = {"clamp_1": (-0.0451, -0.3407, -0.034), "clamp_2": (0.0799, -0.3429, -0.0318)}
ROBONINE_JOINTS = ("base_link_to_link1", "link1_to_link2", "link2_to_link3",
                   "link3_to_link4", "link4_to_link5")


@dataclass(frozen=True)
class Gripper:
    """One end effector: how to build it and how to drive it.

    site: IK frame (approach = site z, jaw travel = site y); tip_offset: grip point beyond the
    site along the approach. max_gap: widest jaw opening (m). min_grip_z: lowest grip point
    height above the table (fingers must clear it). finger_length: usable finger length above
    the grip point (the gripper body must stay above the object). fingers: body-name
    substrings that count as gripping contacts.
    """

    name: str
    joints: tuple[str, ...]
    base: str
    site: str
    tip_offset: float
    kind: str  # "jaws" or "suction"
    max_gap: float
    min_grip_z: float
    finger_length: float
    fingers: tuple[str, ...]
    actuator: str

    def ctrl(self, gap: float | None) -> float:
        """Actuator command for a jaw gap in metres (None = fully closed / suction on)."""
        if self.kind == "suction":
            return 1.0 if gap is None else 0.0
        gap = 0.0 if gap is None else gap
        if self.name == "paraflex":
            return paraflex.servo_angle(gap)
        return float(np.clip(gap / 2, 0.0, ROBONINE_STROKE))


GRIPPERS = {
    "paraflex": Gripper("paraflex", SO101_JOINTS, "base", paraflex.SITE,
                        paraflex.FIN_TIP_PAST_TCP, "jaws", paraflex.MAX_GAP, 0.003, 0.040,
                        paraflex.JAW_BODIES, paraflex.ACTUATOR),
    "robonine": Gripper("robonine", ROBONINE_JOINTS, "base_link", "tcp", 0.0, "jaws",
                        0.075, 0.005, 0.050, ("clamp_1", "clamp_2"), "clamp"),
    "suction": Gripper("suction", SO101_JOINTS, "base", paraflex.SITE,
                       paraflex.FIN_TIP_PAST_TCP, "suction", 0.0, 0.0, 0.0, ("gripper",),
                       "suction"),
}


@dataclass(frozen=True)
class TestObject:
    """A household or game object. size: box half extents or (radius, half length).

    width: jaw gap needed across the grip; flat_top: smallest side of its flat top face (0 =
    no flat top for a cup); height: standing height. lying: long axis along world y.
    """

    name: str
    kind: str  # "box", "cylinder", "capsule", or a chess letter
    size: tuple[float, ...]
    mass: float
    width: float
    flat_top: float
    height: float


def _chess(name: str, letter: str) -> TestObject:
    """Test object for a Staunton piece; width is what the open jaws must clear."""
    shape = chess_sim.SHAPES[letter.lower()]
    _, height = shape.size
    return TestObject(name, letter, (), 0.0, 2 * chess_sim.clear_radius(letter), 0.0, height)


OBJECTS = (
    _chess("chess pawn", "P"),
    _chess("chess king", "K"),
    TestObject("pen (lying)", "capsule", (0.005, 0.065), 0.015, 0.010, 0.0, 0.010),
    TestObject("40 mm cube", "box", (0.02, 0.02, 0.02), 0.06, 0.040, 0.040, 0.040),
    TestObject("tea box 60x40x80", "box", (0.02, 0.03, 0.04), 0.10, 0.040, 0.040, 0.080),
    TestObject("soda can 66 mm", "cylinder", (0.033, 0.0575), 0.20, 0.066, 0.050, 0.115),
    TestObject("book 150x110x20", "box", (0.055, 0.075, 0.01), 0.30, 0.110, 0.110, 0.020),
    TestObject("card 90x60x3", "box", (0.03, 0.045, 0.0015), 0.01, 0.060, 0.060, 0.003),
)


@dataclass(frozen=True)
class PickResult:
    """Outcome of one gripper/object trial. feasible False means `note` says why."""

    gripper: str
    obj: str
    feasible: bool
    success: bool
    note: str


def _urdf_spec() -> mujoco.MjSpec:
    """Robonine URDF (xacro-free subset) as an MjSpec, collision meshes only."""
    root = RESOURCES / "robonine"
    text = (root / "so_101.urdf.xacro").read_text()
    text = re.sub(r"<xacro:[^>]*/>", "", text)
    text = re.sub(r"<mujoco>.*?</mujoco>|<visual>.*?</visual>|<mimic[^>]*/>", "", text,
                  flags=re.S)
    text = text.replace("package://so_arm_101_description/meshes/collision/", "")
    compiler = f'<mujoco><compiler meshdir="{(root / "meshes").resolve()}" fusestatic="false"/>'
    text = re.sub(r"<robot [^>]*>", f'<robot name="so_101">{compiler}</mujoco>', text, count=1)
    return mujoco.MjSpec.from_string(text)


def _robonine_arm() -> mujoco.MjSpec:
    """Robonine SO-101 facing +x with SO-101 masses, STS3215 actuators and a TCP site."""
    spec = _urdf_spec()
    reference = mujoco.MjModel.from_xml_path(str(paraflex.MODEL))
    masses = dict(base_link="base", link1_1="shoulder", link2_1="upper_arm",
                  link3_1="lower_arm", link4_1="wrist")
    for link, so101 in masses.items():
        body = spec.body(link)
        scale = float(reference.body(so101).mass[0]) / body.mass
        body.mass, body.fullinertia = body.mass * scale, np.asarray(body.fullinertia) * scale
    for link, kg in (("link5_1", ROBONINE_GRIPPER_KG - 0.035), ("clamp_1", 0.0175),
                     ("clamp_2", 0.0175)):
        body = spec.body(link)
        body.fullinertia, body.mass = np.asarray(body.fullinertia) * kg / body.mass, kg
    spec.body("base_link").quat = [cos(pi / 4), 0, 0, sin(pi / 4)]  # arm forward = +x
    # Convex hulls of neighbouring links overlap; the static base escapes MuJoCo's
    # parent-child filter, so exclude every neighbouring pair explicitly.
    chain = ("base_link", "link1_1", "link2_1", "link3_1", "link4_1", "link5_1")
    for parent, child in zip(chain[:-1], chain[1:], strict=True):
        spec.add_exclude(bodyname1=parent, bodyname2=child)
    for joint in spec.joints:  # URDF effort="1.5" becomes a joint force clamp; actuators limit
        joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for name in ROBONINE_JOINTS:
        joint = spec.joint(name)
        joint.armature, joint.damping, joint.frictionloss = 0.028, [0.6, 0, 0], 0.052
        spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gainprm=[998.22] + [0] * 9, biasprm=[0, -998.22, -2.731] + [0] * 7,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, forcelimited=True,
                          forcerange=[-3.35, 3.35], ctrlrange=joint.range, ctrllimited=True)
    spec.add_actuator(name="clamp", target="right_clamp", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gainprm=[2000] + [0] * 9, biasprm=[0, -2000, -20] + [0] * 7,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, forcelimited=True,
                      forcerange=[-15, 15], ctrlrange=[0, ROBONINE_STROKE], ctrllimited=True)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="left_clamp", name2="right_clamp",
                      data=[0, -1, 0, 0, 0] + [0] * 7)
    # Fingertip midpoint, 4 mm behind the finger ends (from the clamp meshes at zero pose);
    # frame: x = -z, y = jaw travel (+x), z = approach (-y) in the link5 frame.
    rotation = np.column_stack([[0, 0, -1], [1, 0, 0], [0, -1, 0]]).astype(float)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    spec.body("link5_1").add_site(name="tcp", pos=[0.0004, -0.1278, -0.0001], quat=quat)
    for geom in spec.geoms:
        geom.friction = list(GRIP_FRICTION)
        geom.condim = 4
    # MuJoCo collides meshes as convex hulls, which turns each L-shaped clamp into a block
    # filling the jaw gap. Collide with boxes measured from the clamp meshes instead:
    # a 50 mm finger pad (inner faces meet at x = 7.5 mm when closed) and the carriage.
    for clamp, sign in (("clamp_1", 1.0), ("clamp_2", -1.0)):
        body = spec.body(clamp)
        for geom in body.geoms:
            geom.contype = geom.conaffinity = 0
        origin = np.array(_CLAMP_ORIGINS[clamp])
        for center, half in (([0.0075 + sign * 0.0025, -0.2274, 0.1525], [0.0025, 0.025, 0.0095]),
                             ([0.0075 + sign * 0.01025, -0.1845, 0.152], [0.01025, 0.0125, 0.023])):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, rgba=[0, 0, 0, 0],
                          pos=np.array(center) - origin, friction=list(GRIP_FRICTION), condim=4)
    return spec


def _suction_arm() -> mujoco.MjSpec:
    """ParaFlex SO-101 with jaws, fins and skin removed and a suction cup at the fin tips."""
    spec = mujoco.MjSpec.from_file(str(paraflex.MODEL))
    for equality in list(spec.equalities):
        spec.delete(equality)
    for skin in list(spec.skins):
        spec.delete(skin)
    spec.delete(spec.actuator("gripper"))
    for side in ("left", "right"):
        spec.delete(spec.body(f"paraflex_{side}_jaw"))
    gripper = spec.body("gripper")
    site = spec.site("gripperframe")
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, site.quat)
    approach = rotation.reshape(3, 3)[:, 2]
    tip = np.asarray(site.pos) + paraflex.FIN_TIP_PAST_TCP * approach
    tube_quat = site.quat
    gripper.add_geom(name="suction_tube", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                     size=[0.005, 0.04], pos=tip - 0.044 * approach, quat=tube_quat,
                     rgba=[0.2, 0.2, 0.2, 1], contype=0, conaffinity=0)
    gripper.add_geom(name="suction_cup", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                     size=[CUP_RADIUS, 0.002], pos=tip - 0.002 * approach, quat=tube_quat,
                     rgba=[0.15, 0.4, 0.8, 1], friction=list(GRIP_FRICTION), condim=4)
    actuator = spec.add_actuator(name="suction", target="gripper",
                                 trntype=mujoco.mjtTrn.mjTRN_BODY)
    actuator.set_to_adhesion(gain=SUCTION_N)
    actuator.ctrllimited, actuator.ctrlrange = True, [0, 1]
    return spec


def _arm_spec(gripper: Gripper) -> mujoco.MjSpec:
    """Uncompiled arm + end effector for `gripper`."""
    if gripper.name == "robonine":
        return _robonine_arm()
    if gripper.name == "suction":
        return _suction_arm()
    return mujoco.MjSpec.from_file(str(paraflex.MODEL))


def build_scene(gripper: Gripper, obj: TestObject) -> tuple[mujoco.MjModel, np.ndarray]:
    """Compile arm + table + riser + object; return the model and the pan-axis xy.

    Raises FileNotFoundError when `make fetch-resources` has not been run.
    """
    spec = _arm_spec(gripper)
    pan_xy = add_tabletop(spec, gripper.base, gripper.joints[0])
    world = spec.worldbody
    world.add_camera(name="side", pos=[pan_xy[0] + 0.55, -0.45, 0.40],
                     xyaxes=[0.63, 0.77, 0, -0.4, 0.33, 0.85])
    xy = pan_xy + PICK
    if obj.kind in chess_sim.SHAPES or obj.kind.lower() in chess_sim.SHAPES:
        chess_sim.add_piece(spec, "object", obj.kind, xy, z=0.0)
    else:
        body = world.add_body(name="object", pos=[xy[0], xy[1], obj.height / 2])
        body.add_freejoint()
        geom_type = {"box": mujoco.mjtGeom.mjGEOM_BOX,
                     "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
                     "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}[obj.kind]
        geom = body.add_geom(type=geom_type, size=list(obj.size) + [0] * (3 - len(obj.size)),
                             mass=obj.mass, rgba=[0.75, 0.3, 0.2, 1],
                             friction=list(GRIP_FRICTION), condim=4)
        if obj.kind == "capsule":
            geom.quat = [cos(pi / 4), sin(pi / 4), 0, 0]  # lying along world y
    return spec.compile(), pan_xy


def feasibility(gripper: Gripper, obj: TestObject) -> str:
    """Empty string if the grasp is physically possible, else the reason it is not."""
    if gripper.kind == "suction":
        if obj.flat_top < 2 * CUP_RADIUS + 0.002:
            return f"no flat top >= {2 * CUP_RADIUS * 1000:.0f} mm for the cup"
        return ""
    if obj.width + CLEARANCE > gripper.max_gap:
        return (f"{obj.width * 1000:.0f} mm wide + {CLEARANCE * 1000:.0f} mm clearance > "
                f"{gripper.max_gap * 1000:.0f} mm stroke")
    if _grip_z(gripper, obj) > 0.8 * obj.height:
        return f"{obj.height * 1000:.0f} mm tall: fingers cannot get low enough"
    return ""


def _grip_z(gripper: Gripper, obj: TestObject) -> float:
    """Grip-point height: low enough to hold, high enough that the body clears the top."""
    if obj.kind.lower() in chess_sim.SHAPES:
        return max(gripper.min_grip_z, chess_sim.SHAPES[obj.kind.lower()].grasp * obj.height)
    return grip_height(gripper, obj.height)


def grip_height(gripper: Gripper, height: float) -> float:
    """Grip-point height (m) for a prism `height` tall.

    Mid-height, but high enough that the gripper body (`finger_length` above the grip point,
    30 % margin) clears the object's top.
    """
    return max(gripper.min_grip_z, height / 2, height - 0.7 * gripper.finger_length)


def run_pick(gripper_name: str, obj: TestObject, frame_path: Path | None = None) -> PickResult:
    """Run one pick-and-place trial; see module docstring for the pass criteria."""
    gripper = GRIPPERS[gripper_name]
    reason = feasibility(gripper, obj)
    if reason:
        return PickResult(gripper.name, obj.name, False, False, reason)
    model, pan_xy = build_scene(gripper, obj)
    data = mujoco.MjData(model)
    arm = ArmController(model, data, gripper.joints, gripper.actuator, gripper.site,
                        gripper.tip_offset)
    piece = model.body("object").id
    start, goal = pan_xy + PICK, pan_xy + PLACE
    if gripper.kind == "suction":
        grip_z, axis = obj.height - 0.001, np.array([0.0, 1.0, 0.0])
        opened = gripper.ctrl(0.0)
    else:
        grip_z = _grip_z(gripper, obj)
        axis = np.array([1.0, 0.0, 0.0])  # pen lies along y; boxes' 40 mm side is along x
        opened = gripper.ctrl(obj.width + CLEARANCE)
    closed = gripper.ctrl(None)
    hover = obj.height + 0.03
    low, high = model.jnt_range[[model.joint(n).id for n in gripper.joints]].T
    seeds = [None, *np.random.default_rng(0).uniform(low, high, (30, len(gripper.joints)))]

    def pose(xy, z, reference):
        return arm.solve(np.array([xy[0], xy[1], z]), lambda tilt: (axis, -axis), TILTS,
                         reference, seeds)

    try:
        arm.place_at(pose(start, hover, np.zeros(len(gripper.joints))), opened)
        pick = pose(start, grip_z, arm.arm_q)
        above_pick = pose(start, hover, pick)
        lifted_pose = pose(start, grip_z + LIFT, pick)
        carry = pose(goal, grip_z + LIFT, lifted_pose)
        place = pose(goal, grip_z + 0.001, carry)
        above_place = pose(goal, hover, place)
    except ValueError as error:
        return PickResult(gripper.name, obj.name, True, False, f"{gripper.name}: {error}")
    arm.place_at(above_pick, opened)
    start_quat = data.xquat[piece].copy()
    arm.settle(300)
    resting_z = data.xpos[piece][2]
    arm.move(pick, opened, 1.2, 150)
    arm.move(pick, closed, 0.6, 150)
    arm.move(lifted_pose, closed, 1.0, 150)
    lifted = data.xpos[piece][2] - resting_z > 0.02
    arm.move(carry, closed, 1.5, 150)
    arm.move(place, closed, 1.0, 150)
    arm.move(place, opened, 0.6, 150)
    arm.move(above_place, opened, 0.8, 150)
    if frame_path is not None:
        save_ppm(frame_path, render(model, data, ("side", "wrist_cam"), 360, 480))
    error = float(np.linalg.norm(data.xpos[piece][:2] - goal)) * 1000
    turn = np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(start_quat, data.xquat[piece]))))))
    success = bool(lifted and error < 10 and turn < 15)
    note = f"lift {'ok' if lifted else 'FAILED'}, place error {error:.1f} mm, turned {turn:.0f} deg"
    return PickResult(gripper.name, obj.name, True, success, note)


def main() -> int:
    """CLI: print a gripper x object pass table; exit 1 if any feasible trial fails."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grippers", nargs="+", default=list(GRIPPERS))
    parser.add_argument("--objects", nargs="+", help="substring filter on object names")
    parser.add_argument("--save-frames", type=Path, help="directory for final-pose frames")
    args = parser.parse_args()
    objects = [o for o in OBJECTS if not args.objects or any(f in o.name for f in args.objects)]
    failures = 0
    for name in args.grippers:
        for obj in objects:
            frame = None
            if args.save_frames:
                frame = args.save_frames / f"{name}_{obj.name.split()[0]}.ppm"
            result = run_pick(name, obj, frame)
            status = "PASS" if result.success else ("n/a " if not result.feasible else "FAIL")
            print(f"{status}  {name:9s} {obj.name:18s} {result.note}")
            failures += result.feasible and not result.success
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
