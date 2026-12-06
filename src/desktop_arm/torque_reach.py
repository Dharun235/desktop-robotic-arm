"""Estimate SO-101 static joint torque versus top-down reach for shortened link variants.

Loads the upstream SO-101 MJCF (kinematics and inertials only, meshes stripped), scales the
upper-arm and forearm lengths, adds a payload at the gripper frame, and sweeps
shoulder_lift/elbow_flex with wrist_flex solved so the gripper points straight down at
grasp height. Reports gravity torque per pitch joint, the worst case being the planner's
best pose at each radius.

Assumptions: link masses stay constant when shortened (servos dominate, so this is slightly
conservative); torques are static (slow moves); STS3215 12V stall is 2.94 N*m and usable
continuous torque is taken as 1.0 N*m.
"""

import argparse
from dataclasses import dataclass
from math import atan2, pi
from pathlib import Path

import mujoco
import numpy as np

from desktop_arm.sim import RESOURCES

MODEL = RESOURCES / "so101" / "so101_new_calib.xml"
PITCH_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
STALL_NM = 2.94
CONTINUOUS_NM = 1.0
GRASP_Z = (0.01, 0.04)
DOWN_TOLERANCE = 0.995


@dataclass(frozen=True)
class ReachRow:
    """Best top-down pose found in one radius bin."""

    radius: float
    torques: tuple[float, float, float]
    max_payload: float


def build_model(scale: float, model_path: Path = MODEL) -> tuple[mujoco.MjModel, int]:
    """Compile SO-101 with upper arm and forearm scaled; return model and payload body id.

    Raises FileNotFoundError when the upstream MJCF has not been fetched.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing; run `make fetch-resources`")
    spec = mujoco.MjSpec.from_file(str(model_path))
    for geom in list(spec.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(geom)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for child, link in (("lower_arm", "upper_arm"), ("wrist", "lower_arm")):
        spec.body(child).pos[0] *= scale
        spec.body(link).ipos[0] *= scale
    site = spec.site("gripperframe")
    payload = spec.body("gripper").add_body(name="payload", pos=site.pos)
    payload.mass = 1e-6
    payload.inertia = [1e-9, 1e-9, 1e-9]
    payload.explicitinertial = True
    model = spec.compile()
    return model, model.body("payload").id


def approach_pitch(data: mujoco.MjData) -> float:
    """Return pitch of the gripper approach axis (site x-axis) in the arm plane, radians."""
    axis = data.site("gripperframe").xmat.reshape(3, 3)[:, 0]
    return atan2(axis[2], np.hypot(axis[0], axis[1]))


def sweep(model: mujoco.MjModel, payload_id: int, payload_kg: float, step_deg: float = 1.0):
    """Yield (radius, torques at payload, torque per kg, empty-hand torques) per valid grasp."""
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in PITCH_JOINTS]
    addr = [int(joint.qposadr[0]) for joint in joints]
    dofs = [int(joint.dofadr[0]) for joint in joints]
    ranges = [joint.range for joint in joints]
    grid = [np.arange(lo, hi, np.radians(step_deg)) for lo, hi in ranges[:2]]
    for shoulder in grid[0]:
        for elbow in grid[1]:
            data.qpos[:] = 0
            data.qpos[addr[0]], data.qpos[addr[1]] = shoulder, elbow
            mujoco.mj_kinematics(model, data)
            pitch = approach_pitch(data)
            for wrist in (-pi / 2 - pitch, pi / 2 + pitch):
                if not ranges[2][0] <= wrist <= ranges[2][1]:
                    continue
                data.qpos[addr[2]] = wrist
                mujoco.mj_kinematics(model, data)
                site = data.site("gripperframe")
                if -site.xmat.reshape(3, 3)[2, 0] < DOWN_TOLERANCE:
                    continue
                if not GRASP_Z[0] <= site.xpos[2] <= GRASP_Z[1]:
                    continue
                torques = []
                for mass in (0.0, 1.0):
                    model.body_mass[payload_id] = mass
                    mujoco.mj_forward(model, data)
                    torques.append(np.abs(data.qfrc_bias[dofs]))
                empty, slope = torques[0], torques[1] - torques[0]
                radius = float(np.hypot(*site.xpos[:2]))
                yield radius, empty + payload_kg * slope, slope, empty


def reach_table(scale: float, payload_kg: float, bin_m: float = 0.01) -> list[ReachRow]:
    """Return the lowest-torque top-down pose per radius bin for one link scale."""
    model, payload_id = build_model(scale)
    best: dict[int, ReachRow] = {}
    for radius, torques, slope, empty in sweep(model, payload_id, payload_kg):
        key = int(radius / bin_m)
        headroom = (CONTINUOUS_NM - empty) / np.maximum(slope, 1e-9)
        row = ReachRow(key * bin_m, tuple(float(t) for t in torques), float(max(0, headroom.min())))
        if key not in best or max(row.torques) < max(best[key].torques):
            best[key] = row
    return [best[key] for key in sorted(best)]


def main() -> None:
    """Print torque-vs-reach tables for the requested link scales."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.9, 0.8, 0.7])
    parser.add_argument("--payload", type=float, default=0.2, help="payload in kg")
    parser.add_argument("--radii", type=float, nargs="+", default=[0.15, 0.2, 0.25, 0.3])
    args = parser.parse_args()
    print(f"payload {args.payload * 1000:.0f} g, continuous limit {CONTINUOUS_NM} N*m, "
          f"stall {STALL_NM} N*m")
    print("scale  reach  radius  shoulder  elbow  wrist  max_payload@1Nm")
    for scale in args.scales:
        rows = reach_table(scale, args.payload)
        reach = rows[-1].radius if rows else 0.0
        for target in args.radii:
            match = [row for row in rows if abs(row.radius - target) < 0.005]
            if not match:
                print(f"{scale:5.2f}  {reach:5.2f}  {target:6.2f}  unreachable")
                continue
            row = match[0]
            print(f"{scale:5.2f}  {reach:5.2f}  {target:6.2f}  "
                  f"{row.torques[0]:8.2f}  {row.torques[1]:5.2f}  {row.torques[2]:5.2f}  "
                  f"{row.max_payload * 1000:9.0f} g")


if __name__ == "__main__":
    main()
