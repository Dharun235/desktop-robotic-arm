"""Inverse kinematics for a top-down gripper on a 5-DOF arm.

`solve_ik` is damped least squares on position plus orientation, with the target frame from
`approach_frame`. `self_collides` rejects solutions where the arm penetrates itself.
"""

from collections.abc import Sequence

import mujoco
import numpy as np


def approach_frame(position, closing_axis, tilt: float = 0.0, pivot=(0.0, 0.0)) -> np.ndarray:
    """Target gripper rotation (columns = site x, y, z in world).

    Approach (site z) points down, leaned by `tilt` radians so the tips point back toward the
    shoulder-pan axis at `pivot` (x, y): the lean stays in the arm's plane (5-DOF arm).
    Jaw travel (site y) is `closing_axis` made perpendicular to the approach.
    """
    radial = np.array([position[0] - pivot[0], position[1] - pivot[1], 0.0])
    radial /= max(np.linalg.norm(radial), 1e-9)
    approach = -np.cos(tilt) * np.array([0.0, 0.0, 1.0]) - np.sin(tilt) * radial
    travel = closing_axis - np.dot(closing_axis, approach) * approach
    travel /= np.linalg.norm(travel)
    return np.column_stack([np.cross(travel, approach), travel, approach])


def solve_ik(model: mujoco.MjModel, data: mujoco.MjData, position, closing_axis,
             tilt: float, joint_names: Sequence[str], site_name: str, tip_offset: float,
             iterations: int = 200, tolerance: float = 5e-4) -> np.ndarray:
    """Return joint angles putting the grip point (world, m) at `position`.

    The grip point sits `tip_offset` past site `site_name` along the approach, which matters
    once the approach is leaned. Orientation per `approach_frame`, pivoting about the first
    joint's axis. Starts from `data.qpos` (not modified). Raises ValueError when the residual
    stays above `tolerance`.
    """
    joints = [model.joint(name) for name in joint_names]
    qadr = np.array([int(j.qposadr[0]) for j in joints])
    dadr = np.array([int(j.dofadr[0]) for j in joints])
    low, high = np.array([j.range for j in joints]).T
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    mujoco.mj_kinematics(model, probe)
    pivot = probe.xanchor[joints[0].id][:2]
    target = approach_frame(position, closing_axis, tilt, pivot)
    site_target = np.asarray(position) - tip_offset * target[:, 2]
    target_quat, current_quat, local_err = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(target_quat, target.ravel())
    site = model.site(site_name).id
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iterations):
        mujoco.mj_kinematics(model, probe)
        mujoco.mj_comPos(model, probe)
        pos_err = site_target - probe.site_xpos[site]
        mujoco.mju_mat2Quat(current_quat, probe.site_xmat[site])
        mujoco.mju_subQuat(local_err, target_quat, current_quat)  # site frame; ok at 180 deg
        rot_err = probe.site_xmat[site].reshape(3, 3) @ local_err  # world frame, like jacr
        if np.linalg.norm(pos_err) < tolerance and np.linalg.norm(rot_err) < 0.03:
            return probe.qpos[qadr].copy()
        mujoco.mj_jacSite(model, probe, jacp, jacr, site)
        jac = np.vstack([jacp[:, dadr], 0.05 * jacr[:, dadr]])
        error = np.concatenate([pos_err, 0.05 * rot_err])
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
        probe.qpos[qadr] = np.clip(probe.qpos[qadr] + step, low, high)
    raise ValueError(f"IK did not converge for {np.round(position, 3)}")


def self_collides(model: mujoco.MjModel, joints: np.ndarray, joint_names: Sequence[str],
                  base: str, fingers: Sequence[str]) -> bool:
    """True when the arm rooted at body `base` penetrates itself at `joints`.

    Bodies whose names contain one of `fingers` may touch each other (closed jaws do).
    """
    probe = mujoco.MjData(model)
    probe.qpos[[int(model.joint(n).qposadr[0]) for n in joint_names]] = joints
    mujoco.mj_forward(model, probe)
    root = model.body_rootid[model.body(base).id]
    for contact in probe.contact[: probe.ncon]:
        bodies = [model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]]
        names = [model.body(b).name for b in bodies]
        on_arm = all(model.body_rootid[b] == root for b in bodies)
        touching_fingers = all(any(f in n for f in fingers) for n in names)
        if on_arm and contact.dist < -1e-4 and not touching_fingers:
            return True
    return False
