"""Stage 6 (motion planning): turn a grounded `Goal` into joint waypoints for the ParaFlex arm.

Grasp choice (jaws close across the object's narrow side, or either side when both fit;
opening = side + clearance; grip height from the gripper geometry), a carry height that
clears every object near the path, and IK for each pose with self-collision rejection. Each
pose is solved nearest the previous one so joints never jump. Raises ValueError, with the
unreachable point, before anything moves.
"""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from desktop_arm import paraflex
from desktop_arm.grippers import GRIPPERS, grip_height
from desktop_arm.grounding import Goal
from desktop_arm.ik import self_collides
from desktop_arm.localize import Object3D
from desktop_arm.sim import SO101_JOINTS, SO101_PARK, ArmController

GRIPPER = GRIPPERS["paraflex"]
TILTS = tuple(np.radians(t) for t in (0, 10, -10, 20, -20, 30))  # + leans in, - leans out
JAW_CLEARANCE = 0.012  # total free space around the object while descending, m
HOVER = 0.04  # above the object top before descending, m
CARRY_MARGIN = 0.03  # carried object's bottom clears every other top by this, m
PLACE_DROP = 0.002  # release this far above the support so the object is not pressed in, m
MAX_OBJECT_WIDTH = GRIPPER.max_gap - JAW_CLEARANCE  # widest graspable object, m


@dataclass(frozen=True, eq=False)
class Waypoint:
    """One commanded pose: arm joints (rad), gripper servo angle (rad), move time (s)."""

    stage: str  # approach, grasp, lift, carry, place, release, park
    joints: np.ndarray
    grip: float
    seconds: float


def plan(goal: Goal, seen: list[Object3D], arm: ArmController, pan_xy: np.ndarray,
         holding: bool) -> list[Waypoint]:
    """Waypoints for `goal`; `holding` = the object is already in the closed gripper.

    `seen` are the objects the carry height must clear; `pan_xy` (world) is only used to
    report the reach of an unreachable point.
    """
    obj = goal.obj
    closed = paraflex.SERVO_MIN
    grip_above_base = grip_height(GRIPPER, obj.height)
    # Carry over everything near the path; a held object may later go anywhere.
    swept = max(obj.size, GRIPPER.max_gap)
    tallest = max((o.top for o in seen if o is not obj and (
        goal.place_xy is None or _near_path(o, (obj.x, obj.y), goal.place_xy, swept))),
        default=0.0)
    carry_z = max(tallest, goal.support_top) + CARRY_MARGIN + grip_above_base
    narrow = np.array([cos(obj.yaw), sin(obj.yaw), 0.0])
    axes = (narrow, -narrow)
    span = obj.width
    if obj.length + JAW_CLEARANCE <= GRIPPER.max_gap:  # either side fits between the jaws
        axes += (np.array([-narrow[1], narrow[0], 0.0]), np.array([narrow[1], -narrow[0], 0.0]))
        span = obj.length
    opened = paraflex.servo_angle(min(GRIPPER.max_gap, span + JAW_CLEARANCE))

    def collides(joints: np.ndarray) -> bool:
        return self_collides(arm.model, joints, SO101_JOINTS, "base", ("fin_tip",))

    def pose(xy, z: float, reference: np.ndarray) -> np.ndarray:
        target = np.array([xy[0], xy[1], z])
        try:
            return arm.solve(target, lambda tilt: axes, TILTS, reference, reject=collides)
        except ValueError:
            pass  # IK can stall from an awkward start (seen after a wrist-camera re-plan)
        try:
            return arm.solve(target, lambda tilt: axes, TILTS, SO101_PARK, reject=collides)
        except ValueError as error:
            reach = np.hypot(xy[0] - pan_xy[0], xy[1] - pan_xy[1])
            raise ValueError(f"cannot reach ({xy[0]:.3f}, {xy[1]:.3f}) at {z * 1000:.0f} mm "
                             f"height, {reach * 100:.0f} cm from the base ({error})") from error

    src = (obj.x, obj.y)
    steps = []
    lift = arm.arm_q
    if not holding:
        above = pose(src, obj.top + HOVER, arm.arm_q)
        pick = pose(src, obj.base + grip_above_base, above)
        lift = pose(src, carry_z, pick)
        steps += [Waypoint("approach", above, opened, 1.2),
                  Waypoint("approach", pick, opened, 1.0),
                  Waypoint("grasp", pick, closed, 0.6), Waypoint("lift", lift, closed, 1.0)]
    if goal.place_xy is None:
        return steps
    place_z = goal.support_top + grip_above_base + PLACE_DROP
    carry = pose(goal.place_xy, carry_z, lift)
    place = pose(goal.place_xy, place_z, carry)
    retreat = pose(goal.place_xy, place_z + HOVER, place)
    return steps + [Waypoint("carry", carry, closed, 1.5), Waypoint("place", place, closed, 1.0),
                    Waypoint("release", place, opened, 0.6),
                    Waypoint("release", retreat, opened, 0.6),
                    Waypoint("park", SO101_PARK, opened, 1.2)]


def _near_path(obj: Object3D, start, end, width: float) -> bool:
    """True if `obj` lies within the corridor swept by something `width` wide, start to end."""
    a, b, point = np.array(start), np.array(end), np.array([obj.x, obj.y])
    span = b - a
    t = np.clip(np.dot(point - a, span) / max(np.dot(span, span), 1e-12), 0.0, 1.0)
    return bool(np.linalg.norm(point - (a + t * span)) < (width + obj.width) / 2 + 0.01)
