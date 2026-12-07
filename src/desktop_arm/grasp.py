"""Where the gripper goes for a grounded `Goal`: grasp-point heights, jaw openings, orientations.

MoveIt solves the joints and plans collision-free motion between these poses; this module
only decides the poses, from the gripper's geometry and the table's height map:

- grasp: the jaws close across the object's narrow side, or either side when both fit;
  opening = that side + JAW_CLEARANCE; grip height from `paraflex.grip_height`;
- carry: the held object's bottom clears every height-map cell near the path;
- orientation: approach straight down, or leaned in the arm's plane (a 5-joint arm cannot
  lean sideways), jaw travel along the closing axis. Candidates are ordered least lean first;
  the place keeps the pick's orientation turned about the pan axis, so the object lands upright.

Frames: world (MuJoCo's, the URDF root). Poses are of the URDF link `tcp`.
"""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from desktop_arm import paraflex
from desktop_arm.grounding import Goal
from desktop_arm.heightmap import HeightMap

TILTS = tuple(np.radians(t) for t in (0, 10, -10, 20, -20, 30))  # + leans in, - leans out
JAW_CLEARANCE = 0.012  # total free space around the object while descending, m
HOVER = 0.04  # above the object top before descending, m
CARRY_MARGIN = 0.03  # carried object's bottom clears every other top by this, m
PATH_MARGIN = 0.01  # m each side of the swept path also cleared
PLACE_DROP = 0.002  # release this far above the support so the object is not pressed in, m
MAX_OBJECT_WIDTH = paraflex.MAX_GAP - JAW_CLEARANCE  # widest graspable object, m


@dataclass(frozen=True, eq=False)
class Spot:
    """One place the gripper works: grasp points (world, m) visited in order, top-down."""

    xy: tuple[float, float]
    heights: tuple[float, ...]  # grip-point heights, e.g. hover, grip, lift
    axes: tuple[np.ndarray, ...]  # jaw closing axes that fit, (3,) world


@dataclass(frozen=True, eq=False)
class GraspPlan:
    """Pick at `pick`, then place at `place`."""

    pick: Spot
    place: Spot
    opening: float  # jaw gap to descend with, m
    carry_z: float  # grip-point height for moving between pick and place, m


def plan(goal: Goal, hmap: HeightMap) -> GraspPlan:
    """Grasp-point heights, closing axes and jaw opening for `goal`."""
    obj = goal.obj
    grip = paraflex.grip_height(obj.height)
    # Carry over everything near the path.
    swept = max(obj.size, paraflex.MAX_GAP) + 2 * PATH_MARGIN
    near = hmap.corridor((obj.x, obj.y), goal.place_xy, swept)
    tallest = hmap.highest(near, skip=hmap.disc((obj.x, obj.y), obj.size / 2 + PATH_MARGIN))
    carry_z = max(tallest, goal.support_top) + CARRY_MARGIN + grip
    narrow = np.array([cos(obj.yaw), sin(obj.yaw), 0.0])
    axes = (narrow, -narrow)
    span = obj.width
    if obj.length + JAW_CLEARANCE <= paraflex.MAX_GAP:  # either side fits between the jaws
        axes += (np.array([-narrow[1], narrow[0], 0.0]), np.array([narrow[1], -narrow[0], 0.0]))
        span = obj.length
    opening = min(paraflex.MAX_GAP, span + JAW_CLEARANCE)
    pick = Spot((obj.x, obj.y), (obj.top + HOVER, obj.base + grip, carry_z), axes)
    place_z = goal.support_top + grip + PLACE_DROP
    place = Spot(tuple(goal.place_xy), (carry_z, place_z, place_z + HOVER), axes)
    return GraspPlan(pick, place, opening, carry_z)


def approach_frame(xy, closing_axis: np.ndarray, tilt: float, pivot) -> np.ndarray:
    """Gripper rotation (columns = tcp x, y, z in world) at world `xy`.

    Approach (tcp z) points down, leaned by `tilt` radians so the tips point back toward the
    shoulder-pan axis at `pivot` (x, y): the lean stays in the arm's plane. Jaw travel (tcp y)
    is `closing_axis` made perpendicular to the approach.
    """
    radial = np.array([xy[0] - pivot[0], xy[1] - pivot[1], 0.0])
    radial /= max(np.linalg.norm(radial), 1e-9)
    approach = -np.cos(tilt) * np.array([0.0, 0.0, 1.0]) - np.sin(tilt) * radial
    travel = closing_axis - np.dot(closing_axis, approach) * approach
    travel /= np.linalg.norm(travel)
    return np.column_stack([np.cross(travel, approach), travel, approach])


def poses(spot: Spot, pivot, held: np.ndarray | None = None) -> list[list[np.ndarray]]:
    """Candidate `tcp` poses (4x4, world) for every height of `spot`, one list per orientation.

    The grip point sits paraflex.FIN_TIP_PAST_TCP past `tcp` along the approach. Least lean
    first; the caller keeps the first orientation that reaches every height. `held` is the
    tcp pose (4x4, world) the object was gripped at: the object must land standing as it
    stood, so a straight-down grip may place with any straight-down orientation, and a leaned
    one only with the same lean turned about the pan axis (the object turns with it).
    """
    if held is None or held[2, 2] < -1 + 1e-9:
        tilts = TILTS if held is None else (0.0,)
        rotations = [approach_frame(spot.xy, axis, tilt, pivot)
                     for tilt in tilts for axis in spot.axes]
    else:
        turn = (np.arctan2(spot.xy[1] - pivot[1], spot.xy[0] - pivot[0])
                - np.arctan2(held[1, 3] - pivot[1], held[0, 3] - pivot[0]))
        about_z = np.array([[cos(turn), -sin(turn), 0], [sin(turn), cos(turn), 0], [0, 0, 1]])
        rotations = [about_z @ held[:3, :3]]
    out = []
    for rotation in rotations:
        row = []
        for z in spot.heights:
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = np.array([*spot.xy, z]) - paraflex.FIN_TIP_PAST_TCP * rotation[:, 2]
            row.append(pose)
        out.append(row)
    return out
