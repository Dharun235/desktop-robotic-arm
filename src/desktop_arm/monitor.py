"""Stage 8 (verify, sensed): check progress with signals a real arm also has.

Three sensors, no simulator ground truth:
- the wrist camera, at the hover pose, says where the target really is before the gripper
  closes (`find_target`); its oblique close view gets the footprint wrong, so only the
  label (same detector prompt) and position are trusted.
- gripper servo load (STS3215 "present load"; MuJoCo actuator force in sim) says whether
  something is between the jaws. Jaw position does not: the compliant fins wrap the object
  and the rack closes almost fully either way.
- a fresh camera look (stages 2-4) says where the object ended up.

The closed loop in `tabletop.TabletopSim.command` uses these to stop, re-look and retry.
"""

from collections.abc import Callable

import numpy as np

from desktop_arm.grounding import Goal
from desktop_arm.localize import Object3D

# Load magnitude 2 s after closing, measured in sim: 30 mm cube 0.17 (saturated),
# 24 mm cylinder 0.08, nothing between the jaws 0.02.
HOLD_LOAD = 0.05
DROP_STEPS = 50  # load must stay low this many physics steps (0.1 s) to count as a drop
ALIGN_TOLERANCE = 0.003  # m; a larger wrist-camera offset re-plans the grasp
SEARCH_RADIUS = 0.06  # m around the expected position to look for the target
HEIGHT_TOLERANCE = 0.006  # m between seen top and the expected top


class GraspLost(Exception):
    """The gripper load fell while carrying: the object slipped or was knocked out."""


def holding(load: float) -> bool:
    """True if the gripper servo load says an object is gripped."""
    return abs(load) > HOLD_LOAD


def drop_watch(load: Callable[[], float]) -> Callable[[], None]:
    """Per-step check that raises GraspLost after DROP_STEPS steps without a grip.

    `load()` returns the current gripper load. The returned function takes no arguments and
    is called once per physics step.
    """
    low = 0

    def check() -> None:
        nonlocal low
        low = 0 if holding(load()) else low + 1
        if low >= DROP_STEPS:
            raise GraspLost("gripper load dropped while carrying")

    return check


def find_placed(goal: Goal, seen: list[Object3D]) -> Object3D | None:
    """The seen object with `goal.obj`'s label resting at the goal, or None.

    Position within `goal.tolerance` of `goal.place_xy`; top between the object's own height
    (it may sink into a dish) and support top + height, each within HEIGHT_TOLERANCE.
    """
    low = goal.obj.height - HEIGHT_TOLERANCE
    high = goal.support_top + goal.obj.height + HEIGHT_TOLERANCE
    for obj in seen:
        if obj.label == goal.obj.label and low < obj.top < high and \
                np.hypot(obj.x - goal.place_xy[0], obj.y - goal.place_xy[1]) < goal.tolerance:
            return obj
    return None


def find_target(target: Object3D, seen: list[Object3D]) -> Object3D | None:
    """The seen object with `target`'s label nearest it within SEARCH_RADIUS, or None."""
    near = [o for o in seen if o.label == target.label
            and np.hypot(o.x - target.x, o.y - target.y) < SEARCH_RADIUS]
    return min(near, key=lambda o: np.hypot(o.x - target.x, o.y - target.y), default=None)
