"""Stage 5 (grounding): check a `language.Task` against the objects found and pick a goal.

Perception (`perception.find`) has already matched the task's words to one object each, so
grounding only checks what the arm can do. `resolve` rejects flat or too-wide grasp objects,
stacking on something narrower, and goals overlapping another object, before the arm moves.

Directions are as seen from the arm (base at the origin facing +x): left = +y, right = -y,
"in front of X" = between the arm and X (-x), "behind X" = beyond X (+x).
"""

from dataclasses import dataclass

import numpy as np

from desktop_arm.language import Task
from desktop_arm.localize import Object3D

OFFSET = 0.06  # m between object centres for left/right/front/behind/beside
DIRECTIONS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0),
              "behind": (1.0, 0.0), "beside": (0.0, 1.0)}
PHRASES = {"left": "left of", "right": "right of", "front": "in front of", "behind": "behind",
           "beside": "next to"}
SOLO_PHRASES = {"left": "to the left", "right": "to the right", "front": "closer",
                "behind": "further away", "beside": "to the left"}
GAP = 0.006  # free space required around a placed object, m
PLACE_TOLERANCE = 0.012  # m between seen object and goal for a sensed success


@dataclass(frozen=True)
class Goal:
    """Grounded task: which object to grasp and where its base should end up (world m)."""

    obj: Object3D
    place_xy: tuple[float, float] | None  # None = pick and hold
    support_top: float  # height of the surface it is placed on
    summary: str
    tolerance: float = PLACE_TOLERANCE  # how far from place_xy still counts as placed, m


def resolve(task: Task, obj: Object3D, target: Object3D | None, seen: list[Object3D],
            max_gap: float) -> Goal:
    """Goal for `task` with its object and target already found. ValueError if unsafe.

    `seen` is every object on the table (for clearance); `max_gap` is the widest object the
    gripper can take, m.
    """
    if obj.kind == "flat":
        raise ValueError(f"the {obj.label} is flat; I can only place things on it")
    if obj.width > max_gap:
        raise ValueError(f"the {obj.label} is {obj.width * 1000:.0f} mm wide; the gripper "
                         f"opens {max_gap * 1000:.0f} mm")
    if task.action == "pick":
        return Goal(obj, None, 0.0, f"pick up the {obj.label} and hold it")
    anchor = target or obj
    if task.relation == "on":
        if target is None:
            raise ValueError("on what?")
        if anchor.kind != "flat" and anchor.width < obj.width:
            raise ValueError(f"the {anchor.label} is narrower than the {obj.label}; "
                             "it would not balance")
        xy, support, where = (anchor.x, anchor.y), anchor.top, f"on the {anchor.label}"
    else:
        direction = np.array(DIRECTIONS[task.relation])
        distance = OFFSET if anchor is obj else \
            max(OFFSET, (anchor.size + obj.size) / 2 + 2 * GAP)
        xy = tuple(np.array([anchor.x, anchor.y]) + distance * direction)
        support = 0.0
        where = f"{PHRASES[task.relation]} the {anchor.label}" if anchor is not obj \
            else f"{OFFSET * 100:.0f} cm {SOLO_PHRASES[task.relation]}"
    for other in seen:
        if other is obj or (task.relation == "on" and other is anchor):
            continue
        if task.relation == "on" and other.kind == "flat":
            continue  # a stack goes above flat things, which cannot block it
        clearance = (other.size + obj.size) / 2 + GAP
        if np.hypot(xy[0] - other.x, xy[1] - other.y) < clearance:
            raise ValueError(f"no room {where}: the {other.label} is in the way")
    # Anywhere inside a dish is on it: a toy lion slid 11 mm from an 83 mm saucer's centre.
    tolerance = max(PLACE_TOLERANCE, (anchor.size - obj.size) / 2) \
        if task.relation == "on" and anchor.kind == "flat" else PLACE_TOLERANCE
    return Goal(obj, (float(xy[0]), float(xy[1])), support, f"move the {obj.label} {where}",
                tolerance)
