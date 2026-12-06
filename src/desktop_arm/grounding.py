"""Stage 5 (grounding): match a `language.Task` to seen objects and pick a checked goal pose.

The task names objects in the user's words ("red cube", "the red one"). Today's detector
(`perception`) labels objects only by colour and shape, so a phrase matches an object when
the colour word it names (if any) and the shape word it names (if any) agree, and it must
name at least one. `resolve` rejects unseen or ambiguous objects, flat or too-wide grasp
objects, stacking on something smaller and goals overlapping another object, before the arm
moves.

Directions are as seen from the arm (base at the origin facing +x): left = +y, right = -y,
"in front of X" = between the arm and X (-x), "behind X" = beyond X (+x).
"""

from dataclasses import dataclass

import numpy as np

from desktop_arm.language import Task
from desktop_arm.localize import Object3D
from desktop_arm.perception import COLORS

OFFSET = 0.06  # m between object centres for left/right/front/behind/beside
DIRECTIONS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0),
              "behind": (1.0, 0.0), "beside": (0.0, 1.0)}
PHRASES = {"left": "left of", "right": "right of", "front": "in front of", "behind": "behind",
           "beside": "next to"}
SOLO_PHRASES = {"left": "to the left", "right": "to the right", "front": "closer",
                "behind": "further away", "beside": "to the left"}
GAP = 0.006  # free space required around a placed object, m
SHAPE_WORDS = {  # words people use for the detector's three shapes
    "block": ("cube", "cubes", "block", "blocks", "box", "boxes", "square", "brick"),
    "cylinder": ("cylinder", "cylinders", "can", "cans", "round", "puck", "tube", "bottle"),
    "plate": ("plate", "plates", "tray", "mat", "pad", "zone", "coaster", "dish", "disc"),
}


@dataclass(frozen=True)
class Goal:
    """Grounded task: which object to grasp and where its base should end up (world m)."""

    obj: Object3D
    place_xy: tuple[float, float] | None  # None = pick and hold
    support_top: float  # height of the surface it is placed on
    summary: str


def _matches(phrase: str, obj: Object3D) -> bool:
    """True if `phrase` names `obj`'s colour or shape and contradicts neither."""
    words = phrase.lower().split()
    color = next((w for w in words if w in COLORS), None)
    kind = next((k for w in words for k, names in SHAPE_WORDS.items() if w in names), None)
    if color is None and kind is None:
        return False
    return color in (None, obj.color) and kind in (None, obj.kind)


def _find(phrase: str, seen: list[Object3D], exclude: Object3D | None = None) -> Object3D:
    """The single object `phrase` names; raises ValueError for none or several."""
    found = [o for o in seen if _matches(phrase, o) and o is not exclude]
    if not found:
        visible = ", ".join(o.label for o in seen) or "nothing"
        raise ValueError(f"I don't see the {phrase}. I see: {visible}")
    if len(found) > 1:
        raise ValueError(f"which {phrase}? I see {len(found)}: "
                         + ", ".join(f"{o.label} at ({o.x:.2f}, {o.y:.2f})" for o in found))
    return found[0]


def resolve(task: Task, seen: list[Object3D], max_gap: float) -> Goal:
    """Ground `task` in the seen objects. Raises ValueError when it cannot be done safely.

    `max_gap` is the widest object the gripper can take, m.
    """
    obj = _find(task.obj, seen)
    if obj.kind == "plate":
        raise ValueError(f"the {obj.label} is flat; I can only place things on it")
    if obj.width > max_gap:
        raise ValueError(f"the {obj.label} is {obj.width * 1000:.0f} mm wide; the gripper "
                         f"opens {max_gap * 1000:.0f} mm")
    if task.action == "pick":
        return Goal(obj, None, 0.0, f"pick up the {obj.label} and hold it")
    anchor = _find(task.target, seen, exclude=obj) if task.target else obj
    if task.relation == "on":
        if task.target is None:
            raise ValueError("on what?")
        if anchor.kind != "plate" and anchor.width < obj.width:
            raise ValueError(f"the {anchor.label} is smaller than the {obj.label}; "
                             "it would not balance")
        xy, support, where = (anchor.x, anchor.y), anchor.top, f"on the {anchor.label}"
    else:
        direction = np.array(DIRECTIONS[task.relation])
        distance = max(OFFSET, (anchor.width + obj.width) / 2 + 2 * GAP)
        if anchor is obj:
            distance = OFFSET
        xy = tuple(np.array([anchor.x, anchor.y]) + distance * direction)
        support = 0.0
        where = f"{PHRASES[task.relation]} the {anchor.label}" if anchor is not obj \
            else f"{OFFSET * 100:.0f} cm {SOLO_PHRASES[task.relation]}"
    for other in seen:
        if other is obj or (task.relation == "on" and other is anchor):
            continue
        if task.relation == "on" and other.kind == "plate":
            continue  # a stack goes above plates, which cannot block it
        clearance = (other.width + obj.width) / 2 + GAP
        if np.hypot(xy[0] - other.x, xy[1] - other.y) < clearance:
            raise ValueError(f"no room {where}: the {other.label} is in the way")
    return Goal(obj, (float(xy[0]), float(xy[1])), support, f"move the {obj.label} {where}")
