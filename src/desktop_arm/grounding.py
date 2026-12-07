"""Step 5 (decide): check a `language.Task` against the objects found and pick a goal.

Perception (`perception.find`) has already matched the task's words to one object each, so
grounding only checks what the arm can do. `resolve` (typed task) and `place_at` (clicked
object and spot) reject flat or too-wide grasp objects, stacking on something narrower, and
goals where the height map shows something standing, before the arm moves.

Directions are as seen from the arm (base at the origin facing +x): left = +y, right = -y,
"in front of X" = between the arm and X (-x), "behind X" = beyond X (+x).
"""

from dataclasses import dataclass

import numpy as np

from desktop_arm.heightmap import HeightMap
from desktop_arm.language import Task
from desktop_arm.localize import FLAT_HEIGHT, Object3D

OFFSET = 0.06  # m between object centres for left/right/front/behind/beside
DIRECTIONS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0),
              "behind": (1.0, 0.0), "beside": (0.0, 1.0)}
PHRASES = {"left": "left of", "right": "right of", "front": "in front of", "behind": "behind",
           "beside": "next to"}
SOLO_PHRASES = {"left": "to the left", "right": "to the right", "front": "closer",
                "behind": "further away", "beside": "to the left"}
GAP = 0.006  # free space required around a placed object, m
RISE = 0.005  # m above the support that blocks a goal: survey height maps had no table cell
# above 0 mm, saucer floors 6-7 mm and rims 13 mm, toys 36-48 mm (2026-12-07)


@dataclass(frozen=True)
class Goal:
    """Grounded task: which object to grasp and where its base should end up (world m)."""

    obj: Object3D
    place_xy: tuple[float, float]
    support_top: float  # height of the surface it is placed on
    summary: str


def resolve(task: Task, obj: Object3D, target: Object3D | None, hmap: HeightMap,
            max_gap: float) -> Goal:
    """Goal for `task` with its object and target already found. ValueError if unsafe.

    `hmap` is the table's height map (for clearance); `max_gap` is the widest object the
    gripper can take, m.
    """
    _check_grasp(obj, max_gap)
    if task.relation == "on":
        if target is None:
            raise ValueError("on what?")
        return _on(obj, target, hmap)
    anchor = target or obj
    direction = np.array(DIRECTIONS[task.relation])
    distance = OFFSET if anchor is obj else max(OFFSET, (anchor.size + obj.size) / 2 + 2 * GAP)
    xy = np.array([anchor.x, anchor.y]) + distance * direction
    where = f"{PHRASES[task.relation]} the {anchor.label}" if anchor is not obj \
        else f"{OFFSET * 100:.0f} cm {SOLO_PHRASES[task.relation]}"
    return _checked(obj, None, xy, where, hmap)


def place_at(obj: Object3D, target: Object3D | None, xy: tuple[float, float] | None,
             hmap: HeightMap, max_gap: float) -> Goal:
    """Goal for a clicked pick and place: on `target` if one was clicked, else at table `xy`.

    Same checks as `resolve`; ValueError if unsafe or neither is given.
    """
    _check_grasp(obj, max_gap)
    if target is not None:
        return _on(obj, target, hmap)
    if xy is None:
        raise ValueError(f"where should the {obj.label} go? Click a dish or a spot")
    return _checked(obj, None, np.asarray(xy), "to the clicked spot", hmap)


def _check_grasp(obj: Object3D, max_gap: float) -> None:
    """ValueError when `obj` cannot be picked: flat or wider than the gripper opens."""
    if obj.kind == "flat":
        raise ValueError(f"the {obj.label} is flat; I can only place things on it")
    if obj.width > max_gap:
        raise ValueError(f"the {obj.label} is {obj.width * 1000:.0f} mm wide; the gripper "
                         f"opens {max_gap * 1000:.0f} mm")


def _on(obj: Object3D, support: Object3D, hmap: HeightMap) -> Goal:
    """Goal putting `obj` on `support`'s centre; ValueError if it would not balance."""
    if support.kind != "flat" and support.width < obj.width:
        raise ValueError(f"the {support.label} is narrower than the {obj.label}; "
                         "it would not balance")
    return _checked(obj, support, np.array([support.x, support.y]),
                    f"on the {support.label}", hmap)


def _checked(obj: Object3D, support: Object3D | None, xy: np.ndarray, where: str,
             hmap: HeightMap) -> Goal:
    """Goal at `xy` (on `support`, or the table) after checking nothing else is in the way.

    Blocked when a height-map cell within the object's footprint plus GAP stands higher than
    the support allows: RISE over the table or a stacked-on top; inside a dish, anything
    taller than a dish (FLAT_HEIGHT). The object's own cells (it is moving) are skipped.
    """
    if support is None:
        limit = RISE
    else:
        limit = FLAT_HEIGHT if support.kind == "flat" else support.top + RISE
    own = hmap.disc((obj.x, obj.y), obj.size / 2 + GAP)
    highest = hmap.highest(hmap.disc(xy, obj.size / 2 + GAP), skip=own)
    if highest > limit:
        raise ValueError(f"no room {where}: something {highest * 1000:.0f} mm tall is in the way")
    return Goal(obj, (float(xy[0]), float(xy[1])), 0.0 if support is None else support.top,
                f"move the {obj.label} {where}")
