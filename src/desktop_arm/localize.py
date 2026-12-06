"""Stage 3 (depth / 3D): turn 2D detections and a depth image into objects in the world frame.

For each detection: keep its top-face pixels (the camera also sees side walls), take their
world points (`frames.Camera`), and measure position, top height, footprint width, shape (box
vs round from how far the blob reaches from its centroid) and yaw. Objects resting on another
object get that object's top as their `base`. Assumes a camera looking roughly straight down
at a table at world z = 0.
"""

from dataclasses import dataclass, replace

import numpy as np

from desktop_arm.frames import Camera
from desktop_arm.perception import Detection2D

MIN_HEIGHT = 0.0015  # m above the table; ignores table texture and shadows
FLAT_HEIGHT = 0.008  # objects lower than this are flat targets (plates, mats)
MAX_TOP = 0.10  # m; anything higher is the arm, not a table object
TOP_BAND = 0.004  # pixels within this of the blob's top height form its top face
# Smallest top face that counts as an object, m^2. Measured from the wrist survey pose: the
# corners of a 30 mm cube peeking out under a 25 mm cube were 68 and 83 mm^2; the smallest
# real top face (24 mm cylinder) is 445 mm^2. World area, so camera distance does not matter.
MIN_FACE_AREA = 2e-4
MERGE_DISTANCE = 0.02  # m; same-colour objects closer than this in two views are one object
# max centroid distance / sqrt(area): square 0.707, disc 0.564 (rotation invariant)
BOX_REACH = 0.64


@dataclass(frozen=True)
class Object3D:
    """One object on the table. Positions in world metres; yaw of a box face, radians."""

    color: str
    kind: str  # "block", "cylinder" or "plate" (flat)
    x: float
    y: float
    top: float
    width: float
    yaw: float
    pixels: int
    base: float = 0.0  # height of what it stands on (table = 0)

    @property
    def height(self) -> float:
        """Own height, top minus what it stands on."""
        return self.top - self.base

    @property
    def label(self) -> str:
        """Human-readable name, e.g. 'red block'."""
        return f"{self.color} {self.kind}"


def localize(detections: list[Detection2D], depth: np.ndarray, camera: Camera,
             ignore: list[tuple[float, float, float]] = ()) -> list[Object3D]:
    """Objects for `detections`, largest first.

    `ignore` lists (x, y, radius) world discs to skip, e.g. the arm base. Dropped: detections
    touching the image border (cut off), with a top above MAX_TOP (the arm) or a top face
    under MIN_FACE_AREA (slivers of a hidden object).
    """
    points = camera.to_world(camera.back_project(depth))
    last_row, last_col = depth.shape[0] - 1, depth.shape[1] - 1
    found = []
    for detection in detections:
        rows, cols = detection.pixels[:, 0], detection.pixels[:, 1]
        if rows.min() == 0 or cols.min() == 0 or rows.max() == last_row \
                or cols.max() == last_col:
            continue
        heights = points[rows, cols, 2]
        top = float(np.percentile(heights, 90))
        if top > MAX_TOP:
            continue
        face = heights > top - TOP_BAND
        xy = points[rows[face], cols[face], :2]
        centre = xy.mean(axis=0)
        if any(np.hypot(*(centre - (ix, iy))) < radius for ix, iy, radius in ignore):
            continue
        area = face.sum() * camera.metres_per_pixel(depth[rows[face], cols[face]].mean()) ** 2
        if area < MIN_FACE_AREA:
            continue
        offsets = xy - centre
        reach = np.hypot(offsets[:, 0], offsets[:, 1])
        corner = offsets[reach.argmax()]
        is_box = reach.max() / np.sqrt(area) > BOX_REACH
        if top < FLAT_HEIGHT:
            kind = "plate"
        else:
            kind = "block" if is_box else "cylinder"
        width = np.sqrt(area) if is_box else 2 * np.sqrt(area / np.pi)
        yaw = (np.arctan2(corner[1], corner[0]) - np.pi / 4) % (np.pi / 2) if is_box else 0.0
        found.append(Object3D(detection.label, kind, float(centre[0]), float(centre[1]), top,
                              float(width), float(yaw), int(face.sum())))
    return sorted(_stand_on(found), key=lambda o: -o.pixels)


def merge_views(views: list[list[Object3D]]) -> list[Object3D]:
    """One list from several views: same-colour objects within MERGE_DISTANCE are one object.

    Keeps the sighting with the largest top face (least hidden), largest first.
    """
    merged: list[Object3D] = []
    for obj in (o for view in views for o in view):
        same = next((m for m in merged if m.color == obj.color
                     and np.hypot(m.x - obj.x, m.y - obj.y) < MERGE_DISTANCE), None)
        if same is None:
            merged.append(obj)
        elif obj.pixels > same.pixels:
            merged[merged.index(same)] = obj
    return sorted(merged, key=lambda o: -o.pixels)


def above_table(depth: np.ndarray, camera: Camera) -> np.ndarray:
    """Pixels more than MIN_HEIGHT above the table: the foreground mask for `perception`."""
    return camera.to_world(camera.back_project(depth))[..., 2] > MIN_HEIGHT


def _stand_on(found: list[Object3D]) -> list[Object3D]:
    """Set each object's `base` to the top of the object under its centre, if any."""
    placed = []
    for obj in found:
        under = [o.top for o in found if o is not obj and o.top < obj.top - FLAT_HEIGHT / 2
                 and np.hypot(obj.x - o.x, obj.y - o.y) < o.width / 2]
        placed.append(replace(obj, base=max(under, default=0.0)))
    return placed
