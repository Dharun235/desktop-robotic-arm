"""Stage 3 (depth / 3D): turn 2D masks and a depth image into objects in the world frame.

`localize` measures one detection: its world points (`frames.Camera`) above the table give
the position, top height and footprint. The footprint is fitted along its principal axes:
`width` is the narrow side (the gripper closes across it, along `yaw`) and `length` the long
side, so a lying toy lion is 25 mm wide and 69 mm long. `obstacles` finds everything else
standing on the table (unnamed blobs) so planning can steer clear of it. Objects resting on
another object get that object's top as their `base`. Assumes a camera looking roughly
straight down at a table at world z = 0.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from desktop_arm.frames import Camera
from desktop_arm.perception import Detection2D

MIN_HEIGHT = 0.0015  # m above the table; ignores table texture and shadows
FLAT_HEIGHT = 0.02  # lower objects are flat place targets: saucers measured 14-15 mm tall,
# the lowest toy 37 mm
MAX_TOP = 0.10  # m; anything higher is the arm, not a table object
UPPER_PART = 0.5  # footprint from points above this fraction of the top: walls lean outward
# Smallest blob that counts as an object, m^2 of world area (camera distance does not matter);
# slivers of a hidden object or mask fringes are smaller.
MIN_AREA = 2e-4
EXTENT_PERCENTILE = 2  # footprint extents from the 2nd-98th percentile: ignores stray pixels
MERGE_DISTANCE = 0.03  # m; same-label objects closer than this in two views are one object
MASK_GROW = 4  # px added around named masks before looking for unnamed obstacles
OBSTACLE = "object"  # label of an unnamed obstacle


@dataclass(frozen=True)
class Object3D:
    """One object on the table. World metres; yaw is the direction the gripper closes, rad."""

    label: str  # the user's words, or OBSTACLE
    prompt: str  # detector prompt that found it ("" for obstacles); used to look again
    kind: str  # "object" (graspable shape) or "flat" (saucer, mat: a place target only)
    x: float
    y: float
    top: float  # highest point; for flat objects the surface things rest on
    width: float  # narrow footprint side, along yaw
    length: float  # long footprint side, across yaw
    yaw: float
    pixels: int
    base: float = 0.0  # height of what it stands on (table = 0)

    @property
    def height(self) -> float:
        """Own height, top minus what it stands on."""
        return self.top - self.base

    @property
    def size(self) -> float:
        """Largest footprint side: the clearance it needs, m."""
        return max(self.width, self.length)


def localize(detection: Detection2D, depth: np.ndarray, camera: Camera,
             ignore: list[tuple[float, float, float]] = ()) -> Object3D | None:
    """The object for `detection`, or None when it cannot be measured.

    None when the mask touches the image border (cut off), its top is above MAX_TOP (the arm),
    it covers less than MIN_AREA, or its centre lies in an `ignore` (x, y, radius) world disc.
    """
    rows, cols = detection.pixels[:, 0], detection.pixels[:, 1]
    if rows.min() == 0 or cols.min() == 0 or rows.max() == depth.shape[0] - 1 \
            or cols.max() == depth.shape[1] - 1:
        return None
    points = camera.to_world(camera.back_project(depth))[rows, cols]
    points = points[points[:, 2] > MIN_HEIGHT]  # mask fringe spilling onto the table
    if len(points) == 0:
        return None
    # Flat when most of it is low: a saucer with a toy in it stays a saucer (measured: the
    # toy lifted the 95th-percentile height of the saucer mask to 40 mm).
    flat = float(np.median(points[:, 2])) < FLAT_HEIGHT
    if flat:
        points = points[points[:, 2] < FLAT_HEIGHT]
    # A flat object's top is the surface things rest on (a dish's floor, not its rim): a
    # 50 mm figure released at the 15 mm rim of a saucer fell 10 mm and tipped over.
    top = float(np.median(points[:, 2]) if flat else np.percentile(points[:, 2], 95))
    area = len(points) * camera.metres_per_pixel(float(np.median(depth[rows, cols]))) ** 2
    if top > MAX_TOP or area < MIN_AREA:
        return None
    xy = points[:, :2] if flat else points[points[:, 2] > UPPER_PART * top, :2]
    centre = xy.mean(axis=0)
    if any(np.hypot(*(centre - (ix, iy))) < radius for ix, iy, radius in ignore):
        return None
    _, axes = np.linalg.eigh(np.cov((xy - centre).T))  # columns: minor, major
    spans = [np.ptp(np.percentile((xy - centre) @ axes[:, i],
                                  [EXTENT_PERCENTILE, 100 - EXTENT_PERCENTILE]))
             for i in (0, 1)]
    yaw = float(np.arctan2(axes[1, 0], axes[0, 0]) % np.pi)
    return Object3D(detection.label, detection.prompt, "flat" if flat else "object",
                    float(centre[0]), float(centre[1]), top, float(spans[0]), float(spans[1]),
                    yaw, len(points))


def obstacles(depth: np.ndarray, camera: Camera, named: list[np.ndarray],
              hidden: np.ndarray | None = None,
              ignore: list[tuple[float, float, float]] = ()) -> list[Object3D]:
    """Unnamed objects: blobs standing on the table outside the `named` masks (pixel arrays).

    `hidden` (bool) marks pixels to skip, e.g. the robot's gripper.
    """
    mask = above_table(depth, camera)
    if hidden is not None:
        mask &= ~hidden
    taken = np.zeros(depth.shape, np.uint8)
    for pixels in named:
        taken[pixels[:, 0], pixels[:, 1]] = 1
    taken = cv2.dilate(taken, np.ones((2 * MASK_GROW + 1,) * 2, np.uint8))
    found = [localize(Detection2D(OBSTACLE, pixels, 0.0, ""), depth, camera, ignore)
             for pixels in blobs(mask & (taken == 0))]
    return [obj for obj in found if obj is not None]


def blobs(mask: np.ndarray) -> list[np.ndarray]:
    """Pixels (N, 2 row, col) of each 4-connected region of a bool image."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return [np.argwhere(labels == index) for index in range(1, count)]


def merge_views(views: list[list[Object3D]]) -> list[Object3D]:
    """One list from several views: same-label objects within MERGE_DISTANCE are one object.

    Keeps the sighting with the most pixels (least hidden), sets `base`, largest first.
    """
    merged: list[Object3D] = []
    for obj in (o for view in views for o in view):
        same = next((m for m in merged if m.label == obj.label
                     and np.hypot(m.x - obj.x, m.y - obj.y) < MERGE_DISTANCE), None)
        if same is None:
            merged.append(obj)
        elif obj.pixels > same.pixels:
            merged[merged.index(same)] = obj
    return sorted(_stand_on(merged), key=lambda o: -o.pixels)


def heights(depth: np.ndarray, camera: Camera) -> np.ndarray:
    """Height above the table (world z, m) of every pixel."""
    return camera.to_world(camera.back_project(depth))[..., 2]


def above_table(depth: np.ndarray, camera: Camera) -> np.ndarray:
    """Pixels more than MIN_HEIGHT above the table."""
    return heights(depth, camera) > MIN_HEIGHT


def _stand_on(found: list[Object3D]) -> list[Object3D]:
    """Set each object's `base` to the top of a lower object under its centre, if any."""
    placed = []
    for obj in found:
        under = [o.top for o in found if o is not obj and o.top < obj.top - FLAT_HEIGHT / 2
                 and np.hypot(obj.x - o.x, obj.y - o.y) < o.width / 2]
        placed.append(replace(obj, base=max(under, default=0.0)))
    return placed
