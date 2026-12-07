"""Step 4 (measure): turn 2D masks and a depth image into objects in the world frame.

`localize` measures one detection: its world points (`frames.Camera`) above the table give
the position, top height and footprint. The footprint is fitted along its principal axes:
`width` is the narrow side (the gripper closes across it, along `yaw`) and `length` the long
side, so a lying toy lion is 25 mm wide and 69 mm long. Mask pixels without a depth reading take
the height of the nearest measured mask pixel. Objects resting on another object get that
object's top as their `base`. Assumes a camera looking roughly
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
MASK_GROW = 4  # px at a mask's rim that may lie on the table (left unfilled)


@dataclass(frozen=True)
class Object3D:
    """One object on the table. World metres; yaw is the direction the gripper closes, rad."""

    label: str  # the user's words, or a suggested name for a clicked object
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
    points = _filled(detection.pixels, camera.to_world(camera.back_project(depth)), camera)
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


def _filled(pixels: np.ndarray, world: np.ndarray, camera: Camera) -> np.ndarray:
    """World points of the mask `pixels`, gaps in the depth filled from inside the mask.

    Stereo depth leaves plain faces unmeasured (they read as table). The mask says they are
    the object, so each such pixel, MASK_GROW px or more inside the mask, takes the height of
    the nearest measured mask pixel, placed along its own camera ray. Pixels at the mask's
    rim stay as measured: that is where a mask spills onto the table.
    """
    rows, cols = pixels[:, 0], pixels[:, 1]
    points = world[rows, cols].copy()
    measured = points[:, 2] > MIN_HEIGHT
    if measured.all() or not measured.any():
        return points
    mask = np.zeros(world.shape[:2], np.uint8)
    mask[rows, cols] = 1
    inner = cv2.erode(mask, np.ones((2 * MASK_GROW + 1,) * 2, np.uint8))[rows, cols] > 0
    gaps = inner & ~measured
    if not gaps.any():
        return points
    sources = np.ones(world.shape[:2], np.uint8)
    sources[rows[measured], cols[measured]] = 0
    _, labels = cv2.distanceTransformWithLabels(sources, cv2.DIST_L2, 3,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    zero_pixels = np.argwhere(sources == 0)  # label k: k-th measured pixel in raster order
    nearest = zero_pixels[labels[rows[gaps], cols[gaps]] - 1]
    heights = world[nearest[:, 0], nearest[:, 1], 2]
    rays = world[rows[gaps], cols[gaps]] - camera.position  # through each gap pixel
    points[gaps] = camera.position + rays * ((heights - camera.position[2]) / rays[:, 2])[:, None]
    return points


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


def _stand_on(found: list[Object3D]) -> list[Object3D]:
    """Set each object's `base` to the top of a lower object under its centre, if any."""
    placed = []
    for obj in found:
        under = [o.top for o in found if o is not obj and o.top < obj.top - FLAT_HEIGHT / 2
                 and np.hypot(obj.x - o.x, obj.y - o.y) < o.width / 2]
        placed.append(replace(obj, base=max(under, default=0.0)))
    return placed
