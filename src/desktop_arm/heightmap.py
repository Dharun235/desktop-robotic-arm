"""Step 4 (measure) for everything not named: a top-down height map of the table.

Planning needs only how high things stand and where, not what they are: the carry height
clears the highest cell along the path, and a goal is free when no cell there stands higher
than its support. Each survey view's depth gives world points (the robot's own pixels
skipped); each CELL x CELL square keeps the median height of a view's points in it (stereo
specks are single pixels), and the highest of the views (one view may be hidden).
"""

from dataclasses import dataclass

import numpy as np

from desktop_arm.frames import Camera

CELL = 0.004  # m; a survey pixel is ~0.35 mm on the table, so ~130 points per cell
MIN_POINTS = 8  # a cell a view saw with fewer points is left to the other views


@dataclass(frozen=True, eq=False)
class HeightMap:
    """Height above the table (m) per CELL square; NaN where no view saw it."""

    heights: np.ndarray  # (rows along x, cols along y)
    origin: tuple[float, float]  # world (x, y) of cell (0, 0)'s centre

    def centres(self) -> np.ndarray:
        """World (x, y) of every cell's centre, shape (rows, cols, 2)."""
        rows, cols = np.indices(self.heights.shape)
        return np.stack([self.origin[0] + rows * CELL, self.origin[1] + cols * CELL], axis=-1)

    def highest(self, near: np.ndarray, skip: np.ndarray | None = None) -> float:
        """Highest seen cell where bool (rows, cols) `near` is set and `skip` is not; 0 if none."""
        chosen = near & np.isfinite(self.heights)
        if skip is not None:
            chosen &= ~skip
        return float(self.heights[chosen].max()) if chosen.any() else 0.0

    def disc(self, xy, radius: float) -> np.ndarray:
        """Bool cells whose centre lies within `radius` of world `xy`."""
        return np.hypot(*(self.centres() - np.asarray(xy)).transpose(2, 0, 1)) <= radius

    def corridor(self, start, end, width: float) -> np.ndarray:
        """Bool cells within width / 2 of the segment `start`-`end` (world xy)."""
        a, b, points = np.asarray(start), np.asarray(end), self.centres()
        span = b - a
        t = np.clip(((points - a) @ span) / max(float(span @ span), 1e-12), 0.0, 1.0)
        return np.linalg.norm(points - (a + t[..., None] * span), axis=-1) <= width / 2


def build(views: list[tuple[np.ndarray, Camera, np.ndarray]],
          ignore: list[tuple[float, float, float]] = ()) -> HeightMap:
    """Height map from (depth, camera, robot pixels) views.

    Cells within an `ignore` (x, y, radius) world disc (the arm's own base) stay unseen.
    """
    clouds = []
    for depth, camera, robot in views:
        world = camera.to_world(camera.back_project(depth))[~robot]
        clouds.append(world[np.isfinite(world).all(axis=1)])
    every = np.concatenate(clouds)
    low, high = every[:, :2].min(axis=0), every[:, :2].max(axis=0)
    shape = tuple(int(n) + 1 for n in np.floor((high - low) / CELL))
    heights = np.full(shape, np.nan)
    for points in clouds:
        cells = np.floor((points[:, :2] - low) / CELL).astype(int)
        flat = np.ravel_multi_index(cells.T, shape)
        order = np.argsort(flat, kind="stable")
        flat, z = flat[order], points[order, 2]
        keys, starts, counts = np.unique(flat, return_index=True, return_counts=True)
        enough = counts >= MIN_POINTS
        medians = np.array([np.median(z[s:s + n]) for s, n in
                            zip(starts[enough], counts[enough], strict=True)])
        view = np.full(shape, np.nan).ravel()
        view[keys[enough]] = medians
        heights = np.fmax(heights, view.reshape(shape))
    hmap = HeightMap(heights, (float(low[0] + CELL / 2), float(low[1] + CELL / 2)))
    for x, y, radius in ignore:
        heights[hmap.disc((x, y), radius)] = np.nan
    return hmap
