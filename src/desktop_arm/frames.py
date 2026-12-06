"""Stage 4 (TF): pinhole camera model and the camera -> world transform.

A `Camera` follows the MuJoCo convention: it looks along its own -z, image columns grow along
its +x and image rows grow along its -y. `back_project` turns a depth image into points in the
camera frame; `to_world` applies the camera pose. In simulation the pose comes from the model
(`sim.capture_rgbd`); on the real arm it will come from calibration.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Camera:
    """Pinhole camera: vertical field of view, image size and pose in the world frame."""

    fovy_deg: float
    height: int
    width: int
    position: np.ndarray  # (3,) world metres
    rotation: np.ndarray  # (3, 3) camera axes in world coordinates (columns)

    def metres_per_pixel(self, depth: float | np.ndarray) -> float | np.ndarray:
        """Size of one pixel on a plane `depth` metres in front of the camera."""
        return 2 * depth * np.tan(np.radians(self.fovy_deg) / 2) / self.height

    def back_project(self, depth: np.ndarray) -> np.ndarray:
        """Camera-frame points (H, W, 3) for a depth image (H, W) in metres along the axis."""
        rows, cols = np.indices(depth.shape)
        size = self.metres_per_pixel(depth)
        return np.stack([(cols + 0.5 - self.width / 2) * size,
                         -(rows + 0.5 - self.height / 2) * size, -depth], axis=-1)

    def to_world(self, points: np.ndarray) -> np.ndarray:
        """Camera-frame points (..., 3) -> world frame."""
        return points @ self.rotation.T + self.position
