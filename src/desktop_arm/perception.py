"""Stage 2 (perception): find coloured objects in an RGB image, in pixels.

Classical detector, no learned model: per-pixel colour class from HSV, then 4-connected
components per colour. The output, `Detection2D`, is what any detector must produce, so an
open-vocabulary model can replace this one without touching later stages. Depth and world
geometry are stage 3 (`localize`).
"""

from dataclasses import dataclass

import numpy as np

COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "white")
HUE_RANGES = {  # degrees, inclusive start, exclusive end
    "red": ((345, 360), (0, 12)),
    "orange": ((12, 38),),
    "yellow": ((38, 70),),
    "green": ((80, 170),),
    "blue": ((190, 255),),
    "purple": ((255, 345),),
}
MIN_SATURATION, MIN_VALUE = 0.45, 0.25
WHITE_MAX_SATURATION, WHITE_MIN_VALUE = 0.12, 0.80
MIN_BLOB_PIXELS = 60


@dataclass(frozen=True, eq=False)
class Detection2D:
    """One object in the image: its label (a colour here) and its pixels as (N, 2) row, col."""

    label: str
    pixels: np.ndarray


def color_classes(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel index into COLORS, or -1 for unclassified (grey, dark, pale)."""
    pixels = rgb.astype(float) / 255
    value = pixels.max(axis=2)
    chroma = value - pixels.min(axis=2)
    saturation = np.where(value > 0, chroma / np.maximum(value, 1e-9), 0)
    r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    safe = np.maximum(chroma, 1e-9)
    hue = np.select([value == r, value == g],
                    [((g - b) / safe) % 6, (b - r) / safe + 2], (r - g) / safe + 4) * 60
    classes = np.full(rgb.shape[:2], -1)
    vivid = (saturation >= MIN_SATURATION) & (value >= MIN_VALUE)
    for index, color in enumerate(COLORS[:-1]):
        in_range = np.zeros_like(vivid)
        for low, high in HUE_RANGES[color]:
            in_range |= (hue >= low) & (hue < high)
        classes[vivid & in_range] = index
    classes[(saturation <= WHITE_MAX_SATURATION) & (value >= WHITE_MIN_VALUE)] = len(COLORS) - 1
    return classes


def components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components of a boolean mask, each as an (N, 2) array of (row, col)."""
    seen = np.zeros_like(mask)
    blobs = []
    for start in zip(*np.nonzero(mask), strict=True):
        if seen[start]:
            continue
        seen[start] = True
        stack, blob = [start], []
        while stack:
            row, col = stack.pop()
            blob.append((row, col))
            for nr, nc in ((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)):
                if 0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1] and mask[nr, nc] \
                        and not seen[nr, nc]:
                    seen[nr, nc] = True
                    stack.append((nr, nc))
        blobs.append(np.array(blob))
    return blobs


def detect(rgb: np.ndarray, foreground: np.ndarray | None = None) -> list[Detection2D]:
    """Coloured blobs of at least MIN_BLOB_PIXELS pixels.

    `foreground` (bool, image shape) limits the search to pixels standing above the table, so
    a blob never merges with same-coloured background.
    """
    classes = color_classes(rgb)
    if foreground is not None:
        classes = np.where(foreground, classes, -1)
    return [Detection2D(color, blob) for index, color in enumerate(COLORS)
            for blob in components(classes == index) if len(blob) >= MIN_BLOB_PIXELS]
