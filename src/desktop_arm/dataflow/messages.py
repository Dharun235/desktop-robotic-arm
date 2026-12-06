"""Arrow messages between the dataflow nodes, and how to build and read them.

Every value is a pyarrow array; metadata holds scalars and lists only (dora's rule). Every
output of the arm node carries `sim_time` (s) in its metadata, so the viewer puts all of
them on one timeline.

| Output | Value | Metadata |
| --- | --- | --- |
| `joints` | float32[6]: 5 arm joints (rad, `sim.SO101_JOINTS` order), jaw slide (m) | `grip_load` |
| `qpos` | float64[nq]: the whole MuJoCo state (arm and free objects) | |
| `wrist_image`, `survey_image` | uint8[H*W*3], rgb8, row-major | camera (`image`); `view` |
| `segments` | struct per segment: `view`, `names`, bounding box, `OBJECT_FIELDS` | |
| `table` | struct per thing on the table (segments merged across views, named) | |
| `measured` | struct per object the last command measured: `OBJECT_FIELDS` | |
| `goal` | struct[1]: `summary`, `x`, `y`, `support_top` (m), `label` | |
| `stage` | utf8[1]: pipeline stage name (`tabletop` stages) | |
| `result` | struct[1]: `command`, `ok`, `summary`, `error_mm`, `attempts`, `notes` | |
| `command` (from `say`) | utf8[1]: a typed command, or "look" | |

World frame everywhere: arm base on the riser facing +x, z up, metres.
"""

from dataclasses import fields

import numpy as np
import pyarrow as pa

from desktop_arm.frames import Camera
from desktop_arm.localize import Object3D

OBJECT_FIELDS = tuple(f.name for f in fields(Object3D))


def text(value: str) -> pa.Array:
    """One string."""
    return pa.array([value])


def record(**values: object) -> pa.Array:
    """One struct row, e.g. a result or a goal."""
    return pa.array([values])


def image(rgb: np.ndarray, camera: Camera) -> tuple[pa.Array, dict]:
    """An RGB image and the metadata describing its camera (intrinsics and world pose)."""
    return pa.array(rgb.ravel()), {
        "height": int(rgb.shape[0]), "width": int(rgb.shape[1]),
        "fovy_deg": float(camera.fovy_deg), "position": [float(v) for v in camera.position],
        "rotation": [float(v) for v in camera.rotation.ravel()]}


def read_image(value: pa.Array, metadata: dict) -> tuple[np.ndarray, Camera]:
    """The RGB image and camera of an `image` message."""
    height, width = metadata["height"], metadata["width"]
    rgb = value.to_numpy(zero_copy_only=False).reshape(height, width, 3)
    return rgb, Camera(metadata["fovy_deg"], height, width, np.array(metadata["position"]),
                       np.array(metadata["rotation"]).reshape(3, 3))


def objects(found: list[Object3D], **columns: list) -> pa.Array:
    """Objects as struct rows, plus extra per-object `columns` (e.g. view, names)."""
    rows = [{name: getattr(obj, name) for name in OBJECT_FIELDS} for obj in found]
    for name, values in columns.items():
        for row, value in zip(rows, values, strict=True):
            row[name] = value
    return pa.array(rows)  # an empty list reads back as []


def read_objects(value: pa.Array) -> list[Object3D]:
    """The Object3D of each row of an `objects` message (extra columns dropped)."""
    return [Object3D(**{name: row[name] for name in OBJECT_FIELDS}) for row in value.to_pylist()]

