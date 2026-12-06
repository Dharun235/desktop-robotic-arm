"""Run logs: what the arm read, saw, decided, did and measured, one file per run.

`start(name)` sends every `desktop_arm.*` log record (INFO and up) to a new file
`logs/<name>-<YYYYmmdd-HHMMSS>.log` and returns its path. The CLI (`tabletop`), the web page
(`web`) and the dataflow `arm` node call it once at start-up; library code only logs through
`logging.getLogger(__name__)`, so tests and imports write nothing. Third-party loggers
(Ultralytics, transformers) are not captured. `logs/` is git-ignored.
"""

import logging
from datetime import datetime
from pathlib import Path

from desktop_arm.localize import Object3D
from desktop_arm.sim import REPO_ROOT

LOGS = REPO_ROOT / "logs"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def start(name: str, directory: Path = LOGS) -> Path:
    """Log `desktop_arm` records to a new timestamped file in `directory`; return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FORMAT))
    package = logging.getLogger("desktop_arm")
    package.setLevel(logging.INFO)
    package.addHandler(handler)
    return path


def describe(obj: Object3D) -> str:
    """One log line for a measured object: label, kind, position, footprint, height (mm)."""
    return (f"{obj.label} ({obj.kind}) at ({obj.x:.3f}, {obj.y:.3f}) m, "
            f"{obj.width * 1000:.0f} x {obj.length * 1000:.0f} x {obj.height * 1000:.0f} mm, "
            f"yaw {obj.yaw:.2f}")
