"""Repository folders."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCES = REPO_ROOT / "resources"  # downloads (`make fetch-resources`) and generated files
LOGS = REPO_ROOT / "logs"
