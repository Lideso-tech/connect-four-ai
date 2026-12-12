import os
from pathlib import Path


def project_root() -> Path:
    configured = os.environ.get("CONNECT_FOUR_HOME")
    if configured:
        return Path(configured)
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").exists():
        return source_root
    return Path.cwd()


ROOT = project_root()
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
EXPERIMENTS_DIR = ROOT / "experiments"
DOCS_IMAGES_DIR = ROOT / "docs" / "images"
WEB_DIR = ROOT / "web"
