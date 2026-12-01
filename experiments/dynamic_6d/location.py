"""Runtime locations injected by launch.py; no machine-specific defaults."""
import os
from pathlib import Path
ROOT=Path(os.environ["LUMILOCK_PROJECT_ROOT"]).resolve()
RUN=Path(os.environ["LUMILOCK_RUN_DIR"]).resolve()
