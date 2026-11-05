"""Lightweight run-path configuration, safe before SimulationApp startup."""
import os
from pathlib import Path

def progress_run(root):
 value=Path(os.environ.get('REORIENTATION_PROGRESS_RUN','runs/reorientation-progress-v1'))
 return value if value.is_absolute() else Path(root)/value
