"""Run a pinned Jai task script with the project asset-loading corrections.

Example: scripts/run_jai_task.py ../manifeel-isaacgymenvs/smoke_test_xela.py
"""
from pathlib import Path
import runpy
import sys

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
target = Path(sys.argv[1]).resolve()
if not target.is_file():
    raise FileNotFoundError(target)
import isaacgym  # native bindings must load before the registry imports torch
from jepa_tactile.jai_task import register_xela_task
register_xela_task()
sys.argv = [str(target), *sys.argv[2:]]
sys.path.insert(0, str(target.parent))
runpy.run_path(str(target), run_name='__main__')
