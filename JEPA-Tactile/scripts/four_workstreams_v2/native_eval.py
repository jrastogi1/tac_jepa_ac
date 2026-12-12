"""Evaluate native precision PPO checkpoints on the common four-cohort bank."""
from pathlib import Path
import os
import runpy
import sys
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from scripts.relative_touch.evaluate import bank

folder = root / "scripts/precision_ppo_followup"
sys.path.insert(0, str(folder))
import panels

mode="mixed"
if "--cohort" in sys.argv:
    position=sys.argv.index("--cohort")
    mode=sys.argv[position+1]
    del sys.argv[position:position+2]

def scenario(panel, index, bank_name, n):
    seed = 934211
    if mode=="world-y":
        degrees=np.repeat(np.arange(-175,181,5),n//72).astype(float)
        axis=np.broadcast_to([0.,1.,0.],(len(degrees),3)).copy()
        cohorts=np.repeat("world-y",n)
    elif mode == "hold":
        axis=np.broadcast_to([0.,1.,0.],(n,3)).copy()
        degrees=np.zeros(n)
        cohorts=np.repeat("hold",n)
    elif mode in ("half-turn","haar"):
        axis,degrees,cohorts=bank(n,seed)
        use=cohorts==mode
        axis,degrees,cohorts=axis[use],degrees[use],cohorts[use]
    else:
        axis,degrees,cohorts=bank(n//4,seed)
    return seed, 600, True, axis, degrees, cohorts.tolist()

panels.scenario = scenario
os.environ["ALLEGRO_MEASURED_SCALE"] = "1"
args = ["--repeats" if x == "--n" else x for x in sys.argv[1:]]
sys.argv = [str(folder / "evaluate.py"), "--panel", "distill", "--bank", "student-dev", *args]
runpy.run_path(sys.argv[0], run_name="__main__")
