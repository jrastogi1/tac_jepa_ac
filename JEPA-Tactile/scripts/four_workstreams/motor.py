"""Continue the archived clean R87 wrapper, retaining optimizer and exploration state."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tactile_motion_tracking"))
from common_motion import launch
from adapt import main

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--iterations", type=int, required=True)
    p.add_argument("--freeze", choices=("none", "std", "encoder", "head", "all", "memory", "embedding", "embedding-memory", "embedding-head", "memory-head", "actor-all"), default="none")
    p.add_argument("--collapse-replay",action="store_true")
    a = p.parse_args()
    a.resume_wrapper = True
    a.verify_frozen = True
    a.checkpoint_interval = 0
    offsets = range(5,151,5) if a.collapse_replay else (10,25,50,75,100,200,300,400)
    a.extra_save_updates = tuple(382+i for i in offsets)
    a.envs, a.seed, a.lr, a.initial_std = 2048, 8337, 3e-5, .03
    a.calibrate, a.ticks, a.noise, a.amount = 0, 600, "clean", 0.
    a.method = None
    a.uncertainty = a.update_estimator = False
    a.fresh_critic = a.fixed_learning_rates = a.verify_warm_start = True
    launch(main, a)
