"""Matched oracle-assisted grasp initialization screen."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.relative_touch import evaluate as ev
from sensor import LINKS


def install(args):
    original = ev.sim

    def build(*pos, **kw):
        env, vec = original(*pos, **kw)
        if args.mode == "fixed":
            env.cfg.reset_dof_pos_noise = 0.
        return env, vec
    ev.sim = build
    ev.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["original", "fixed", "settle", "ramp", "latch", "probe"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=804291)
    a = p.parse_args()
    ev.RUN = a.output
    ev.launch(install, SimpleNamespace(**vars(a), matrix=None, arm="oracle", checkpoint=None,
              tag=a.mode, geometry="stock", zero_touch=False, init_mode=a.mode,
              allow_different_reset=True))
