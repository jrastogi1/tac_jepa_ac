"""Expand instances and remove physics from a measured-pose scene copy."""
import argparse
from pathlib import Path
import sys
from pxr import Usd
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from jepa_tactile.usd_scene import render_only
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
if args.source.resolve() == args.destination.resolve():
    parser.error("Use a separate destination to preserve the simulation scene")
stage = Usd.Stage.Open(str(args.source))
if stage is None: raise FileNotFoundError(args.source)
count = render_only(stage)
args.destination.parent.mkdir(parents=True, exist_ok=True)
stage.Export(str(args.destination))
print(f"Prepared {args.destination}; expanded {count} instances")
