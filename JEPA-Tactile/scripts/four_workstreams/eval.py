"""Physical evaluator with campaign-local outputs and scale controls."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.relative_touch import evaluate
from scripts.geometry_precision_ppo.geometry import VARIANTS

VARIANTS.update(scale62=(.062,)*3, scale52=(.052,)*3, scale57=(.057,)*3, scale48=(.048,)*3)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--geometry", default="stock")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--arm", default="oracle")
    parser.add_argument("--checkpoint")
    parser.add_argument("--zero-touch", action="store_true")
    parser.add_argument("--fixed-goal", nargs=2)
    parser.add_argument("--sensor-shift",choices=("clean","gain","dropout","noise","delay"),default="clean")
    parser.add_argument("--orientation-noise",choices=("clean","bias","correlated","independent","delay"),default="clean")
    parser.add_argument("--noise-level",type=float,default=0.)
    parser.add_argument("--residual",type=Path)
    parser.add_argument("--grasp-mode",choices=("stock","fixed","stable","perturbed","prefix"),default="stock")
    parser.add_argument("--grasp-bank",type=Path)
    parser.add_argument("--task-reference",choices=("reset","contact"),default="reset")
    parser.add_argument("--substitution",choices=("estimated-hand","estimated-rotation","both-estimated","both-true"))
    parser.add_argument("--estimator",type=Path)
    parser.add_argument("--record-estimation",action="store_true")
    parser.add_argument("--goal-control",choices=("actual","swap","hold"),default="actual")
    a = parser.parse_args()
    a.matrix = None
    evaluate.RUN = a.output
    evaluate.launch(evaluate.run, a)
