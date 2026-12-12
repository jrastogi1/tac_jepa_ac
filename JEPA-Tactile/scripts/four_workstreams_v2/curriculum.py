"""Reproduce the target curriculum failure and audit archived runtime settings."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import sys

out = Path(sys.argv[1])
source = Path("scripts/precision_stock_ppo/environment.py")
tree = ast.parse(source.read_text())
function = next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="set_curriculum")
scope = {"CURRICULUM": ((0,.2,3),(200,.1,10))}
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),"exec"),scope)
advance = scope["set_curriculum"]
dwell = SimpleNamespace(zero_=lambda:None)
env = SimpleNamespace(stage=-1,dwell=dwell)
advance(env,0)
advance(env,763,((0,.0872664626,30),))
assert (env.tolerance,env.required)==(.2,3)
advance(env,250)
assert (env.tolerance,env.required)==(.1,10)
runs = []
for path in sorted(Path("runs/four-workstreams/D").glob("*/training/training.jsonl")):
    pairs = set()
    for line in path.read_text().splitlines():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        pairs.add((x["tolerance_rad"],x["dwell_requirement"]))
    runs.append(dict(log=str(path),effective=sorted(pairs)))
out.parent.mkdir(parents=True,exist_ok=True)
tmp = out.with_suffix(".pending")
tmp.write_text(json.dumps(dict(audit=1,runs=runs,cause="Stage index equals zero in both schedules, so set_curriculum does not apply the target-specific values."),indent=2))
tmp.replace(out)
