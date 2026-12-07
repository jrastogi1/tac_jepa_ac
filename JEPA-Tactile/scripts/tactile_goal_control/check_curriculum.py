"""Exercise the actual curriculum method against prior and resumed state."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.precision_stock_ppo.task_math import CURRICULUM,curriculum_parameters,dwell_update
import torch

path=Path("scripts/precision_stock_ppo/environment.py")
tree=ast.parse(path.read_text())
method=next(node for node in ast.walk(tree)
            if isinstance(node,ast.FunctionDef) and node.name=="set_curriculum")
scope=locals().copy()
exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),scope)
apply=scope["set_curriculum"]
target=((0,math.radians(10),5),(16022,math.radians(7.5),10),
        (16785,math.radians(5),15),(17548,math.radians(5),30))
env=SimpleNamespace(stage=-1,dwell=torch.ones(2,dtype=torch.long))
apply(env,0)
assert (env.stage,env.tolerance,env.required)==(0,.2,3)
apply(env,15259,target)
assert (env.stage,env.tolerance,env.required)==(0,target[0][1],5)
assert not env.dwell.any()
env.dwell.fill_(4)
apply(env,15260,target)
assert env.dwell.tolist()==[4,4]
# Reload an environment which has only applied the stock constructor settings.
fresh=SimpleNamespace(stage=-1,dwell=torch.ones(2,dtype=torch.long))
apply(fresh,0)
apply(fresh,17548,target)
assert (fresh.stage,fresh.tolerance,fresh.required)==(3,target[3][1],30)
current=torch.tensor([29,29])
_,award=dwell_update(torch.tensor([.06,.10]),torch.tensor([True,True]),current,
                    torch.tensor([False,False]),fresh.tolerance,fresh.required)
assert award.tolist()==[True,False]
destination=Path(sys.argv[1])
destination.parent.mkdir(parents=True,exist_ok=True)
temp=destination.with_suffix('.tmp')
temp.write_text(json.dumps(dict(verified=True,effective_rad=fresh.tolerance,dwell=fresh.required)))
temp.replace(destination)
