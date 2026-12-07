"""Launch the unmodified vendored Isaac Lab RSL-RL entry point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

from common import ROOT

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--envs',type=int)
p.add_argument('--iterations',type=int)
p.add_argument('--seed',type=int,default=2501)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
repo=ROOT/'external/IsaacLab'
entry=repo/'scripts/reinforcement_learning/rsl_rl/train.py'
config=repo/'source/isaaclab_tasks/isaaclab_tasks/direct/allegro_hand/agents/rsl_rl_ppo_cfg.py'
(a.output/'provenance.json').write_text(json.dumps(dict(
    task='Isaac-Repose-Cube-Allegro-Direct-v0',seed=a.seed,envs_override=a.envs,
    iterations_override=a.iterations,entry_sha256=hashlib.sha256(entry.read_bytes()).hexdigest(),
    config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),rsl_rl='3.1.2'),indent=2))
(a.output/'upstream-agent-config.py').write_bytes(config.read_bytes())
sys.path.insert(0,str(ROOT/'.cache/contact-hierarchy/stock-deps'))
sys.path.insert(0,str(repo/'source/isaaclab_rl'))
sys.path.insert(0,str(entry.parent))
os.environ['GIT_PYTHON_GIT_EXECUTABLE'] = str(ROOT/'.cache/contact-hierarchy/bin/git')
sys.argv=[str(entry),'--task','Isaac-Repose-Cube-Allegro-Direct-v0','--headless','--seed',str(a.seed),
          '--kit_args=--/app/fastShutdown=true']
if a.envs:
    sys.argv.extend(['--num_envs',str(a.envs)])
if a.iterations:
    sys.argv.extend(['--max_iterations',str(a.iterations)])
os.chdir(a.output)
try:
    runpy.run_path(str(entry),run_name='__main__')
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
