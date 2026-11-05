"""Create a fresh temporal-ablation run with read-only baseline checkpoint links."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline-root',type=Path,default=ROOT/'runs/reorientation-v3/size-20000');p.add_argument('--data',type=Path,default=ROOT/'data/reorientation-shared-v1/transitions.npz');p.add_argument('--index',type=Path,default=ROOT/'data/reorientation-temporal-v1/index.npz');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);reuse={}
for seed in [1,2,3]:
 for kind in ['jepa','mae','random']:
  source=(a.baseline_root/f'seed-{seed}'/kind).resolve();dest=a.output/'models'/f'seed-{seed}'/kind;dest.mkdir(parents=True)
  for name in ['model.pt','metrics.json']:(dest/name).symlink_to(source/name)
  reuse[f'{seed}/{kind}']=dict(source=str(source),checkpoint_sha256=hashlib.sha256((source/'model.pt').read_bytes()).hexdigest())
controls=['jepa_tactile/reorientation/env.py','jepa_tactile/reorientation/models.py','jepa_tactile/reorientation/planner.py','scripts/reorientation_evaluate.py','configs/reorientation-v1.json']
(a.output/'protocol.json').write_text(json.dumps(dict(reused_checkpoints=reuse,unchanged_controls_sha256={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest()for x in controls},dataset=str(a.data.resolve()),index=str(a.index.resolve()),context_sampling='All 20,000 current histories; unavailable longer targets masked at boundaries; matched context batches and masks in B/C/D',pretraining_inputs='Current masked forces, action prefix and horizon only; future forces enter the stop-gradient teacher',supervised_goal_cost=False),indent=2)+'\n')
