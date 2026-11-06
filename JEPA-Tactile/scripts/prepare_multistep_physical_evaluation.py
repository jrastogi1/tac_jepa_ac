"""Isolate 3,000-update physical evaluation and preserve source checkpoints."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/action-temporal-jepa-3000-v1/evaluation-v1';OUT.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
controls=['jepa_tactile/reorientation/env.py','jepa_tactile/reorientation/models.py','jepa_tactile/reorientation/planner.py','scripts/reorientation_evaluate.py','configs/reorientation-v1.json']
sources={}
for s in (1,2,3):
 for arm,source in [('sum-3000',ROOT/f'runs/action-temporal-jepa-3000-v1/sum-continued/seed-{s}/pretraining.pt'),('mean-3000',ROOT/f'runs/action-temporal-jepa-3000-v1/mean-fresh/seed-{s}/pretraining.pt'),('action-k1',ROOT/f'runs/action-temporal-jepa-v1/models/seed-{s}/jepa_action_k1/model.pt')]:
  sources[f'{s}/{arm}']=dict(source=str(source.relative_to(ROOT)),sha256=sha(source))
  if arm=='action-k1':
   dest=OUT/f'models/seed-{s}/{arm}';dest.mkdir(parents=True)
   for name in ('model.pt','metrics.json'):(dest/name).symlink_to(source.parent/name)
protocol=dict(seeds=[1,2,3],arms=['action-k1','sum-3000','mean-3000'],sources=sources,unchanged_controls_sha256={f:sha(ROOT/f)for f in controls},dataset='data/reorientation-shared-v1/transitions.npz',dataset_sha256=sha(ROOT/'data/reorientation-shared-v1/transitions.npz'),index='data/reorientation-temporal-v1/index.npz',references='data/reorientation-goals-v1',dynamics_updates=2500,batch=256,learning_rate=3e-4,supervised_goal_cost=False,notes='Only the multi-step 3,000-update checkpoints are evaluated. Previous action-conditioned one-step JEPA is the original frozen-encoder/dynamics baseline, reevaluated in the same physical run.')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');print(OUT)
