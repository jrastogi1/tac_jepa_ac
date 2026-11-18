"""Training-only reference chronology, success, teacher labels and policy capacity."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from jepa_tactile.reorientation.progress import relative_goal,angular_error
from jepa_tactile.reorientation.progress_bc import BCPolicy
r=progress_run(ROOT);d=np.load(r/'bc-data/demonstrations.npz');p=json.loads((r/'protocol.json').read_text());refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');assert set(d['grasp_id'])<=set(p['grasp_groups']['train']);assert not set(d['grasp_id'])&set(p['grasp_groups']['validation']+p['grasp_groups']['test'])
for i,g in enumerate(d['grasp_id']):
 assert np.array_equal(d['actions'][i],np.repeat(refs['action'][g,None].astype(np.float32),25,0))
 assert np.array_equal(d['observations'][i,1:,:-1],d['observations'][i,:-1,1:])
 goal=relative_goal(d['poses'][i,:1,3:7],15);assert angular_error(d['poses'][i,-1:,3:7],goal)[0]<=5
 assert np.all(np.linalg.norm(d['poses'][i,:,:3]-d['poses'][i,:1,:3],axis=-1)<.10)
assert len(np.unique(d['grasp_id']))==len(d['grasp_id'])
small=BCPolicy(32,1);raw=BCPolicy(480,1);assert all(torch.equal(a,b)for a,b in zip(small.core.parameters(),raw.core.parameters()))
action=small(torch.randn(7,32),torch.randn(7,3));assert action.shape==(7,4)and action.abs().max()<=1
print('PASS: training-only unique-grasp reference demos, causal before-action histories, exact teacher synergy labels, physical success/retention, bounded BC outputs and identical policy cores after projection.')
