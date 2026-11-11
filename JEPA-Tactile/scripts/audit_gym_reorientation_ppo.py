"""Independently rescore saved native rollouts and replay an old actor trace."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from jepa_tactile.reorientation.tactile_ppo import load_actor

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--evaluation',type=Path,required=True)
p.add_argument('--old-validation',type=Path,required=True)
a = p.parse_args()
result = json.loads((a.evaluation/'results.json').read_text())
manifest = json.loads((a.evaluation/'manifest.json').read_text())
with np.load(a.evaluation/'trajectories.npz') as f:
    data = {key:f[key] for key in f.files}
with np.load(a.old_validation) as f:
    old = {key:f[key] for key in f.files}
current = Rotation.from_quat(data['states'][-1,:,3:7][:,[1,2,3,0]])
target = Rotation.from_quat(data['goal'][:,[1,2,3,0]])
initial = Rotation.from_quat(data['initial'][:,3:7][:,[1,2,3,0]])
error = np.degrees((current.inv()*target).magnitude())
dropped = (np.linalg.norm(data['states'][:,:,:3]-data['initial'][None,:,:3],axis=-1)>=.1).any(0)
success = (error<=5)&~dropped
assert np.array_equal(success,data['success']) and np.array_equal(dropped,data['dropped'])
assert np.isfinite(data['states']).all() and np.isfinite(data['forces']).all()
assert np.abs(data['actions']).max()<=1
delta = (target*initial.inv()).as_rotvec(degrees=True)
expected = np.zeros_like(delta);expected[:,1] = data['angles']
assert np.max(np.abs(delta-expected))<1e-4
validation = data['split']=='validation'
assert np.array_equal(old['grasp_id'],data['grasp_id'][validation])
assert np.array_equal(old['angles'],data['angles'][validation])
for name,row in result['rows'].items():
    mask = data['split']==name
    assert row['episodes']==int(mask.sum()) and row['successes']==int(success[mask].sum())
    assert row['success_rate']==float(success[mask].mean())
    assert row['drop_rate']==float(dropped[mask].mean())
actor,settings = load_actor(manifest['checkpoint'],'cpu')
torch.set_num_threads(2)
goal = torch.zeros(len(old['angles']),3)
goal[:,1] = torch.tensor(old['angles']/30,dtype=torch.float32)
previous = torch.zeros(len(goal),4);hidden=None;discrepancies=[]
with torch.inference_mode():
    for step in range(50):
        mean,hidden = actor(torch.from_numpy(old['forces'][step])[:,None],previous[:,None],goal[:,None],hidden)
        if step%settings.get('decision_interval',1)==0:
            previous = mean[:,0]
        discrepancies.append(float((previous-torch.from_numpy(old['actions'][step])).abs().max()))
if max(discrepancies)>3e-5:
    raise AssertionError(('Old actor action replay differs',max(discrepancies)))
old_force = old['forces'][0].mean(1)
native_force = data['forces'][0,validation].mean(1)
cosine = (old_force*native_force).sum((1,2))/np.maximum(np.linalg.norm(old_force,axis=(1,2))*np.linalg.norm(native_force,axis=(1,2)),1e-9)
audit = dict(passed=True,independent_scipy_success_and_drop_counts_match=True,
             correct_world_y_goal_rotations=True,matched_validation_assignments=True,
             max_torch_scipy_error_difference_degrees=float(np.abs(error-data['error_degrees']).max()),
             max_old_trace_action_error=max(discrepancies),old_trace_action_tolerance=3e-5,
             initial_force_old_native_cosine_quantiles=np.quantile(cosine,[0,.25,.5,.75,1]).tolist(),
             initial_force_rms_old=float(np.sqrt((old_force*old_force).mean())),
             initial_force_rms_native=float(np.sqrt((native_force*native_force).mean())),
             all_initial_native_histories_have_force=bool((np.abs(data['forces'][0]).max((1,2,3))>1e-5).all()),
             interpretation='The loaded actor reproduces old recorded actions on old observations; native rollout differences are not an actor-loading or scoring error. This does not isolate engine changes from asset-port differences.')
(a.evaluation/'independent-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
