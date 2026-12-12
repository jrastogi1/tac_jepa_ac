"""Independently score interventions and replay actions from permitted inputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from jepa_tactile.reorientation.progress import angular_error
from jepa_tactile.reorientation.tactile_ppo import load_actor

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,default=ROOT/'runs/autoresearch-v1/tactile-interventions/anchored-best')
a=p.parse_args()
metadata=json.loads((a.run/'results.json').read_text())
path=Path(metadata['checkpoint'])
path=path if path.is_absolute() else ROOT/path
assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['checkpoint_sha256']
actor,settings=load_actor(path)
torch.set_num_threads(2)
out={'checkpoint_sha256':metadata['checkpoint_sha256'],'conditions':{},'paired_differences':{}}
outcomes={}
initials={}
for row in metadata['rows']:
    mode=row['mode']
    with np.load(a.run/f'{mode}.npz') as f:
        states=f['states'];initial=f['initial'];goal=f['goal'];forces=f['forces'];actions=f['actions']
        grasps=f['grasp_id'];angles=f['angles']
    errors=angular_error(states[-1,:,3:7],goal)
    drops=(np.linalg.norm(states[:,:,:3]-initial[None,:,:3],axis=-1)>=.1).any(0)
    success=(errors<=5)&~drops
    np.testing.assert_allclose(success.mean(),row['success'],atol=1e-6)
    for condition in row['goals']:
        mask=angles==condition['goal_degrees']
        np.testing.assert_allclose(success[mask].mean(),condition['success'],atol=1e-6)
        np.testing.assert_allclose(errors[mask].mean(),condition['error'],atol=.01)
    target=torch.zeros(len(grasps),3)
    target[:,1]=torch.as_tensor(angles/30,dtype=torch.float32)
    previous=torch.zeros(len(grasps),4)
    hidden=None
    maximum=0.
    with torch.no_grad():
        for step in range(len(actions)):
            observed=torch.as_tensor(forces[step])
            if mode=='zero': observed=torch.zeros_like(observed)
            elif mode=='frozen': observed=torch.as_tensor(forces[0])
            elif mode=='shuffle': observed=observed[metadata['shuffle_donors']]
            predicted,hidden=actor(observed[:,None],previous[:,None],target[:,None],hidden)
            expected=torch.as_tensor(actions[step])
            if step%settings.get('decision_interval',1)==0:
                maximum=max(maximum,float((predicted[:,0]-expected).abs().max()))
                torch.testing.assert_close(predicted[:,0],expected,atol=1e-5,rtol=1e-4)
            else:
                torch.testing.assert_close(previous,expected,atol=0,rtol=0)
            previous=expected
    outcomes[mode]=success.astype(float)
    initials[mode]=initial
    out['conditions'][mode]=dict(success=float(success.mean()),error_degrees=float(errors.mean()),
        drops=float(drops.mean()),maximum_action_replay_error=maximum,
        replay_inputs=['saved measured tactile history with stated intervention','previous executed commands','explicit goal'],
        privileged_state_used_by_replay=False)
rng=np.random.default_rng(9400)
groups=np.unique(grasps)
draws=rng.integers(len(groups),size=(10000,len(groups)))
for mode in (['zero','frozen','shuffle']+(['normal_repeat'] if 'normal_repeat' in outcomes else [])):
    grouped=np.array([(outcomes['normal']-outcomes[mode])[grasps==g].mean() for g in groups])
    bootstrap=grouped[draws].mean(1)
    initial_difference=angular_error(initials['normal'][:,3:7],initials[mode][:,3:7])
    out['paired_differences']['normal-minus-'+mode]=dict(success_difference=float(grouped.mean()),
        grasp_cluster_bootstrap_95_percent=np.percentile(bootstrap,[2.5,97.5]).tolist(),
        initial_orientation_difference_p95_degrees=float(np.percentile(initial_difference,95)))
out['limitations']='One checkpoint and ten validation grasp clusters; exploratory intervals, no multiple-comparison correction. '
out['limitations']+='Zero/frozen interventions are outside the natural observation distribution. Solver caches are not bitwise restored. '
out['limitations']+='Action replay checks the deployed input boundary, not cross-task generalization.'
(a.run/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
