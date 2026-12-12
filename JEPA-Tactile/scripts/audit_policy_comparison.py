"""Independently score matched policy rollouts and verify the tactile input boundary."""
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
p.add_argument('--run',type=Path,required=True)
a=p.parse_args()
torch.set_num_threads(2)
metadata=json.loads((a.run/'results.json').read_text())
report={'conditions':{},'paired_differences':{}}
outcomes={};initials={};initial_forces={}
for row in metadata['rows']:
    name=row['name'];path=ROOT/row['checkpoint']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['checkpoint_sha256']
    actor,settings=load_actor(path)
    with np.load(a.run/f'{name}.npz') as f:
        state=f['states'];initial=f['initial'];goal=f['goal'];forces=f['forces'];actions=f['actions']
        ids=f['grasp_id'];angles=f['angles']
    if outcomes:
        np.testing.assert_array_equal(ids,grasp_ids)
        np.testing.assert_array_equal(angles,goal_angles)
    grasp_ids=ids;goal_angles=angles
    errors=angular_error(state[:,:,3:7],np.broadcast_to(goal[None],state[:,:,3:7].shape))
    drop=(np.linalg.norm(state[:,:,:3]-initial[None,:,:3],axis=-1)>=.1).any(0)
    success=(errors[-1]<=5)&~drop
    contact=(np.linalg.norm(forces[1:,:,-1].reshape(50,len(ids),4,4,3).sum(-2),axis=-1)>.05).sum(-1)
    held=(errors[-10:]<=5).all(0)&(contact[-10:]>=2).all(0)&~drop
    np.testing.assert_allclose(success.mean(),row['success'],atol=1e-6)
    np.testing.assert_allclose(drop.mean(),row['drops'],atol=1e-6)
    np.testing.assert_allclose(errors[-1].mean(),row['error'],atol=.01)
    for condition in row['goals']:
        mask=angles==condition['goal_degrees']
        np.testing.assert_allclose(success[mask].mean(),condition['success'],atol=1e-6)
    requested=torch.zeros(len(ids),3)
    requested[:,1]=torch.as_tensor(angles/30,dtype=torch.float32)
    previous=torch.zeros(len(ids),4);hidden=None;maximum=0.
    with torch.no_grad():
        for step in range(50):
            predicted,hidden=actor(torch.as_tensor(forces[step])[:,None],previous[:,None],requested[:,None],hidden)
            expected=torch.as_tensor(actions[step])
            if step%settings['decision_interval']==0:
                maximum=max(maximum,float((predicted[:,0]-expected).abs().max()))
                torch.testing.assert_close(predicted[:,0],expected,atol=1e-5,rtol=1e-4)
            else:
                torch.testing.assert_close(previous,expected,atol=0,rtol=0)
            previous=expected
    outcomes[name]={'success':success.astype(float),'hold':held.astype(float),'error':errors[-1]}
    initials[name]=initial;initial_forces[name]=forces[0]
    report['conditions'][name]=dict(checkpoint_sha256=row['checkpoint_sha256'],
        success=float(success.mean()),last_ten_step_hold=float(held.mean()),mean_error=float(errors[-1].mean()),
        drops=float(drop.mean()),maximum_action_replay_error=maximum,privileged_actor_input=False,
        by_goal={str(int(g)):dict(success=float(success[angles==g].mean()),hold=float(held[angles==g].mean())) for g in (15,-15,30,-30)})
groups=np.unique(grasp_ids)
rng=np.random.default_rng(9551)
draws=rng.integers(len(groups),size=(10000,len(groups)))
pairs=[('corrective_final','jepa_final'),('no_aux_final','jepa_final'),
    ('reference','reference_repeat'),('corrective_final','reference'),
    ('jepa_final','reference'),('no_aux_final','reference')]
for left,right in pairs:
    diff={}
    for metric in ('success','hold','error'):
        grouped=np.array([(outcomes[left][metric]-outcomes[right][metric])[grasp_ids==g].mean() for g in groups])
        diff[metric]=dict(difference=float(grouped.mean()),grasp_cluster_bootstrap_95_percent=np.percentile(grouped[draws].mean(1),[2.5,97.5]).tolist())
    diff['maximum_initial_state_difference']=float(np.max(np.abs(initials[left]-initials[right])))
    diff['maximum_initial_force_history_difference']=float(np.max(np.abs(initial_forces[left]-initial_forces[right])))
    assert diff['maximum_initial_state_difference']<3e-5
    assert diff['maximum_initial_force_history_difference']==0.
    report['paired_differences'][left+'-minus-'+right]=diff
report['limitations']='Ten reused validation grasp clusters and one training seed; exploratory intervals without multiplicity correction. Matched measured resets do not restore PhysX caches bitwise. No cross-task or held-out-generalization conclusion.'
(a.run/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
