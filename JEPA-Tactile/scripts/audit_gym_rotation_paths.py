"""Audit causal collected prefixes and, when present, corrective teacher labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from jepa_tactile.reorientation.progress import angular_error,relative_goal

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--protocol',type=Path,required=True)
a=p.parse_args()
metadata=json.loads((a.run/'results.json').read_text())
protocol=json.loads(a.protocol.read_text())
with np.load(a.run/'counterfactuals.npz') as source:
    data={key:source[key] for key in source.files}
assert set(data['grasp_id']).issubset(protocol['grasp_groups'][metadata['split']])
assert metadata['states']==len(data['length'])
assert hashlib.sha256((a.run/'source.py').read_bytes()).hexdigest()==metadata['source_sha256']
groups={}
for i,length in enumerate(data['length']):
    assert length in range(1,47,5)
    observed=data['prefix_observations'][i]
    previous=data['prefix_actions'][i]
    assert not previous[0].any()
    assert not observed[length:].any() and not previous[length:].any()
    np.testing.assert_array_equal(observed[1:length,:-1],observed[:length-1,1:])
    if length>1:
        blocks=previous[1:length].reshape(-1,5,4)
        np.testing.assert_array_equal(blocks,np.repeat(blocks[:,:1],5,axis=1))
    key=(int(data['grasp_id'][i]),float(data['collection_goal_degrees'][i]))
    groups.setdefault(key,[]).append(i)
for indices in groups.values():
    indices=sorted(indices,key=lambda i:data['length'][i])
    assert [int(data['length'][i]) for i in indices]==list(range(1,47,5))
    for first,second in zip(indices,indices[1:]):
        length=data['length'][first]
        for key in ('prefix_observations','prefix_actions'):
            np.testing.assert_array_equal(data[key][first,:length],data[key][second,:length])
        if 'student_action' in data:
            np.testing.assert_array_equal(data['prefix_actions'][second,length:length+5],
                np.repeat(data['student_action'][first,None],5,axis=0))
report=dict(split=metadata['split'],path_policy=metadata.get('path_policy','teacher'),
    prefixes=len(data['length']),paths=len(groups),unique_grasps=len(set(data['grasp_id'])),
    causal_history_shift=True,prefix_padding_zero=True,held_commands_aligned=True,
    overlapping_prefixes_identical=True,raw_dataset_sha256=hashlib.sha256((a.run/'counterfactuals.npz').read_bytes()).hexdigest())
if 'student_action' in data:
    import torch
    from jepa_tactile.reorientation.tactile_ppo import load_actor
    checkpoint=Path(metadata['student_checkpoint'])
    checkpoint=checkpoint if checkpoint.is_absolute() else ROOT/checkpoint
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==metadata['student_sha256']
    actor,settings=load_actor(checkpoint)
    assert settings['action_scale']==metadata['action_scale']
    torch.set_num_threads(2)
    maximum=0.
    with torch.no_grad():
        for start in range(0,len(data['length']),32):
            sl=slice(start,start+32)
            obs=torch.as_tensor(data['prefix_observations'][sl])
            command=torch.as_tensor(data['prefix_actions'][sl])
            goal=torch.zeros(len(obs),obs.shape[1],3)
            goal[:,:,1]=torch.as_tensor(data['collection_goal_degrees'][sl,None]/30.)
            predicted,_=actor(obs,command,goal)
            predicted=predicted[torch.arange(len(obs)),torch.as_tensor(data['length'][sl])-1]
            expected=torch.as_tensor(data['student_action'][sl])
            maximum=max(maximum,float((predicted-expected).abs().max()))
            torch.testing.assert_close(predicted,expected,atol=1e-5,rtol=1e-4)
    endpoint=data['after_quaternion'][:,0,:,-1]
    retained=data['retained'][:,0,:,-1]
    targets=np.stack([relative_goal(q[None],float(g))[0] for q,g in zip(data['initial_quaternion'],data['collection_goal_degrees'])])
    cost=angular_error(endpoint,np.broadcast_to(targets[:,None],endpoint.shape))+180*(~retained)
    chosen=cost.argmin(1)
    np.testing.assert_array_equal(data['student_action'],data['actions'][:,-1,0])
    np.testing.assert_array_equal(data['teacher_action'],data['actions'][np.arange(len(chosen)),chosen,0])
    np.testing.assert_allclose(cost[:,-1],data['student_branch_cost_degrees'],atol=1e-4)
    np.testing.assert_allclose(cost.min(1),data['teacher_branch_cost_degrees'],atol=1e-4)
    advantage=cost[:,-1]-cost.min(1)
    usable=retained.any(1)
    assert (advantage>=-1e-5).all()
    report.update(student_maximum_replay_error=maximum,privileged_student_input=False,
        prefixes_with_retained_candidate=int(usable.sum()),
        teacher_advantage_mean_degrees_including_drop_penalty=float(advantage.mean()),
        teacher_advantage_median_degrees_including_drop_penalty=float(np.median(advantage)),
        fraction_with_at_least_two_degree_correction=float((advantage>=2).mean()),
        by_goal={str(int(g)):dict(prefixes=int((data['collection_goal_degrees']==g).sum()),
            admissible_fraction=float(usable[data['collection_goal_degrees']==g].mean()),
            mean_advantage=float(advantage[data['collection_goal_degrees']==g].mean())) for g in (15,-15,30,-30)},
        interpretation='Branch improvements are privileged five-step labels, not continuous policy success. Negative raw states are retained.')
(a.run/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
