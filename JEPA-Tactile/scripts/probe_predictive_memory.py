"""Frozen-feature orientation probes; pose labels never update the tactile actor."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from jepa_tactile.reorientation.tactile_ppo import load_actor,relative_rotvec
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--data',type=Path,default=ROOT/'runs/autoresearch-v1/refined-paths')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(9560)
digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
actor,settings=load_actor(a.checkpoint)
assert settings['actor_type']=='goal-free-memory'
protocol=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
features={};targets={};groups={};sources={}
with torch.no_grad():
    for split in ('train','validation'):
        path=a.data/split/'counterfactuals.npz'
        with np.load(path) as f:
            obs=f['prefix_observations'];previous=f['prefix_actions'];length=f['length']
            current=f['current_quaternion'];initial=f['initial_quaternion'];groups[split]=f['grasp_id']
        metadata=json.loads(path.with_name('results.json').read_text())
        assert metadata['split']==split
        assert set(groups[split]).issubset(protocol['grasp_groups'][split])
        previous=previous*(metadata['action_scale']/settings['action_scale'])
        targets[split]=relative_rotvec(torch.as_tensor(initial),torch.as_tensor(current)).numpy()*180/np.pi
        collected={key:[] for key in ('current_forces','force_history','encoder','memory','commands')}
        for start in range(0,len(length),32):
            stop=min(start+32,len(length));sl=slice(start,stop)
            raw=torch.as_tensor(obs[sl]);commands=torch.as_tensor(previous[sl]);last=torch.as_tensor(length[sl]-1)
            rows=torch.arange(stop-start)
            memory,_=actor.infer(raw,commands)
            present=raw[rows,last]
            normalized=actor.preprocess(present)
            collected['current_forces'].append(normalized[:,-1].flatten(1).numpy())
            collected['force_history'].append(normalized.flatten(1).numpy())
            collected['encoder'].append(actor.encode(present).numpy())
            collected['memory'].append(memory[rows,last].numpy())
            elapsed=last.float()[:,None]
            # Prefix padding is zero, so summing is causal at the chosen endpoint.
            total=commands.sum(1)
            summary=torch.cat((commands[rows,last],total,total/elapsed.clamp_min(1),elapsed/50),1)
            collected['commands'].append(summary.numpy())
        features[split]={key:np.concatenate(value).astype(np.float64) for key,value in collected.items()}
        sources[split]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),prefixes=len(length),unique_grasps=len(set(groups[split])))
assert set(groups['train']).isdisjoint(groups['validation'])
rows=[];weights={}
for name,x in features['train'].items():
    mean=x.mean(0);std=x.std(0).clip(1e-6)
    train=(x-mean)/std;valid=(features['validation'][name]-mean)/std
    y=targets['train'].astype(np.float64);intercept=y.mean(0)
    weight=np.linalg.solve(train.T@train+np.eye(train.shape[1]),train.T@(y-intercept))
    prediction=valid@weight+intercept
    train_error=train@weight+intercept-y
    error=prediction-targets['validation']
    rows.append(dict(features=name,dimensions=x.shape[1],
        train_rotvec_l2_error_degrees=float(np.linalg.norm(train_error,axis=1).mean()),
        validation_rotvec_l2_error_degrees=float(np.linalg.norm(error,axis=1).mean()),
        validation_axis_mae_degrees=np.abs(error).mean(0).tolist(),
        per_grasp_l2_error_degrees={str(int(g)):float(np.linalg.norm(error[groups['validation']==g],axis=1).mean()) for g in np.unique(groups['validation'])}))
    for key,value in dict(weight=weight,mean=mean,std=std,intercept=intercept,prediction=prediction).items():weights[name+'__'+key]=value
assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==digest
a.output.mkdir(parents=True,exist_ok=False)
np.savez_compressed(a.output/'probes.npz',**weights)
report=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=digest,sources=sources,rows=rows,
    fit='Train-standardized ridge regression, fixed lambda=1, training labels only; no actor updates',
    target='Current reset-relative rotation vector in degrees; Euclidean probe error is not the final quaternion success criterion',
    limitations='Post-hoc linear probes on privileged teacher paths. Same frozen actor, matched train/validation paths and disjoint grasps. No goal is a feature. This measures decodability and does not demonstrate physical control or cross-task transfer.')
(a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
