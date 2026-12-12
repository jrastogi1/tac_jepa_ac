"""Score future tactile prediction on saved continuous validation rollouts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from jepa_tactile.reorientation.models import Encoder
from jepa_tactile.reorientation.predictive_memory import MemoryPredictor
from jepa_tactile.reorientation.tactile_ppo import load_actor
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--checkpoint',default='latest.pt')
a=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(9510)
path=a.run/a.checkpoint
digest=hashlib.sha256(path.read_bytes()).hexdigest()
checkpoint=torch.load(path,map_location='cpu',weights_only=False)
settings=checkpoint['settings']
assert settings['actor_type']=='goal-free-memory'
actor,_=load_actor(path)
teacher=Encoder().eval().requires_grad_(False)
teacher.load_state_dict(checkpoint['teacher'])
mode=settings['jepa_mode']
predictor=MemoryPredictor() if mode=='memory' else nn.Sequential(nn.Linear(36,128),nn.GELU(),nn.Linear(128,32))
predictor.load_state_dict(checkpoint['predictor'])
predictor.eval().requires_grad_(False)
trajectory=a.run/f'validation-{checkpoint["iterations"]}.npz'
with np.load(trajectory) as f:
    observations=torch.as_tensor(f['forces'].transpose(1,0,2,3,4))
    commands=torch.as_tensor(f['actions'].transpose(1,0,2))
    angles=f['angles'];grasps=f['grasp_id']
previous=torch.cat((torch.zeros_like(commands[:,:1]),commands[:,:-1]),1)
rows=[]
with torch.no_grad():
    belief,_=actor.infer(observations[:,:-1],previous)
    terminal=observations[:,:,-1:,:,:].expand_as(observations)
    target_features=(teacher(actor.preprocess(terminal))-actor.latent_mean)/actor.latent_std
    feature_rows=target_features.flatten(0,1)
    centered=feature_rows-feature_rows.mean(0)
    eigenvalues=torch.linalg.eigvalsh(centered.T@centered/max(1,len(centered)-1)).clamp_min(0)
    probability=eigenvalues/eigenvalues.sum().clamp_min(1e-12)
    rank=float(torch.exp(-(probability*probability.clamp_min(1e-12).log()).sum())) if eigenvalues.sum()>0 else 0.
    for horizon in (MemoryPredictor.horizons if mode=='memory' else (1,)):
        steps=commands.shape[1]-horizon+1
        batch=commands.shape[0]
        context=belief[:,:steps].reshape(-1,128)
        current=target_features[:,:steps].reshape(-1,32)
        target=target_features[:,horizon:horizon+steps].reshape(-1,32)
        windows=torch.zeros(batch,steps,5,4)
        for offset in range(horizon):windows[:,:,offset]=commands[:,offset:offset+steps]
        windows=windows.flatten(0,1)
        permutation=torch.randperm(len(windows))
        correct=[];shuffled=[];no_memory=[]
        if mode=='encoder':
            encoded=actor.encode(observations[:,:steps]).reshape(-1,32)
        for start in range(0,len(context),512):
            sl=slice(start,start+512)
            if mode=='memory':
                index=torch.full((len(context[sl]),),MemoryPredictor.horizons.index(horizon),dtype=torch.long)
                predicted=current[sl]+predictor(context[sl],windows[sl],index)
                wrong=current[sl]+predictor(context[sl],windows[permutation[sl]],index)
                reset=current[sl]+predictor(torch.zeros_like(context[sl]),windows[sl],index)
                no_memory.append((reset-target[sl]).square().mean(-1))
            else:
                predicted=current[sl]+predictor(torch.cat((encoded[sl],windows[sl,0]),-1))
                wrong=current[sl]+predictor(torch.cat((encoded[sl],windows[permutation[sl],0]),-1))
            correct.append((predicted-target[sl]).square().mean(-1))
            shuffled.append((wrong-target[sl]).square().mean(-1))
        error=torch.cat(correct);wrong_error=torch.cat(shuffled)
        persistence=(current-target).square().mean(-1)
        row=dict(horizon=horizon,samples=len(error),prediction_mse=float(error.mean()),
            persistence_mse=float(persistence.mean()),prediction_over_persistence=float(error.mean()/persistence.mean().clamp_min(1e-12)),
            shuffled_over_correct=float(wrong_error.mean()/error.mean().clamp_min(1e-12)),
            by_goal={str(int(g)):dict(prediction_over_persistence=float(error.reshape(batch,steps)[angles==g].mean()/persistence.reshape(batch,steps)[angles==g].mean().clamp_min(1e-12))) for g in (15,-15,30,-30)})
        if no_memory:
            row['zero_memory_over_correct']=float(torch.cat(no_memory).mean()/error.mean().clamp_min(1e-12))
        rows.append(row)
assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Checkpoint changed during audit'
report=dict(checkpoint_sha256=digest,checkpoint=str(path),iteration=checkpoint['iterations'],mode=mode,
    trajectory=str(trajectory),trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
    unique_grasps=len(set(grasps)),target_effective_rank=rank,
    mean_target_feature_std=float(feature_rows.std(0).mean()),horizons=rows,
    limitations='Within-model prediction diagnostics on that policy\'s validation trajectories; different policies visit different states. Raw latent MSE is not comparable across target encoders. Shuffled actions and zero memory are input interventions. No pose is a prediction target.')
(a.run/f'prediction-audit-{checkpoint["iterations"]}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
