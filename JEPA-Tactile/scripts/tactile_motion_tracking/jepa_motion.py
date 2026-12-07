"""Pretrain matched 32-dimensional F6 encoders on the continuous-motion corpus."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common_motion import atomic
from motion_fit import SpatialHistory,split,spatial_encoder

HORIZONS=(1,5,10,20,30)


def dataset(root):
    x,action,keep=[],[],[]
    for meta in sorted(root.glob('*/*/complete.json')):
        record=json.loads(meta.read_text())
        ids=[i for i,key in enumerate(record['reset_ids']) if split(key)=='train']
        if ids:
            with np.load(meta.parent/'observations.npz') as raw:
                x.append(raw['F6'][:,ids])
                action.append(raw['action'][:,ids])
                keep.append(raw['active'][:,ids])
    return tuple(np.concatenate(a,axis=1) for a in (x,action,keep))


def record_stats(train,valid):
    training=train[::7][valid[::7]].astype(np.float32)
    return torch.from_numpy(training.mean(0)),torch.from_numpy(training.std(0)).clamp_min(.04)


def variance_covar(z):
    centered=z-z.mean(0,keepdim=True)
    covariance=centered.T@centered/max(1,len(z)-1)
    variance=F.relu(.6-(covariance.diag()+.0001).sqrt()).mean()
    off=covariance-torch.diag_embed(covariance.diag())
    return variance+off.square().mean()


def train(spec,device):
    torch.set_num_threads(3)
    torch.manual_seed(spec['seed'])
    rng=np.random.default_rng(spec['seed'])
    src=Path(spec['data'])
    out=Path(spec['out'])
    mode=spec['representation']
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').is_file():
        return
    x,actions,active=dataset(src)
    mean,std=[a.to(device) for a in record_stats(x,active)]
    history=mode=='history'
    context=(SpatialHistory() if history else spatial_encoder()).to(device)
    target=copy.deepcopy(context).requires_grad_(False)
    decoder=nn.Sequential(nn.Linear(32,128),nn.ELU(),nn.Linear(128,576)).to(device)
    action_history=nn.GRU(16,32).to(device)
    horizon_features=nn.Embedding(len(HORIZONS),16).to(device)
    predictor=nn.Sequential(nn.Linear(32+32+16,128),nn.ELU(),nn.Linear(128,32)).to(device)
    optimizer=torch.optim.AdamW([p for m in (context,decoder,action_history,horizon_features,predictor) for p in m.parameters()],lr=3e-4)
    ema=.995
    reconstruction=mode in ('reconstruction','masked')
    labeled=0
    for i in range(1,spec['iterations']+1):
        lanes=rng.integers(x.shape[1],size=128)
        ticks=rng.integers(7 if history else 0,len(x)-max(HORIZONS),size=128)
        valid=active[ticks,lanes]
        lanes=lanes[valid]
        ticks=ticks[valid]
        raw=(torch.as_tensor(x[ticks,lanes],device=device).float()-mean)/std
        corrupted=raw.masked_fill(torch.rand_like(raw)<.30,0) if mode=='masked' else raw
        if history:
            frames=np.arange(-7,max(HORIZONS)+1)[:,None]+ticks
            session=(torch.as_tensor(x[frames,lanes],device=device).float()-mean)/std
            z=context(session[:8])[0][-1]
            with torch.no_grad():
                history_target=target(session)[0]
        else:
            z=context(corrupted)
        if reconstruction:
            loss=F.mse_loss(decoder(z),raw)
        else:
            steps=np.arange(max(HORIZONS))[:,None]+ticks
            action=torch.as_tensor(actions[steps,lanes],device=device).float()
            if mode=='shuffled':
                action=action[:,torch.randperm(len(lanes),device=device)]
            ordered,_=action_history(action) if mode in ('acted','shuffled','history') else (z.new_zeros((len(steps),len(z),32)),None)
            hl=[]
            for j,h in enumerate(HORIZONS):
                valid=torch.as_tensor(active[ticks+h,lanes],device=device)
                future=(torch.as_tensor(x[ticks+h,lanes],device=device).float()-mean)/std
                with torch.no_grad():
                    goal=history_target[h+7] if history else target(future)
                position=horizon_features.weight[j].expand(len(z),-1)
                output=predictor(torch.cat((z,ordered[h-1],position),-1))
                mse=(output-goal).square().mean(-1)
                hl.append((mse*valid).sum()/valid.sum().clamp_min(1))
            loss=torch.stack(hl).mean()+.25*variance_covar(z)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(context.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for w,e in zip(context.parameters(),target.parameters(),strict=True):
                e.lerp_(w,1-ema)
        labeled+=len(raw)
        if i in (1,500,1000,2000,spec['iterations']):
            covariance=torch.cov(z.detach().T)
            eig=torch.linalg.eigvalsh(covariance).clamp_min(0.)
            probability=eig/eig.sum().clamp_min(1e-8)
            rank=float((-(probability*probability.clamp_min(1e-8).log()).sum()).exp())
            atomic(out/f'update-{i:06d}.json',dict(loss=float(loss.detach()),embedding_std=float(z.detach().std(0).mean()),
                    effective_rank=rank,examples=labeled,updates=i))
    final=out/'encoder.pt'
    temp=final.with_suffix('.tmp')
    torch.save(dict(encoder=context.state_dict(),mean=mean,std=std,spec=spec),temp)
    temp.replace(final)
    atomic(out/'complete.json',dict(checkpoint=str(final),examples=labeled,ema=ema,horizons=HORIZONS,latent_width=32))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    train(json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))],a.device)
