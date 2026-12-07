"""Causal tactile JEPA and reconstruction encoders on matched trajectories."""
import argparse
import copy
from pathlib import Path
import time

from base import atomic
import numpy as np
import torch
from torch import nn
from estimate import Corpus
from models import mlp
from sensor import WIDTHS

HORIZONS=(1,5,10,20,40)


class Objective(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.encoder=mlp([width,128,32])
        self.target=copy.deepcopy(self.encoder).requires_grad_(False)
        self.history=nn.GRU(32,128,batch_first=True)
        self.actions=nn.GRU(16,64,batch_first=True)
        self.prediction=mlp([128+(64 if mode=='ordered' else 16 if mode=='summary' else 0)+1,128,32])
        self.decode=mlp([32,128,width])

    def predict(self,context,commands,offset,control='correct'):
        z=self.encoder(context)
        u=self.history(z)[1][0]
        blocks=[u,u.new_full((len(u),1),offset/40)]
        if control=='shuffle':
            commands=commands.roll(1,0)
        if control=='zero':
            commands=torch.zeros_like(commands)
        if self.mode=='ordered':
            blocks.append(self.actions(commands)[1][0])
        if self.mode=='summary':
            blocks.append(commands.mean(1))
        return self.prediction(torch.cat(blocks,dim=-1))

    @torch.no_grad()
    def update_target(self):
        for target,online in zip(self.target.parameters(),self.encoder.parameters()):
            target.lerp_(online,.01)


def inputs(data,stage,a,epoch):
    rng=np.random.default_rng(a.seed+epoch)
    for x,_,valid in data.groups(stage,64,a.seed+epoch):
        candidates=np.argwhere(valid[a.context-1:-max(HORIZONS)]&valid[a.context-1+max(HORIZONS):])
        if not len(candidates):
            continue
        ix=rng.choice(len(candidates),a.batch,replace=len(candidates)<a.batch)
        ticks,lanes=(candidates[ix]+[a.context-1,0]).T
        times=ticks[:,None]+np.arange(1-a.context,1)
        t=torch.from_numpy(x[times,lanes[:,None],68:]).to(a.device)
        # Row t+1 contains the clipped action executed between t and t+1.
        future=ticks[:,None]+np.arange(1,max(HORIZONS)+1)
        f=torch.from_numpy(x[future,lanes[:,None],68:]).to(a.device)
        u=torch.from_numpy(x[future,lanes[:,None],32:48]).to(a.device)
        yield t,f,u


@torch.no_grad()
def evaluate(model,data,a):
    results={}
    latents=[]
    for context,future,actions in inputs(data,'validation',a,924):
        if model.mode=='reconstruction':
            code=model.encoder(context[:,-1])
            results.setdefault('reconstruction',[]).append(float((model.decode(code)-context[:,-1]).square().mean()))
            latents.append(code)
            continue
        latents.append(model.target(context[:,-1]))
        for offset in a.horizons:
            target=model.target(future[:,offset-1])
            persistence=model.target(context[:,-1])
            results.setdefault(f'persistence-{offset}',[]).append(float((target-persistence).square().mean()))
            for control in ('correct','shuffle','zero'):
                pred=model.predict(context,actions[:,:offset],offset,control)
                results.setdefault(f'{control}-{offset}',[]).append(float((target-pred).square().mean()))
    z=torch.cat(latents)
    cov=torch.cov(z.T)
    spectrum=torch.linalg.eigvalsh(cov.cpu()).clamp_min(0)
    weights=spectrum/spectrum.sum().clamp_min(1e-9)
    return dict(metrics={key:float(np.mean(v)) for key,v in results.items()},
                effective_rank=float(torch.exp(-(weights*weights.clamp_min(1e-9).log()).sum())),
                eigenvalues=spectrum.tolist())


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    start=time.monotonic()
    data=Corpus(a.data,a.sensor)
    model=Objective(WIDTHS[a.sensor],a.mode).to(a.device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4)
    a.output.mkdir(parents=True,exist_ok=True)
    step=epoch=0
    while step<a.steps:
        advanced=False
        for context,future,actions in inputs(data,'train',a,epoch):
            code=model.encoder(context[:,-1])
            var=(1-code.std(0)).clamp_min(0).mean()
            if a.mode=='reconstruction':
                objective=(model.decode(code)-context[:,-1]).square().mean()
            else:
                terms=[]
                for offset in a.horizons:
                    pred=model.predict(context,actions[:,:offset],offset)
                    with torch.no_grad():
                        target=model.target(future[:,offset-1])
                    terms.append((pred-target).square().mean())
                objective=torch.stack(terms).mean()+.08*var
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            model.update_target()
            step+=1
            advanced=True
            if step%1000==0:
                print(step,float(objective.detach()),flush=True)
            if step>=a.steps:
                break
        if not advanced:
            raise ValueError('No valid causal contexts')
        epoch+=1
    checkpoint=a.output/'encoder.pt'
    temp=checkpoint.with_suffix('.tmp')
    torch.save(dict(sensor=a.sensor,mode=a.mode,encoder=model.encoder.state_dict(),
                    predictor=model.state_dict()),temp)
    temp.replace(checkpoint)
    atomic(a.output/'complete.json',dict(**evaluate(model,data,a),mode=a.mode,sensor=a.sensor,
                steps=step,training_contexts=step*a.batch,context=a.context,horizons=a.horizons,
                seconds=time.monotonic()-start,checkpoint=str(checkpoint)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sensor',choices=WIDTHS,required=True)
    p.add_argument('--mode',choices=('observation','summary','ordered','reconstruction'),required=True)
    p.add_argument('--horizons',type=int,nargs='+',choices=HORIZONS,default=HORIZONS)
    p.add_argument('--context',type=int,default=32)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--device',default='cuda:0')
    main(p.parse_args())
