"""Matched raw and predictive-feature motion priors for geometric tracking."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
from torch import nn

from shared import PRIOR, angle,atomic,multiply,quat_conj
from estimate import Corpus
from geometric import exp
from models import mlp
from sensor import WIDTHS


class Motion(nn.Module):
    def __init__(self,sensor,horizon,feature='raw'):
        super().__init__()
        self.sensor,self.horizon,self.feature=sensor,horizon,feature
        self.encoder=None
        touch=WIDTHS[sensor]
        if feature!='raw':
            self.encoder=mlp([touch,128,32])
            self.encoder.requires_grad_(feature=='learned')
            touch=32
        self.embedding=mlp([68+touch,256,256])
        self.memory=nn.GRU(256,256)
        self.head=nn.Linear(256,6)

    def forward(self,x,h=None):
        if self.encoder is not None:
            x=torch.cat((x[...,:68],self.encoder(x[...,68:])),dim=-1)
        states,h=self.memory(self.embedding(x),h)
        z=self.head(states)
        return torch.cat((z[...,:3]*(.004*self.horizon),z[...,3:]*(.06*self.horizon)),-1),h


def slices(data,a,stage,seed):
    rng=np.random.default_rng(seed)
    for xx,yy,valid in data.groups(stage,a.batch,seed):
        x,y,m=[torch.as_tensor(v,device=a.device) for v in (xx,yy,valid)]
        for t in range(0,len(x)-a.horizon,64):
            k=min(t+64,len(x)-a.horizon)
            kept=m[t:k]&m[t+a.horizon:k+a.horizon]
            if not kept.any():
                break
            r=multiply(y[t+a.horizon:k+a.horizon,:,:4],quat_conj(y[t:k,:,:4]))
            c=y[t+a.horizon:k+a.horizon,:,4:7]-y[t:k,:,4:7]
            yield x[t:k],r,c,kept,t==0


def measure(net,data,a,stage):
    values=[]
    baseline=[]
    translation=[]
    with torch.no_grad():
        hidden=None
        for x,r,c,mask,first in slices(data,a,stage,8423):
            if first:
                hidden=None
            z,hidden=net(x,hidden)
            j=angle(exp(z[...,3:]),r)
            values.extend(torch.rad2deg(j[mask]).cpu().tolist())
            baseline.extend(torch.rad2deg(angle(exp(torch.zeros_like(z[...,3:])),r)[mask]).cpu().tolist())
            translation.extend(((z[...,:3]-c).norm(dim=-1)[mask]*1000).cpu().tolist())
    return dict(n=len(values),mean_deg=mean(values),constant_motion_deg=mean(baseline),mean_translation_mm=mean(translation))


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    data=Corpus(PRIOR/'data',a.sensor,a.fraction)
    net=Motion(a.sensor,a.horizon,a.feature).to(a.device)
    if a.encoder:
        src=torch.load(a.encoder,map_location=a.device,weights_only=True)
        if src['sensor']!=a.sensor:
            raise ValueError('Mismatched motion encoder sensor')
        net.encoder.load_state_dict(src['encoder'])
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=3e-4)
    a.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    step=targets=0
    while step<a.steps:
        h=None
        for x,r,c,valid,first in slices(data,a,'train',a.seed+step):
            if first:
                h=None
            p,h=net(x,h)
            h=h.detach()
            dr=angle(exp(p[...,3:]),r)[valid]
            dp=((p[...,:3]-c)/(.004*a.horizon))[valid]
            obj=(dr/(.06*a.horizon)).square().mean()+dp.square().mean()
            optimizer.zero_grad(set_to_none=True)
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            targets+=int(valid.sum())
            if step%1000==0:
                print(step,float(obj.detach()),flush=True)
            if step>=a.steps:
                break
    path=a.output/'prior.pt'
    tmp=path.with_suffix('.tmp')
    torch.save(dict(config=dict(sensor=a.sensor,horizon=a.horizon,feature=a.feature),model=net.state_dict()),tmp)
    tmp.replace(path)
    result=dict(steps=step,supervised_targets=targets,seconds=time.monotonic()-start,
                validation=measure(net,data,a,'validation'),test=measure(net,data,a,'test'),
                checkpoint=str(path),label_fraction=a.fraction,encoder=str(a.encoder) if a.encoder else None)
    atomic(a.output/'complete.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sensor',default='F1')
    p.add_argument('--feature',choices=('raw','random','learned','frozen'),default='raw')
    p.add_argument('--encoder',type=Path)
    p.add_argument('--horizon',type=int,choices=(1,5,10,30),default=1)
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--device',default='cuda:0')
    main(p.parse_args())
