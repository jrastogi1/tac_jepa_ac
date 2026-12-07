"""Matched state estimators over the synchronized spatial contact corpus."""
import argparse
import functools
import json
from pathlib import Path
import sys
import time

from base import ROOT, atomic
from models import mlp
import numpy as np
import torch
from torch import nn
from sensor import SELECTED, WIDTHS
from sensors import split
sys.path.insert(0,str(ROOT/'scripts/tactile_state_estimation'))
from estimator import Estimate, cube_group, integrate, losses
from task_math import angle, multiply


def rotation_quaternion(matrix):
    a,b,c,d,e,f,g,h,i=matrix.flatten(-2).unbind(-1)
    squared=torch.stack((1+a+e+i,1+a-e-i,1-a+e-i,1-a-e+i),-1)
    qw,qx,qy,qz=squared.unbind(-1)
    forms=torch.stack((torch.stack((qw,h-f,c-g,d-b),-1),torch.stack((h-f,qx,b+d,c+g),-1),
                       torch.stack((c-g,b+d,qy,f+h),-1),torch.stack((d-b,c+g,f+h,qz),-1)),-2)
    best=squared.argmax(-1)
    index=best[...,None,None].expand(*best.shape,1,4)
    return nn.functional.normalize(forms.gather(-2,index).squeeze(-2),dim=-1)


class SpatialEstimate(Estimate):
    def __init__(self,sensor,arch,encoded=False):
        super().__init__({'constant':'E0','instant':'E2','persistent':'E6','recursive':'E8','rotation6d':'E6'}[arch])
        self.rotation6d=arch=='rotation6d'
        self.contact_encoder=mlp([WIDTHS[sensor],128,32]).requires_grad_(False) if encoded else None
        width=68+(32 if encoded else WIDTHS[sensor])
        self.input_center=torch.zeros(width)
        self.input_scale=torch.ones(width)
        self.embedding[0]=nn.Linear(width,256)
        if self.rotation6d:
            self.head=nn.Linear(256,15)
            nn.init.normal_(self.head.weight,std=.004)
            nn.init.zeros_(self.head.bias)

    def features(self,x):
        if self.contact_encoder is None:
            return x
        return torch.cat((x[...,:68],self.contact_encoder(x[...,68:])),dim=-1)

    def forward(self,x,h=None,orientation=None,at_reset=None,force_orientation=None):
        if not self.rotation6d:
            return super().forward(x,h,orientation,at_reset,force_orientation)
        normalize=nn.functional.normalize
        features=((self.features(x)-self.input_center)/self.input_scale).clamp(-12,12)
        v,h=self.memory(self.embedding(features),h)
        z=self.head(v)
        first=normalize(z[...,:3]+z.new_tensor([1,0,0]),dim=-1)
        second=z[...,3:6]+z.new_tensor([0,1,0])
        second=normalize(second-(first*second).sum(-1,keepdim=True)*first,dim=-1)
        third=torch.linalg.cross(first,second)
        rel=rotation_quaternion(torch.stack((first,second,third),dim=-1))
        pose=normalize(multiply(rel,x[...,64:68]),dim=-1)
        return torch.cat((pose,z[...,6:]*self.state_scale+self.state_center),dim=-1),h,None


class Corpus:
    def __init__(self,root,sensor,fraction=1.,selection=None):
        self.sensor=sensor
        self.paths=sorted(root.glob('*/shard-*/complete.json'))
        self.metas=[json.loads(p.read_text()) for p in self.paths]
        self.fraction=fraction
        self.selection=selection
        if not self.paths:
            raise RuntimeError(f'No completed data at {root}')

    @functools.lru_cache(maxsize=2)
    def load(self,i):
        with np.load(self.paths[i].parent/'transitions.npz') as f:
            common=f['common']
            if self.sensor in SELECTED:
                force=f['F7'].reshape(*common.shape[:2],16*19,4)[:,:,self.selection[self.sensor]].reshape(
                    *common.shape[:2],-1).astype(np.float32)
            else:
                force=f[self.sensor].astype(np.float32) if self.sensor!='F0' else common[...,:0]
            x=np.concatenate((common[...,:64],common[...,66:70],force),-1)
            return x,f['state'],f['active']

    def groups(self,stage,batch,seed):
        rng=np.random.default_rng(seed)
        for i in rng.permutation(len(self.paths)):
            x,y,active=self.load(int(i))
            lanes=np.array([j for j,key in enumerate(self.metas[i]['reset_ids']) if split(key)==stage],dtype=int)
            if stage=='train' and self.fraction<1:
                lanes=np.random.default_rng(814+i).permutation(lanes)[:max(1,round(len(lanes)*self.fraction))]
            for k in range(0,len(lanes),batch):
                idx=lanes[k:k+batch]
                yield x[:,idx],y[:,idx],active[:,idx]


def run_model(net,x,h=None,q=None,first=False):
    if net.arch=='E0':
        z=net.state_center.expand(*x.shape[:2],9).clone()
        z[...,3:]=0
        return torch.cat((x[...,64:68],z),-1),None,None
    if first and net.arch=='E8':
        reset=torch.ones(x.shape[1],device=x.device,dtype=torch.bool)
    else:
        reset=None
    return net(x,h,q,reset)


@torch.no_grad()
def measure(net,data,stage,a):
    e=[]
    sym=[]
    elapsed=[]
    local={d:[] for d in (1,5,10,30)}
    group=cube_group(a.device)
    net.eval()
    for bundle in data.groups(stage,a.batch,a.seed):
        x,y,mask=(torch.as_tensor(z,device=a.device) for z in bundle)
        pred=run_model(net,x,first=True)[0][...,:4]
        actual=y[...,:4]
        e.append(torch.rad2deg(angle(pred[mask],actual[mask])).cpu().numpy())
        truth=multiply(actual[mask][:,None].expand(-1,24,4),
                       group[None].expand(int(mask.sum()),-1,-1))
        sym.append(torch.rad2deg(angle(pred[mask][:,None].expand_as(truth),truth).amin(-1)).cpu().numpy())
        elapsed.append(mask.nonzero()[:,0].cpu().numpy()/30)
        from common import quat_conj
        for lag in local:
            before=multiply(pred[lag:],quat_conj(pred[:-lag]))
            target=multiply(actual[lag:],quat_conj(actual[:-lag]))
            valid=mask[lag:]&mask[:-lag]
            local[lag].append(torch.rad2deg(angle(before[valid],target[valid])).cpu().numpy())
    e,s,t=map(np.concatenate,(e,sym,elapsed))
    return dict(n=len(e),mean_deg=float(e.mean()),median_deg=float(np.median(e)),
                p90_deg=float(np.quantile(e,.9)),p95_deg=float(np.quantile(e,.95)),
                symmetry_aware_mean_deg=float(s.mean()),
                within={i:float(np.mean(e<=i)) for i in (2,5,10,20,30)},
                local_error={i:float(np.concatenate(v).mean()) for i,v in local.items() if sum(map(len,v))},
                by_time={f'{lo}-{hi}':float(e[m].mean()) for lo,hi in zip([0,.5,1,2,5,10],[.5,1,2,5,10,20])
                         if (m:=(t>=lo)&(t<hi)).any()})


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    start=time.monotonic()
    data=Corpus(a.data,a.sensor,a.fraction,json.loads(a.site_selection.read_text()) if a.site_selection else None)
    net=SpatialEstimate(a.sensor,a.arch,bool(a.encoder)).to(a.device)
    if a.encoder:
        saved=torch.load(a.encoder,map_location=a.device,weights_only=True)
        if saved['sensor']!=a.sensor:
            raise ValueError('Fixed encoder and sensor corpus differ')
        net.contact_encoder.load_state_dict(saved['encoder'])
    samples=[]
    truth=[]
    for x,y,mask in data.groups('train',32,a.seed):
        samples.append(x[mask][::64])
        truth.append(y[mask][::64,4:])
    s,t=[torch.from_numpy(np.concatenate(v)).to(a.device) for v in (samples,truth)]
    with torch.no_grad():
        s=net.features(s)
    net.input_center.copy_(s.mean(0))
    net.input_scale.copy_(s.std(0).clamp_min(.01))
    net.state_center.copy_(t.mean(0))
    net.state_scale.copy_(t.std(0).clamp_min(.001))
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4)
    a.output.mkdir(parents=True,exist_ok=True)
    budget=0 if a.arch=='constant' else a.steps
    step=examples=0
    best=float('inf')
    while step<budget:
        for bundle in data.groups('train',a.batch,a.seed+step):
            net.train()
            x,y,valid=(torch.as_tensor(v,device=a.device) for v in bundle)
            h=q=previous=None
            for k in range(0,len(x),a.tbptt):
                end=k+a.tbptt
                mask=valid[k:end]
                if not mask.any():
                    break
                z,h,delta=run_model(net,x[k:end],h,q,k==0)
                loss,_=losses(z,y[k:end],mask,net.state_scale,delta,previous)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
                step+=1
                examples+=int(mask.sum())
                q=z[-1,:,:4].detach()
                h=h.detach() if h is not None else None
                previous=y[end-1,:,:4] if end<=len(y) else y[-1,:,:4]
                if step in (5000,10000,25000,50000,budget):
                    v=measure(net,data,'validation',a)
                    row=dict(step=step,supervised_examples=examples,validation=v)
                    atomic(a.output/f'validation-{step:06d}.json',row)
                    save(a,net,opt,step,a.output/f'step-{step:06d}.pt')
                    if v['mean_deg']<best:
                        best=v['mean_deg']
                        save(a,net,opt,step,a.output/'best.pt')
                    net.train()
                if step>=budget:
                    break
            if step>=budget:
                break
    if budget==0:
        save(a,net,opt,step,a.output/'best.pt')
    package=torch.load(a.output/'best.pt',map_location=a.device,weights_only=True)
    net.load_state_dict(package['model'])
    result=dict(sensor=a.sensor,arch=a.arch,updates=step,seed=a.seed,
                steps_seen=examples,checkpoint=str(a.output/'best.pt'),
                validation=measure(net,data,'validation',a),test=measure(net,data,'test',a),
                seconds=time.monotonic()-start,shards=len(data.paths),label_fraction=a.fraction,
                encoder=str(a.encoder) if a.encoder else None)
    atomic(a.output/'complete.json',result)
    print(result,flush=True)


def save(a,net,opt,step,path):
    temp=path.with_suffix('.tmp')
    torch.save(dict(sensor=a.sensor,arch=a.arch,model=net.state_dict(),optimizer=opt.state_dict(),step=step),temp)
    temp.replace(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sensor',choices=WIDTHS,default='F1')
    p.add_argument('--arch',choices=('constant','instant','persistent','recursive','rotation6d'),default='persistent')
    p.add_argument('--steps',type=int,default=25000)
    p.add_argument('--tbptt',type=int,default=64)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--site-selection',type=Path)
    p.add_argument('--encoder',type=Path)
    main(p.parse_args())
