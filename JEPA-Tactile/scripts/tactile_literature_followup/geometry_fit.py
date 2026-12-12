"""Offline cuboid conditioning with reset-persistent, world-frame state prediction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ecrl'))
from core import Belief,angular,components,initialize
from anchors import unroll


def shape_vector(dims, form):
    if form=='none':
        return np.zeros(0,np.float32)
    if form=='axes':
        return dims/.072
    axis=np.linspace(-.06,.06,5,dtype=np.float32)
    points=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    margin=np.abs(points)-dims/2
    distance=np.linalg.norm(np.maximum(margin,0),axis=-1)+np.maximum.reduce(margin,axis=-1).clip(max=0)
    return distance/.072


def corpus(form,device):
    data={}
    root=Path('runs/tactile-tracking-followup/contact-corpus')
    for geo in ('stock','aspect-mild','target'):
        parts=[]
        for meta in sorted((root/geo/'teacher').glob('*/complete.json')):
            m=json.loads(meta.read_text())
            with np.load(meta.with_name('contacts.npz')) as f:
                normal=f['normal'][:,:,:16].astype(np.float32)
                weight=f['signed_weight'][:,:,:16].astype(np.float32)
                force=(normal*weight[...,None]*f['mask'][:,:,:16,...,None]).sum(3).reshape(m['ticks'],m['n'],48)/20
                x=np.concatenate((f['common'],f['previous_action'],f['targets'],force),-1)
                shape=shape_vector(np.asarray(m['dimensions_m'],np.float32),form)
                y=np.concatenate((f['position'],f['q'],np.zeros_like(f['position']),f['angular_velocity']),-1)
                v=f['active']
                y[1:,:,7:10]=(y[1:,:,:3]-y[:-1,:,:3])*30
                y[...,7:10]=y[...,7:10].clip(-2,2)
                x=np.concatenate((x,np.broadcast_to(shape,x.shape[:2]+shape.shape)),-1)
                ids=np.array([int(hashlib.sha256(f"{m['seed']}-{i}".encode()).hexdigest()[:8],16)%5 for i in range(m['n'])])
                parts.append((x,y,v,ids,f['nominal']))
        if not parts:
            raise RuntimeError(f'Missing {geo} contact corpus')
        data[geo]=tuple(torch.as_tensor(np.concatenate([p[i] for p in parts],axis=1 if i<3 else 0),device=device)
                        for i in range(5))
    return data


def train(spec):
    torch.set_num_threads(2)
    torch.manual_seed(spec['seed'])
    device='cuda'
    data=corpus(spec['shape'],device)
    fields=[]
    for k in ('stock','aspect-mild'):
        x,y,v,ids,p=data[k]
        fields.append((x[:,ids!=0],y[:,ids!=0],v[:,ids!=0],p[ids!=0]))
    x,y,v=(torch.cat([a[i] for a in fields],dim=1) for i in range(3))
    nominal=torch.cat([a[3] for a in fields])
    model=Belief(x.shape[-1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    out=Path(spec['out'])
    out.mkdir(parents=True,exist_ok=True)
    out_count=0
    for i in range(1,spec['updates']+1):
        idx=torch.randint(x.shape[1],(16,),device=device)
        start=int(torch.randint(0,len(x)-31,()).item())
        pose=initialize(nominal[idx],y[0,idx,3:7])
        tt=x[start:start+32,idx]
        target=y[start:start+32,idx]
        valid=v[start:start+32,idx]
        with torch.no_grad():
            for frame in x[:start,idx]:
                pose=model(frame,pose)
        labels=y[max(0,start-1):start+31,idx]
        if start==0:
            labels=y[:32,idx]
            labels=torch.cat((labels[:1],labels[:-1]))
        anchor=torch.cat((labels,torch.zeros_like(labels[...,:1]).expand(-1,-1,32)),-1)
        chosen=torch.rand(valid.shape,device=device)<spec['anchor']
        if start==0:
            chosen[0]=False
        seed=pose[None].expand(len(tt),-1,-1)
        pred=unroll(model,tt,pose,torch.zeros_like(valid),seed,chosen,anchor)
        cost=(components(pred,target)*tt.new_tensor([.25,1.,.1,.25])).sum(-1)
        loss=(cost*valid).sum()/valid.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        out_count+=int(valid.sum())
    results={}
    with torch.inference_mode():
        for key,(xx,yy,vv,ids,pp) in data.items():
            choose=torch.ones_like(ids,dtype=torch.bool) if key=='target' else ids==0
            q=initialize(pp[choose],yy[0,choose,3:7])
            errors=[]
            for frame,target,alive in zip(xx[:,choose],yy[:,choose],vv[:,choose],strict=True):
                q=model(frame,q)
                errors.append(angular(q[:,3:7],target[:,3:7])[alive].rad2deg())
            errors=torch.cat(errors)
            results[key]=dict(episodes=int(choose.sum()),frames=len(errors),mean_deg=float(errors.mean()),
                              p95_deg=float(torch.quantile(errors,.95)))
    path=out/'latest.pt'
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),spec=spec),path)
    tmp=out/'complete.tmp'
    tmp.write_text(json.dumps(dict(spec=spec,supervised_predictions=out_count,test=results),allow_nan=False)+'\n')
    tmp.replace(out/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    a=p.parse_args()
    train(json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))])
