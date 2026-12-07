"""Held-out paired geometric diagnostics and autonomous continuous orientation replay."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from common_motion import angle, atomic, multiply, quat_conj
from geometric import contact_twist, exp, face_geometry, log, quat_rotate, refine
from motion_fit import OnlineMotion, split
from symmetry import IdentityTracker, cube_group, equivalents, observability


def samples(source, limit, rate, device, partition, match_physics=False):
    group=[]
    paths=sorted(source.glob('*/*/complete.json'),key=lambda p:(p.parent.name,p.parent.parent.name))
    sources=len({p.parent.parent.name for p in paths})
    per_shard=limit if match_physics or rate==120 else max(1,math.ceil(limit/(2*sources)))
    for path in paths:
        folder=path.parent
        meta=json.loads(path.read_text())
        if (rate==120 or match_physics) and not (folder/'physics.npz').exists():
            continue
        ids=[i for i,key in enumerate(meta['reset_ids']) if split(key)==partition][:min(per_shard,limit)]
        if not ids:
            continue
        with np.load(folder/'observations.npz') as obs, np.load(folder/'supervision.npz') as truth:
            tensors={k:torch.as_tensor(obs[k][:,ids],device=device).float()
                     for k in ('common','F1','F2','F6','links')}
            source_data=np.load(folder/'physics.npz') if rate==120 else truth
            with source_data if rate==120 else nullcontext(source_data):
                contacts=(source_data if rate==120 else obs)['exact'][:,ids]
                q,c,active=[source_data[k][:,ids] for k in ('q','position','active')]
            tensors.update(exact=torch.as_tensor(contacts,device=device).float(),
                           q=torch.as_tensor(q,device=device),c=torch.as_tensor(c,device=device),
                           active=torch.as_tensor(active,device=device).bool(),
                           half=torch.as_tensor(meta['dimensions_m'],device=device)/2.)
        group.append(tensors)
        limit-=len(ids)
        if limit==0:
            break
    if not group:
        raise ValueError(f'No {partition} trajectories at {rate} Hz in {source}')
    combined={k:torch.cat([d[k] for d in group],1) for k in group[0] if k!='half'}
    combined['half']=group[0]['half']
    return combined


def contacts(raw, links=None, variant='exact',sites=None):
    p,n,s=raw[...,:3],raw[...,3:6],(-raw[...,6]).clamp_min(0.)
    if variant=='no-palm':
        s=s.clone()
        s[...,16:,:]=0
    if variant=='centroid':
        divisor=s.sum(-1,keepdim=True).clamp_min(1e-6)
        p=(p*s[...,None]).sum(-2,keepdim=True)/divisor[...,None]
        n=F.normalize((n*s[...,None]).sum(-2,keepdim=True),dim=-1)
        s=s.sum(-1,keepdim=True)
    elif variant=='quantized':
        quat=links[...,:16,3:][:,:,None]
        origin=links[...,:16,:3][:,:,None]
        local=quat_rotate(quat,p[:,:16]-origin,inverse=True)
        ids=(local[:,:,:,None]-sites[None,:,None]).square().sum(-1).argmin(-1)
        placed=quat_rotate(quat,sites[torch.arange(16,device=p.device)[None,:,None],ids])+origin
        p=torch.cat((placed,p[:,16:]),dim=1)
    s=s.flatten(1)
    # Use fixed-width top weighted contacts so inactive solver slots do not inflate replay cost.
    width=min(24,s.shape[-1])
    weight,idx=s.topk(width,dim=-1)
    pick=idx[...,None].expand(-1,-1,3)
    return p.flatten(1,2).gather(1,pick),n.flatten(1,2).gather(1,pick),weight,weight>1e-6


def normal_sign(data):
    p,n,w,mask=contacts(data['exact'][20:150:6].flatten(0,1))
    q,c=[data[k][20:150:6].flatten(0,1) for k in ('q','c')]
    _,out,_,margin=face_geometry(p,q,c,data['half'])
    m=mask&(margin>.002)
    fraction=float((((n*out).sum(-1)>0)&m).sum()/m.sum().clamp_min(1))
    return (1 if fraction>=.8 else (-1 if fraction<=.2 else 0)), fraction


def statistics(value, mask):
    x=value[mask].detach().cpu().numpy()
    if not len(x):
        return dict(n=0)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)))


def link_twist(raw0,raw1,old,new,center):
    source=raw0[...,:3]
    stay=(raw0[...,6]<-1e-6)&(raw1[...,6]<-1e-6).any(-1,keepdim=True)
    local=quat_rotate(old[:,:,None,3:],source-old[:,:,None,:3],inverse=True)
    shifted=quat_rotate(new[:,:,None,3:],local)+new[:,:,None,:3]-source
    twist,rank,cond,fit=contact_twist(source.flatten(1,2),shifted.flatten(1,2),center,stay.flatten(1))
    reliable=(rank==6)&(cond<3000.)&(fit<.003)
    return torch.where(reliable[:,None],twist,0.),reliable


def paired(data, sign, sites):
    q,c,v=data['q'],data['c'],data['active']
    q1=q[1:-1].flatten(0,1)
    q2=q[2:].flatten(0,1)
    c1=c[1:-1].flatten(0,1)
    c2=c[2:].flatten(0,1)
    active=(v[2:]&v[1:-1]&v[:-2]).flatten()
    distance=angle(q1,q2).rad2deg()
    prev_m=multiply(q1,quat_conj(q[:-2].flatten(0,1)))
    pairs={'G0-previous':(q1,c1),'G1-velocity':(multiply(prev_m,q1),2*c1-c[:-2].flatten(0,1))}
    raw=data['exact'][2:].flatten(0,1)
    links=data['links'][2:].flatten(0,1)
    twist,valid_twist=link_twist(data['exact'][1:-1].flatten(0,1),raw,data['links'][1:-1].flatten(0,1),links,c1)
    pairs['G6-contact-twist']=(multiply(exp(twist[:,3:]),q1),c1+twist[:,:3])
    ranks={}
    for label,variant,degree,offset in [('G2-exact','exact',0,0),('G3-centroid','centroid',0,0),
            ('G4-no-palm','no-palm',0,0),('G5-quantized','quantized',0,0),
            *[(f'initial-{i}deg','exact',i,0) for i in (2,5,10,20,45,90)],
            *[(f'initial-{i}mm','exact',0,i) for i in (1,3,5,10)]]:
        if variant=='quantized' and sites is None:
            continue
        p,n,w,m=contacts(raw,links,variant,sites)
        source=F.normalize(q1.new_tensor([1.,2.,3.]),dim=-1).expand(len(q1),3)
        guess=multiply(exp(math.radians(degree)*source),q1)
        center=c1+offset*source/1000
        r,t,_=refine(guess,center,p,n,w,m,data['half'],normal_sign=sign,iterations=4)
        pairs[label]=(r,t)
        if label=='G2-exact':
            rank,cond,_=observability(p,r,t,data['half'],m)
            ranks={str(i):int(((rank==i)&active).sum()) for i in range(7)}
            ranks['condition_ratio']=statistics(cond,active)
    out={}
    for label,(estimate,position) in pairs.items():
        error=angle(estimate,q2).rad2deg()
        out[label]=dict(angular=statistics(error,active),active_rotation=statistics(error,active&(distance>=2.)),
              fast_rotation=statistics(error,active&(distance>=5.)),translation_mm=statistics((position-c2).norm(dim=-1)*1000,active),
              correction_gain=statistics(distance-error,active),improved_fraction=float(((error<distance)&active).sum()/active.sum()))
    return dict(paired=out,observability=ranks,kinematic_confident_fraction=float((valid_twist&active).sum()/active.sum()))


def replay(data, sign, rate, checkpoint, speed):
    q,c,v=[data[k] for k in ('q','c','active')]
    motions={}
    zero=torch.zeros((*q.shape[:2],6),device=q.device)
    axis=data['common'][...,65:68]
    if rate==120:
        axis=axis.repeat_interleave(4,dim=0)
    average=zero.clone()
    average[...,3:]=axis*speed*(30/rate)
    if checkpoint and rate==30:
        estimator=OnlineMotion(checkpoint,q.device)
        f={k:data[k] for k in ('F1','F2','F6')}
        motions['learned']=torch.stack([estimator.observe(data['common'][t],{k:x[t] for k,x in f.items()},~v[t])
                                   for t in range(len(q))])
        motions['learned'][0]=0
    methods=[('persistence','zero','none',1),('constant-speed','average','none',1)]
    for add in ('full','gated','weighted','restricted'):
        methods.append(('SC-'+add,'average',add,1))
    for branches in (2,4,8,24):
        methods.append((f'beam-{branches}','average','weighted',branches))
    if rate==30:
        methods.extend((('contact','kinematic','none',1),('contact-geometry','kinematic','weighted',1)))
    if 'learned' in motions:
        methods.extend((('learned','learned','none',1),('learned-geometry','learned','weighted',1),
                        ('hybrid','hybrid','weighted',1)))
    _,group=cube_group(q.device)
    trajectories={}
    prepared=[contacts(x) for x in data['exact']]
    true_angle=(log(multiply(q[1:],quat_conj(q[:-1])))*axis[1:]).sum(-1).mul(v[1:]).cumsum(0)
    for label,motion,style,branches in methods:
        tracker=IdentityTracker(q[0],c[0],data['half'],branches=branches,correction=style,normal_sign=sign)
        all_q=[]
        all_c=[]
        all_confidence=[]
        started=time.monotonic()
        for t,(p,n,w,valid) in enumerate(prepared):
            delta=motions[motion][t] if motion in motions else (average[t] if motion=='average' else zero[t])
            if motion in ('kinematic','hybrid') and t:
                twist,reliable=link_twist(data['exact'][t-1],data['exact'][t],data['links'][t-1],data['links'][t],tracker.c)
                if motion=='hybrid':
                    delta=torch.where(reliable[:,None],.7*motions['learned'][t]+.3*twist,motions['learned'][t])
                else:
                    delta=torch.where(reliable[:,None],twist,zero[t])
            if not t:
                delta=zero[t]
            r,z,confidence,_=tracker.step(p,n,w,valid&v[t,:,None],delta)
            all_q.append(r.clone())
            all_c.append(z.clone())
            all_confidence.append(confidence.clone())
        r=torch.stack(all_q)
        z=torch.stack(all_c)
        error=angle(r,q).rad2deg()
        equivalent=angle(equivalents(r,group),q[:,:,None]).amin(-1).rad2deg()
        wrong=(error-equivalent>45)&v
        confidence=torch.stack(all_confidence)
        reliability=[]
        for lower,upper in zip((0.,.2,.4,.6,.8),(.2,.4,.6,.8,1.01),strict=True):
            mask=(confidence>=lower)&(confidence<upper)&v
            n=int(mask.sum())
            if n:
                reliability.append(dict(bin=[lower,min(1.,upper)],n=n,mean_confidence=float(confidence[mask].mean()),
                     within_10_deg=float((error[mask]<=10).float().mean()),correct_identity=float((~wrong[mask]).float().mean())))
        elapsed=torch.arange(len(q),device=q.device)[:,None].expand_as(v)/rate
        first=torch.where(wrong,elapsed,elapsed[-1]+1/rate).amin(0)
        revolutions=(true_angle/(2*math.pi)).floor().long().clamp_min(0)
        estimates=log(multiply(r[1:],quat_conj(r[:-1])))
        drift=(estimates*axis[1:]).sum(-1).mul(v[1:]).cumsum(0)-true_angle
        trajectories[label]=dict(full=statistics(error,v),cube_equivalent=statistics(equivalent,v),
              xyz_mm=statistics((z-c).norm(dim=-1)*1000,v),wrong_identity_fraction=float(wrong.sum()/v.sum()),
              never_wrong=int((~wrong.any(0)).sum()),first_wrong_seconds=first.cpu().tolist(),
              confidence_reliability=reliability,
              error_after_revolutions={str(i):statistics(error[1:],v[1:]&(revolutions==i)) for i in range(8)},
              progress_drift=statistics(drift.abs().rad2deg(),v[1:]),
              milliseconds_per_batch_tick=(time.monotonic()-started)*1000/len(q))
    return trajectories


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--limit',type=int,default=12)
    p.add_argument('--rate',type=int,choices=(30,120),default=30)
    p.add_argument('--device',default='cpu')
    p.add_argument('--paired-only',action='store_true')
    p.add_argument('--match-physics',action='store_true')
    p.add_argument('--with-dev',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(774)
    with torch.inference_mode():
        dev=samples(a.data,8,30,a.device,'train')
        sign,frac=normal_sign(dev)
        command=dev['common'][1:,:,65:68]
        movement=log(multiply(dev['q'][1:],quat_conj(dev['q'][:-1])))
        speed=float(((movement*command).sum(-1)*dev['active'][1:]).sum()/dev['active'][1:].sum())
        test=samples(a.data,a.limit,a.rate,a.device,'test',a.match_physics)
        sites=next(a.data.glob('*/*/contact-sites.npy'),None)
        sites=torch.as_tensor(np.load(sites),device=a.device) if sites else None
        report=dict(rate=a.rate,lane_count=test['q'].shape[1],normal_sign=sign,normal_outward_fraction=frac,
                    train_mean_step_rad=speed)
        if a.rate==30:
            report.update(paired(test,sign,sites))
        if not a.paired_only:
            report['tracking']=replay(test,sign,a.rate,a.checkpoint,speed)
            if a.with_dev:
                development=samples(a.data,a.limit,a.rate,a.device,'dev',a.match_physics)
                report['development_tracking']=replay(development,sign,a.rate,a.checkpoint,speed)
        atomic(a.out,report)
        print(a.out,flush=True)
