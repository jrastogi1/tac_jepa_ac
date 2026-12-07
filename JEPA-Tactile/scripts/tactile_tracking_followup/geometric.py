"""Robust cuboid pose refinement and temporal hypothesis tracking on SE(3)."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from shared import angle,atomic,multiply,quat_conj
from estimate import cube_group


def quat_rotate(q,p,inverse=False):
    """Broadcast quaternion rotation over any leading contact axes."""
    xyz=q[...,1:]
    if inverse:
        xyz=-xyz
    vector=p.to(q.dtype)
    v=2*torch.linalg.cross(xyz,vector)
    return vector+q[...,:1]*v+torch.linalg.cross(xyz,v)


def exp(v):
    n=v.norm(dim=-1,keepdim=True)
    return torch.cat(((n*.5).cos(),.5*torch.sinc(n/(2*math.pi))*v),dim=-1)


def log(q):
    sign=torch.where(q[...,:1]<0,-1.,1.)
    w=q[...,:1]*sign
    xyz=q[...,1:]*sign
    size=xyz.norm(dim=-1,keepdim=True)
    return 2*torch.atan2(size,w)*xyz/size.clamp_min(1e-9)


def sdf(point,half):
    margin=point.abs()-half
    return margin.clamp_min(0.).norm(dim=-1)+margin.amax(dim=-1).clamp_max(0.)


def face_geometry(p,q,c,b):
    offset=p-c[...,None,:]
    local=quat_rotate(q[...,None,:],offset,inverse=True)
    margin=local.abs()-b
    order=margin.topk(2,dim=-1)
    face=order.indices[...,0]
    box_n=F.one_hot(face,3).to(p.dtype)*torch.where(local>=0,1.,-1.)
    outward=quat_rotate(q[...,None,:],box_n)
    gap=order.values[...,0]-order.values[...,1]
    return local,outward,offset,gap


def contact_twist(points,delta,reference,mask):
    """Estimate local rigid motion from hand-link displacements under a sticking assumption."""
    offset=points-reference[:,None]
    basis=torch.eye(3,device=points.device,dtype=points.dtype).expand(*offset.shape[:-1],3,3)
    jac=torch.cat((basis,torch.linalg.cross(basis,offset[...,None,:].expand_as(basis)).transpose(-1,-2)),dim=-1)
    valid=mask.to(points.dtype)
    scale=points.new_tensor([.01]*3+[.2]*3)
    jac=jac*scale
    A=torch.einsum('nkdi,nkdj,nk->nij',jac,jac,valid)
    g=torch.einsum('nkdi,nkd,nk->ni',jac,delta,valid)
    eig=torch.linalg.eigvalsh(A)
    rank=(eig>1e-6*eig[:,-1:].clamp_min(1e-7)).sum(-1)
    condition=eig[:,-1]/eig[:,0].clamp_min(1e-9)
    estimate=torch.linalg.solve(A+.000008*torch.eye(6,device=points.device),g.unsqueeze(-1)).squeeze(-1)*scale
    residual=(torch.einsum('nkdi,ni->nkd',jac,estimate/scale)-delta).norm(dim=-1)
    return estimate,rank,condition,(residual*valid).sum(-1)/valid.sum(-1).clamp_min(1)


def normal_seed(normals,mask,previous):
    from estimate import rotation_quaternion
    best=mask.int().argmax(-1)
    lanes=torch.arange(len(previous),device=previous.device)
    a=normals[lanes,best]
    similarity=(normals*a[:,None]).sum(-1).abs().masked_fill(~mask,2.)
    ortho,second=similarity.min(-1)
    b=normals[lanes,second]
    b=F.normalize(b-(a*b).sum(-1,keepdim=True)*a,dim=-1)
    c=torch.linalg.cross(a,b)
    proposed=rotation_quaternion(torch.stack((a,b,c),dim=-1))
    options=cube_group(previous.device)
    candidates=multiply(proposed[:,None],options[None])
    near=angle(candidates,previous[:,None]).argmin(-1)
    return torch.where((ortho<.4)[:,None],candidates[lanes,near],previous)


def residual(points,normals,q,c,b,normal_sign,objective):
    local,outward,offset,gap=face_geometry(points,q,c,b)
    dist=sdf(local,b)
    nonzero=normals.norm(dim=-1)>.5
    if normal_sign and objective=='normal-guided':
        measured=quat_rotate(q[...,None,:],normal_sign*normals,inverse=True)
        strongest,face=measured.abs().max(dim=-1)
        face_normal=F.one_hot(face,3).to(points.dtype)*torch.sign(measured)
        guided=(strongest>.85)&nonzero
        plane=(local*face_normal).sum(-1)-b[face]
        dist=torch.where(guided,plane,dist)
        outward=torch.where(guided[...,None],quat_rotate(q[...,None,:],face_normal),outward)
        gap=torch.where(guided,.01,gap)
    n_err=(outward-normal_sign*normals)
    normal_mask=(gap>.002)&nonzero
    if not normal_sign or objective=='position':
        normal_mask &= False
    return dist,n_err,normal_mask,outward,offset


def refine(q,c,points,normals,weights,mask,b,normal_sign=-1,objective='combined',iterations=5,prior='constant',weighted='uniform'):
    """IRLS Gauss–Newton updates in world rotation-vector and translation coordinates."""
    q0,c0=q,c
    eye=torch.eye(3,device=q.device,dtype=q.dtype)
    confidence=mask.to(q.dtype)
    if weighted!='uniform':
        confidence=confidence*weights.clamp(.1,5.)
    sigma_pos=.0015
    sigma_n=.23
    prior_sigma=q.new_tensor([.23]*3+[.012]*3)
    scale=q.new_tensor([1.,1.,1.,.03,.03,.03])
    prior_diag=(scale/prior_sigma).square()
    if prior=='weak':
        prior_diag=prior_diag*.05
    for _ in range(iterations):
        dist,n_error,normal_mask,outward,offset=residual(points,normals,q,c,b,normal_sign,objective)
        # The closest face plane is the local linearization of the box surface.
        jp=torch.cat((torch.linalg.cross(outward,offset),-outward),dim=-1)*scale/sigma_pos
        rp=dist/sigma_pos
        weight=confidence*torch.minimum(torch.ones_like(rp),2/rp.abs().clamp_min(1e-6))
        if objective=='normal':
            weight=weight*0.
        A=torch.einsum('...ki,...kj,...k->...ij',jp,jp,weight)
        g=torch.einsum('...ki,...k,...k->...i',jp,rp,weight)
        if normal_sign and objective!='position':
            shape=(*outward.shape[:-1],3,3)
            e=eye.expand(shape)
            dn=torch.linalg.cross(e,outward[...,None,:].expand_as(e),dim=-1).transpose(-1,-2)
            jn=torch.cat((dn,torch.zeros_like(dn)),-1)/sigma_n
            nr=n_error/sigma_n
            nw=confidence*normal_mask*.65*torch.minimum(torch.ones_like(rp),2/nr.norm(dim=-1).clamp_min(1e-6))
            A+=torch.einsum('...kdi,...kdj,...k->...ij',jn,jn,nw)
            g+=torch.einsum('...kdi,...kd,...k->...i',jn,nr,nw)
        distance=torch.cat((log(multiply(q,quat_conj(q0))),c-c0),-1)/scale
        A+=torch.diag(prior_diag+.015)
        g+=distance*prior_diag
        step=torch.linalg.solve(A,-g.unsqueeze(-1)).squeeze(-1)*scale
        dr=step[...,:3].clamp(-.20,.20)
        dt=step[...,3:].clamp(-.008,.008)
        q=F.normalize(multiply(exp(dr),q),dim=-1)
        c=c+dt
    dist,ne,nm,_,_=residual(points,normals,q,c,b,normal_sign,objective)
    surface=F.huber_loss(dist/sigma_pos,torch.zeros_like(dist),delta=2.,reduction='none')
    cost=surface if objective!='normal' else surface*0
    if normal_sign and objective!='position':
        normal=ne.norm(dim=-1)/sigma_n
        cost=cost+.65*nm*F.huber_loss(normal,torch.zeros_like(normal),delta=2.,reduction='none')
    geometric=(cost*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    fit=geometric + .15*(angle(q,q0)/.23).square()+.1*((c-c0).norm(dim=-1)/.012).square()
    return q,c,fit


class Hypotheses:
    def __init__(self,q,c,b,k=1,*,motion='pose',normal_sign=-1,objective='combined',steps=4,seed=6195,
                 refine_all=True,symmetry_continuity=False):
        self.b,self.k,self.motion=b,k,motion
        self.normal_sign,self.objective,self.steps=normal_sign,objective,steps
        self.refine_all=refine_all
        self.symmetry=symmetries(b*2,q.device) if symmetry_continuity else None
        self.rng=torch.Generator(device=q.device).manual_seed(seed)
        self.q=q[:,None].expand(-1,k,-1).clone()
        self.c=c[:,None].expand(-1,k,-1).clone()
        self.rv=torch.zeros_like(self.c)
        self.tv=self.rv.clone()
        self.logw=q.new_full((len(q),k),-math.log(k))

    def reset(self,ids,q,c):
        self.q[ids]=q[ids,None]
        self.c[ids]=c[ids,None]
        self.rv[ids]=0
        self.tv[ids]=0
        self.logw[ids]=-math.log(self.k)

    def step(self,p,n,w,m,prior_delta=None):
        def repeat(value):
            return value[:,None].expand(-1,self.k,*value.shape[1:])
        q,c=self.q,self.c
        if self.motion=='velocity':
            q=multiply(exp(self.rv*.8),q)
            c=c+self.tv*.8
        if self.motion=='normal-seeded':
            q=normal_seed(n,m,q[:,0])[:,None].expand_as(q)
        if prior_delta is not None:
            estimate,usable=prior_delta
            v=torch.where(usable[:,None],estimate,0.)
            q=multiply(exp(v[:,None,3:].clamp(-.16,.16)),q)
            c=c+v[:,None,:3].clamp(-.008,.008)
        if self.k>1:
            s=torch.randn((*q.shape[:-1],6),device=q.device,generator=self.rng)
            s[:,0].zero_()
            q=multiply(exp(.06*s[...,:3]),q)
            c=c+.0015*s[...,3:]
        measurement=repeat(p),repeat(n),repeat(w),repeat(m)
        count=self.steps if self.refine_all else 0
        new_q,new_c,error=refine(q,c,*measurement,self.b,self.normal_sign,self.objective,count)
        if self.symmetry is not None:
            choices=multiply(new_q[...,None,:],self.symmetry[None,None])
            distance=angle(choices,q[...,None,:])
            closest=distance.argmin(-1)
            aligned=choices.gather(-2,closest[...,None,None].expand(*closest.shape,1,4)).squeeze(-2)
            change=angle(aligned,q).square()-angle(new_q,q).square()
            error+=.15*change/.23**2
            new_q=aligned
        self.logw=(self.logw-.8*error).log_softmax(-1)
        alive=m.any(-1)
        if self.k>1:
            self.logw=torch.where(alive[:,None],self.logw,.97*self.logw+.03*(-math.log(self.k)))
        prob=self.logw.softmax(-1)
        best=prob.argmax(-1)
        lanes=torch.arange(len(q),device=q.device)
        pose,pos=new_q[lanes,best],new_c[lanes,best]
        cloud=angle(new_q,pose[:,None])
        spread=(prob*cloud.square()).sum(-1).sqrt()
        ess=1/prob.square().sum(-1)
        rv=log(multiply(new_q,quat_conj(self.q))).clamp(-.18,.18)
        tv=(new_c-self.c).clamp(-.005,.005)
        if self.k>1:
            sampled=torch.multinomial(prob,self.k,replacement=True,generator=self.rng)
            sampled[:,0]=best
            refresh=(ess<self.k*.58)&alive
            ix=torch.where(refresh[:,None],sampled,torch.arange(self.k,device=q.device).expand_as(sampled))
            for value in (new_q,new_c,rv,tv):
                value.copy_(value[lanes[:,None],ix])
            self.logw=torch.where(refresh[:,None],-math.log(self.k),self.logw)
        self.q,self.c,self.rv,self.tv=new_q,new_c,rv,tv
        return pose,pos,spread,ess,error[lanes,best]


def symmetries(dims,device):
    all_rotations=cube_group(device)
    axes=torch.eye(3,device=device)
    allowed=[]
    for q in all_rotations:
        rot=quat_rotate(q.expand(3,-1),axes).abs()
        if torch.allclose(rot@dims,dims,atol=2e-5,rtol=0):
            allowed.append(q)
    return torch.stack(allowed)


def statistics(error,modulo,position,grouped,elapsed):
    mask=grouped['active']
    e=error[mask]
    m=modulo[mask]
    width=elapsed[:,None].expand_as(error)
    return dict(active_frames=int(mask.sum()),mean_deg=float(e.mean()),median_deg=float(e.median()),
                p95_deg=float(torch.quantile(e,.95)),symmetry_mean_deg=float(m.mean()),
                mean_mm=float(position[mask].mean()*1000),
                within={str(d):float((e<=d).float().mean()) for d in (2,5,10,20,30)},
                by_time={f'{lo}-{hi}':float(error[take].mean()) for lo,hi in ((0,.5),(.5,1),(1,2),(2,5),(5,10),(10,20.001))
                         if (take:=mask&(width>=lo)&(width<hi)).any()},
                by_contact_count={key:float(error[take].mean()) for key,sub in grouped.items() if key!='active'
                                  if (take:=mask&sub).any()})


def analyze(a):
    torch.set_num_threads(2)
    start=time.monotonic()
    info=json.loads((a.input/'complete.json').read_text())
    dims=torch.tensor(info['dimensions_m'],device=a.device)
    def ten(f,k):
        return torch.as_tensor(f[k],device=a.device)
    with np.load(a.input/'contacts.npz') as f:
        idx=slice(None,a.limit)
        def load(k):
            return ten(f,k)[:,idx]
        truth,xyz,valid=load('q'),load('position'),load('active')
        exact=load('snapped' if a.quantized else 'point').float()
        normals=load('normal').float()
        weights=load('weights').float()
        mask=load('mask')
        center=ten(f,'nominal')[idx]
        if a.motion=='contact':
            linked=load('link')
            link_q=load('link_q')
            point_local=load('local').float()
        if a.motion_checkpoint:
            from motion import Motion
            saved=torch.load(a.motion_checkpoint,map_location=a.device,weights_only=True)
            if saved['config']['sensor']!='F1' or saved['config']['horizon']!=1:
                raise ValueError('Geometric motion prior needs F1 and one-step prediction')
            learned=Motion(**saved['config']).to(a.device)
            learned.load_state_dict(saved['model'])
            learned.eval()
            signed=load('signed_weight').float()
            points_force=(normals[:,:,:16]*signed[:,:,:16,...,None]*mask[:,:,:16,...,None]).sum(3).flatten(2)/20.
            prior_features=torch.cat((load('common'),load('previous_action'),load('targets'),
                            truth[0:1].expand_as(truth),points_force),dim=-1)
    if a.exclude_palm:
        mask[:,:,16:]=False
    # Compress inactive slots without discarding any valid contact at the current tick.
    n,t=truth.shape[1],truth.shape[0]
    sign=-1 if (info['fraction_negative_face_normals'] or 0)>.8 else 1 if (
        info['fraction_negative_face_normals'] is not None and info['fraction_negative_face_normals']<.2) else 0
    estimator=Hypotheses(truth[0],xyz[0] if a.init_translation_oracle else center,dims/2,a.particles,
                        motion=a.motion,normal_sign=sign,objective=a.objective,steps=a.steps,
                        refine_all=not a.unrefined,symmetry_continuity=a.symmetry_continuity)
    predicted=[]
    centers=[]
    confidence=[]
    motion_evidence=[]
    prior_motion=None
    hidden=None
    for i in range(t):
        active=mask[i].flatten(1)&valid[i,:,None]
        k=max(1,int(active.sum(-1).max()))
        ids=active.to(torch.int8).topk(k,dim=-1).indices
        idx=ids[...,None].expand(n,k,3)
        p=exact[i].flatten(1,2).gather(1,idx)
        nn_=normals[i].flatten(1,2).gather(1,idx)
        w=weights[i].flatten(1).gather(1,ids)
        m=active.gather(1,ids)
        if a.previous_oracle and i:
            estimator.reset(torch.ones(n,device=truth.device,dtype=torch.bool),truth[i-1],xyz[i-1])
        if a.single_frame:
            estimator.q=F.normalize(torch.randn((n,a.particles,4),device=truth.device,
                                   generator=estimator.rng),dim=-1)
            estimator.c=center[:,None].expand(-1,a.particles,-1).clone()
            estimator.logw.fill_(-math.log(a.particles))
            estimator.rv.zero_()
            estimator.tv.zero_()
        prior_delta=None
        if i and a.motion=='contact':
            previous=quat_rotate(link_q[i-1,:,:,None],point_local[i])+linked[i-1,:,:,None]
            delta=(exact[i]-previous).flatten(1,2).gather(1,idx)
            link_persistent=mask[i-1].any(-1)[...,None].expand_as(mask[i])
            possible=m&link_persistent.flatten(1).gather(1,ids)&(delta.norm(dim=-1)<.008)
            twist,rank,condition,residual_value=contact_twist(p,delta,estimator.c[:,0],possible)
            useful=(rank==6)&(condition<2000)&(residual_value<.003)
            prior_delta=twist,useful
            motion_evidence.append(torch.stack((rank.float(),condition,residual_value,useful.float()),dim=-1))
        if a.motion_checkpoint:
            prior_delta=None if prior_motion is None else (prior_motion,valid[i])
            with torch.no_grad():
                action,hidden=learned(prior_features[i:i+1],hidden)
                prior_motion=action[0]
        q,c,u,ess,fit=estimator.step(p,nn_,w,m,prior_delta)
        predicted.append(q)
        centers.append(c)
        confidence.append(torch.stack((u,ess,fit),dim=-1))
    q=torch.stack(predicted)
    c=torch.stack(centers)
    err=torch.rad2deg(angle(q,truth))
    sym=symmetries(dims,truth.device)
    qx=truth[:,:,None].expand(-1,-1,len(sym),-1)
    ref=multiply(qx,sym[None,None].expand_as(qx))
    mod=torch.rad2deg(angle(q[:,:,None].expand_as(qx),ref).amin(-1))
    dist=(c-xyz).norm(dim=-1)
    counts=mask.sum((-1,-2))
    result=statistics(err,mod,dist,dict(grouped(valid,counts)),torch.arange(t,device=truth.device)/30)
    result['local_error']={}
    for k in (1,5,10,30):
        keep=valid[k:]&valid[:-k]
        if keep.any():
            delta=multiply(q[k:],quat_conj(q[:-k]))
            reference=multiply(truth[k:],quat_conj(truth[:-k]))
            result['local_error'][k]=float(torch.rad2deg(angle(delta[keep],reference[keep])).mean())
    result.update(source=str(a.input),particles=a.particles,motion=a.motion,objective=a.objective,
                  quantized=a.quantized,exclude_palm=a.exclude_palm,previous_oracle=a.previous_oracle,
                  initial_translation_oracle=a.init_translation_oracle,normal_sign=sign,symmetry_order=len(sym),
                  learned_motion=str(a.motion_checkpoint) if a.motion_checkpoint else None,
                  symmetry_continuity=a.symmetry_continuity,
                  single_frame=a.single_frame,
                  elapsed_seconds=time.monotonic()-start)
    result['constant_reset_deg']=float(torch.rad2deg(angle(truth[0][None].expand_as(truth),truth))[valid].mean())
    if motion_evidence:
        samples=torch.stack(motion_evidence)[valid[1:]]
        result['contact_motion']=dict(rank_mean=float(samples[:,0].mean()),usable_fraction=float(samples[:,3].mean()),
                                     residual_mm_mean=float(samples[:,2].mean()*1000))
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'predictions.npz',q=q.cpu().numpy(),position=c.cpu().numpy(),
                        full_deg=err.cpu().numpy(),symmetry_deg=mod.cpu().numpy(),
                        uncertainty=torch.stack(confidence).cpu().numpy(),active=valid.cpu().numpy())
    atomic(a.output/'complete.json',result)
    print(result,flush=True)


def grouped(valid,counts):
    yield 'active',valid
    yield 'zero',counts==0
    yield 'one',counts==1
    yield 'two-three',(counts>=2)&(counts<=3)
    yield 'four-plus',counts>=4


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--particles',type=int,default=1)
    p.add_argument('--motion',choices=('pose','velocity','contact','normal-seeded'),default='pose')
    p.add_argument('--objective',choices=('position','normal','combined','normal-guided'),default='combined')
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--device',default='cpu')
    p.add_argument('--limit',type=int)
    p.add_argument('--quantized',action='store_true')
    p.add_argument('--exclude-palm',action='store_true')
    p.add_argument('--previous-oracle',action='store_true')
    p.add_argument('--init-translation-oracle',action='store_true')
    p.add_argument('--unrefined',action='store_true')
    p.add_argument('--symmetry-continuity',action='store_true')
    p.add_argument('--single-frame',action='store_true')
    p.add_argument('--matrix',type=Path)
    p.add_argument('--motion-checkpoint',type=Path)
    args=p.parse_args()
    if args.matrix:
        row=json.loads(args.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
        for key,value in row.items():
            setattr(args,key,Path(value) if key in ('input','output','motion_checkpoint') else value)
    analyze(args)
