"""Temporal association of cube orientation identities and confidence-gated correction."""
from itertools import permutations,product
import math

import torch
from torch.nn import functional as F
from common_motion import angle,multiply,quat_conj
from estimate import rotation_quaternion
from geometric import exp,log,refine,face_geometry


def cube_group(device='cpu'):
    eye=torch.eye(3)
    orthogonal=[]
    for choice in permutations(range(3)):
        for sign in product((-1.,1.),repeat=3):
            matrix=eye[list(choice)]*torch.tensor(sign)[:,None]
            if torch.linalg.det(matrix)>0:
                orthogonal.append(matrix)
    matrix=torch.stack(orthogonal).to(device)
    return matrix,rotation_quaternion(matrix)


def equivalents(q,group):
    return multiply(q[...,None,:],group.reshape((1,)*(q.ndim-1)+(len(group),4)))


def associate(representative,prior,group):
    candidates=equivalents(representative,group)
    distances=angle(candidates,prior[...,None,:])
    order=distances.argsort(dim=-1)
    best=order[...,0]
    index=best[...,None,None].expand(*best.shape,1,4)
    return candidates.gather(-2,index).squeeze(-2),distances.gather(-1,order)[...,:2]


def observability(p,q,c,b,mask):
    local,outward,offset,gap=face_geometry(p,q,c,b)
    scaled=torch.cat((torch.linalg.cross(outward,offset)/.036,-outward),-1)
    scaled*=mask[...,None]
    gram=scaled.transpose(-1,-2)@scaled
    eig=torch.linalg.eigvalsh(gram).clamp_min(0.)
    rank=(eig>1e-4*eig.max(-1,keepdim=True).values.clamp_min(1.e-6)).sum(-1)
    ratio=(eig[...,0]/eig[...,-1].clamp_min(1e-6)).sqrt()
    return rank,ratio,eig


class IdentityTracker:
    """A shared measurement class with temporal parent scores for distinct identities."""
    def __init__(self,q,c,b,*,branches=1,correction='weighted',normal_sign=1):
        self.q=q[:,None].clone()
        self.c=c.clone()
        _,self.group=cube_group(q.device)
        self.branches=branches
        self.correction=correction
        self.b=b
        self.normal_sign=normal_sign
        self.weight=torch.zeros(len(q),1,device=q.device)
        self.last_delta=torch.zeros(len(q),6,device=q.device)
        self.parent=torch.zeros(len(q),1,device=q.device,dtype=torch.long)
        self.spread=torch.zeros(len(q),device=q.device)

    def reset(self,mask,q,c):
        self.q[mask]=q[mask,None]
        self.c[mask]=c[mask]
        self.last_delta[mask]=0
        self.weight[mask]=0
        self.parent[mask]=0
        self.spread[mask]=0

    def step(self,p,n,w,valid,delta=None):
        k=self.branches
        style=self.correction
        if delta is None:
            delta=.8*self.last_delta
        q_prior=multiply(exp(delta[:,None,3:]),self.q)
        center_guess=self.c+delta[:,:3]
        m=self.weight.argmax(-1)
        ids=torch.arange(len(m),device=m.device)
        best=q_prior[ids,m]
        if style=='none':
            corrected,center=best,center_guess
            self.q=corrected[:,None]
            self.c=center
            self.spread.zero_()
            self.last_delta=delta
            return self.q[:,0],self.c,torch.zeros_like(self.spread),torch.zeros_like(self.spread)
        candidate,center,fit=refine(best,center_guess,p,n,w,valid,self.b,normal_sign=self.normal_sign,
             objective='combined',iterations=3)
        rank,ratio,_=observability(p,candidate,center,self.b,valid)
        selected,gap=associate(candidate,best,self.group)
        count=valid.sum(-1).to(p.dtype)
        confidence=(count/6).clamp(0,1)*(rank/6).clamp(0,1)*torch.exp(-.2*fit)
        confidence*=((gap[:,1]-gap[:,0])/.65).clamp(0,1)
        confidence*=torch.exp(-((center-center_guess).norm(dim=-1)/.012).square())
        if style=='full':
            alpha=(count>0).float()
        elif style=='gated':
            alpha=(confidence>.28).float()
        elif style=='restricted':
            alpha=(confidence>.2).float()
        else:
            alpha=(confidence*.9).clamp(0,.75)
        knew=1 if k==1 else min(k,24)
        if knew==1:
            innovation=log(multiply(selected,quat_conj(best)))
            if style=='restricted':
                scale=(.23/innovation.norm(dim=-1).clamp_min(.23))[:,None]
                innovation=innovation*scale
            mixed=multiply(exp(alpha[:,None]*innovation),best)
            weights=torch.zeros_like(self.weight[:,0:1])
            self.q=mixed[:,None]
            self.parent=m[:,None]
        else:
            candidates=equivalents(candidate,self.group)
            dist=angle(candidates[:,None],q_prior[:,:,None])
            # Static geometry contributes equally to every symmetry partner.
            # The differing scores come from propagated parent histories.
            sigma=.28+(.32*(1-confidence[:,None,None]))
            transitions=self.weight[:,:,None]-.5*(dist/sigma).square()
            probability,parent=transitions.max(dim=1)
            scores,order=probability.topk(knew,dim=-1)
            ancestor=parent.gather(1,order)
            align=candidates.gather(1,order[...,None].expand(-1,-1,4))
            associated=q_prior.gather(1,ancestor[...,None].expand(-1,-1,4))
            innovation=log(multiply(align,quat_conj(associated)))
            selection_weight=alpha[:,None,None].expand_as(innovation)
            # Interpolate a within-branch correction, never between distant symmetry branches.
            blend=torch.where(innovation.norm(dim=-1,keepdim=True)>.75,
                              torch.ones_like(selection_weight),selection_weight)
            new=multiply(exp(blend*innovation),associated)
            was=q_prior.shape[1]
            fallback=q_prior if was==knew else q_prior.expand(-1,knew,-1)
            base_weight=self.weight if was==knew else self.weight.expand(-1,knew).clone()
            if was<knew:
                base_weight[:,1:]=-60.
            usable=(count>0)&(confidence>.08)
            self.q=torch.where(usable[:,None,None],new,fallback)
            weights=torch.where(usable[:,None],scores,base_weight).log_softmax(-1)
            self.parent=ancestor
        self.weight=weights
        self.c=center_guess+alpha[:,None]*(center-center_guess)
        q=self.q[:,0]
        self.spread=(self.weight.softmax(-1)*angle(self.q,q[:,None]).square()).sum(-1).sqrt()
        innovation=log(multiply(q,quat_conj(best)))
        self.last_delta=torch.cat((delta[:,:3]+.2*(self.c-center_guess),delta[:,3:]+.2*innovation),dim=-1)
        return q,self.c,confidence,fit


class OnlinePose:
    """Deploy the replay's learned propagation and optional contact correction."""
    def __init__(self,env,variant,normal_sign):
        from contacts import ExactContacts,dimensions
        self.variant=variant
        self.sensor=ExactContacts(env,palm=True)
        self.q0=env.calibrated
        self.c0=env.in_hand_pos
        dims,_=dimensions(env)
        style='weighted' if variant in ('learned-geometry','hybrid') else 'none'
        self.tracker=IdentityTracker(self.q0,self.c0,self.q0.new_tensor(dims)/2.,correction=style,normal_sign=normal_sign)
        self.last_points=None
        self.last_mask=None
        self.last_links=None
        self.last_quats=None

    def step(self,delta,reset):
        from geometric import contact_twist,quat_rotate
        p,n,w,valid,meta=self.sensor.read(6)
        valid&=meta['signed_weight'] < -1e-6
        valid&=~reset[:,None,None]
        self.tracker.reset(reset,self.q0,self.c0)
        if self.variant in ('hybrid','contact') and self.last_points is not None:
            old=self.last_points
            local=quat_rotate(self.last_quats[:,:,None],old-self.last_links[:,:,None],inverse=True)
            moved=quat_rotate(meta['link_q'][:,:,None],local)+meta['link'][:,:,None]-old
            stay=self.last_mask&valid.any(-1,keepdim=True)
            twist,rank,cond,fit=contact_twist(old.flatten(1,2),moved.flatten(1,2),self.tracker.c,stay.flatten(1))
            reliable=(rank==6)&(cond<3000.)&(fit<.003)
            updated=twist if self.variant=='contact' else .7*delta+.3*twist
            delta=torch.where(reliable[:,None],updated,delta)
        self.last_points=p.clone()
        self.last_mask=valid.clone()
        self.last_links=meta['link'].clone()
        self.last_quats=meta['link_q'].clone()
        w=w.flatten(1).masked_fill(~valid.flatten(1),0.)
        magnitude,i=w.topk(24,dim=-1)
        indices=i[...,None].expand(-1,-1,3)
        q,_,confidence,_=self.tracker.step(p.flatten(1,2).gather(1,indices),n.flatten(1,2).gather(1,indices),
                                          magnitude,magnitude>1e-6,delta)
        return q,confidence
