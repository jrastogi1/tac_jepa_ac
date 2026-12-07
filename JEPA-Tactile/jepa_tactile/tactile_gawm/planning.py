"""Closed-loop candidate search using predicted reset-relative physical states."""
from dataclasses import dataclass
import math

import torch

from .model import distance,matrix


@dataclass(frozen=True)
class Search:
    horizon: int = 10
    candidates: int = 128
    iterations: int = 4
    bound: float = .20
    kind: str = "P2"


def expand_rows(x, candidates):
    return x[:,None].expand(-1,candidates,*x.shape[1:]).flatten(0,1)


def costs(world,z,old,commands,proposal,goal,ensemble=None):
    k=commands.shape[1]
    error=[]
    drop=[]
    position=[]
    velocity=[]
    prior_action=old[:,-1,:]
    smooth=commands.new_zeros(len(commands))
    for t in range(k):
        u=commands[:,t]
        step=torch.cat((old[:,-2:],u[:,None]),1)
        future=world.transition(z,step)
        dec=world.physical(z[:,-1],future)
        angle=distance(matrix(dec[:,:6]),goal)
        state=dec[:,6:47]*world.state_std+world.state_mean
        error.append((angle/math.pi).square())
        position.append(((state[:,:3].norm(dim=-1)-.04)/.06).clamp_min(0).square())
        drop.append(dec[:,-1].sigmoid())
        velocity.append(torch.exp(-(angle/math.radians(15)).square())*(state[:,3:6]/4).square().sum(-1))
        smooth+=(u-prior_action).square().mean(-1)
        prior_action=u
        z=torch.cat((z[:,1:],future[:,None]),1)
        old=step
    c=dict(rotation=10*error[-1]+2*torch.stack(error).mean(0),
           position=5*torch.stack(position).amax(0),
           drop=20*torch.stack(drop).amax(0),
           smooth=.05*smooth/k,
           residual=.1*(commands-proposal).square().mean((1,2)),
           velocity=.5*torch.stack(velocity).mean(0))
    if ensemble is not None:
        c["uncertainty"]=torch.stack([c["rotation"],*ensemble]).std(0,unbiased=False)
    return sum(c.values()),c


def proposal_roll(world,motor,z,old,goal,elapsed,horizon):
    actions=[]
    for t in range(horizon):
        state=world.physical(z[:,-2],z[:,-1])
        a=motor(z[:,-1],state,goal,old[:,-1],(elapsed+t/600).clamp_max(1))
        actions.append(a)
        old=torch.cat((old[:,-2:],a[:,None]),1)
        future=world.transition(z,old)
        z=torch.cat((z[:,1:],future[:,None]),1)
    return torch.stack(actions,1)


@torch.no_grad()
def optimize(world,motor,z,old,goal,elapsed,generator,setting,warm=None,ensemble=()):
    proposal=proposal_roll(world,motor,z,old,goal,elapsed,setting.horizon)
    n,len_plan,_=proposal.shape
    raw=setting.kind=="P1"
    reduced=setting.kind=="P3"
    if setting.kind not in ("P1","P2","P3"):
        raise ValueError(setting.kind)
    dimension=4 if reduced else 16
    center=proposal.new_zeros((n,len_plan,dimension))
    if warm is not None:
        center.copy_(warm)
    spread=torch.full_like(center,.6 if raw else .1)
    best_score=proposal.new_full((n,),float("inf"))
    best=proposal.clone()
    best_code=center.clone()
    lanes=torch.arange(n,device=proposal.device)
    z_ctx,old_ctx,g_ctx=(expand_rows(x,setting.candidates) for x in (z,old,goal))
    baseline=expand_rows(proposal,setting.candidates)
    for _ in range(setting.iterations):
        sample=center[:,None]+spread[:,None]*torch.randn(
            n,setting.candidates,len_plan,dimension,device=center.device,generator=generator)
        if raw:
            sample=sample.clamp(-1.,1.)
            sample[:,0]=proposal
            command=sample
        else:
            sample=sample.clamp(-setting.bound,setting.bound)
            sample[:,0]=0
            residual=sample.repeat_interleave(4,dim=-1) if reduced else sample
            command=(proposal[:,None]+residual).clamp(-1,1)
        flat=command.flatten(0,1)
        alternative=[costs(member,z_ctx,old_ctx,flat,baseline,g_ctx)[1]["rotation"] for member in ensemble]
        score,_=costs(world,z_ctx,old_ctx,flat,baseline,g_ctx,ensemble=alternative or None)
        score=score.reshape(n,-1)
        elite=score.topk(max(2,int(setting.candidates*.10)),largest=False).indices
        low=score[lanes,elite[:,0]]
        improve=low<best_score
        best_score=torch.minimum(best_score,low)
        best=torch.where(improve[:,None,None],command[lanes,elite[:,0]],best)
        best_code=torch.where(improve[:,None,None],sample[lanes,elite[:,0]],best_code)
        values=sample[lanes[:,None],elite]
        center=center.lerp(values.mean(1),.8)
        spread=spread.lerp(values.std(1,unbiased=False).clamp_min(.02),.8)
    warm=torch.cat((best_code[:,1:],torch.zeros_like(best_code[:,:1])),1)
    return best[:,0],warm,best_score
