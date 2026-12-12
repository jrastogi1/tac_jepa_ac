"""Sensor-only recurrent inference and bounded CEM over imagined latents."""
import torch

from scripts.active_tactile_stage1.model import degrees
from .model import CONTEXT, WIDTH, SENSORS


def cost(rotation, excursion, failure, sequence, previous, goal):
    error=degrees(rotation,goal[...,None,:,:])/180
    risk=1-(1-failure).prod(-1)
    boundary=((excursion-.7)/.3).clamp_min(0).square().amax(-1)
    smooth=torch.diff(torch.cat((previous[...,None,:],sequence),-2),dim=-2).square().mean((-1,-2))
    return error[...,-1]+.25*error.mean(-1)+4*risk+2*boundary+.02*smooth,risk


class Planner:
    def __init__(self,model,count,seed=2110,population=256,elites=32,iterations=4):
        self.model=model.eval()
        x=next(model.encoder.parameters())
        self.hidden=model.encoder.initial(count)
        self.z=x.new_zeros(count,CONTEXT,WIDTH)
        self.prior=x.new_zeros(count,CONTEXT-1,16)
        self.valid=torch.zeros(count,CONTEXT,dtype=torch.bool,device=x.device)
        self.generator=torch.Generator(device=x.device).manual_seed(seed)
        self.population,self.elites,self.iterations=population,elites,iterations
        self.warm=None

    def observe(self, frame, last_action):
        z,self.hidden=self.model.encoder(*(frame[k][:,None] for k in SENSORS),self.hidden)
        self.z=torch.cat((self.z[:,1:],z),1)
        self.prior=torch.cat((self.prior[:,1:],last_action[:,None]),1)
        self.valid=torch.cat((self.valid[:,1:],torch.ones_like(self.valid[:,:1])),1)
        return z[:,0]

    def score(self, sequence, previous, goal):
        n,k=sequence.shape[:2]
        def expand(x):
            return x[:,None].expand(n,k,*x.shape[1:])
        z=self.model.imagine(expand(self.z),expand(self.prior),expand(self.valid),sequence)
        p=self.model.decode(z)
        return cost(p["accum"],p["excursion"],p["fail"].sigmoid(),sequence,expand(previous),expand(goal))

    @torch.no_grad()
    def plan(self, previous, goal):
        n=len(previous)
        hold=previous[:,None,:].expand(n,4,16)
        center=self.warm if self.warm is not None else hold
        std=torch.full_like(center,.2)
        lane=torch.arange(n,device=center.device)
        risky=torch.zeros(n,dtype=torch.bool,device=center.device)
        for _ in range(self.iterations):
            noise=torch.randn((n,self.population,4,16),device=center.device,generator=self.generator)
            knots=(center[:,None]+std[:,None]*noise).clamp(-1,1)
            knots[:,0]=hold
            knots[:,1]=center
            scores,risks=self.score(knots.repeat_interleave(2,dim=-2),previous,goal)
            risky=(risks>.5).all(1)
            ranks=torch.where(risky[:,None],risks,scores)
            elite=knots[lane[:,None],ranks.topk(self.elites,largest=False).indices]
            center=elite.mean(1)
            std=elite.std(1,unbiased=False).clamp_min(.05)
        chosen=elite[:,0]
        # Shift one decision, then take representative knots in decision order.
        actions=chosen.repeat_interleave(2,dim=1)
        self.warm=torch.cat((actions[:,1:],actions[:,-1:]),1)[:,::2]
        self.best_sequence=actions
        return chosen[:,0],risky
