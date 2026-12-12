"""Shared qualified R87 inference, physical commands and SO(3) corruption."""
from pathlib import Path
import sys

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts/tactile_motion_tracking"))
from common_motion import R87, atomic, launch, sim, multiply, quat_conj
from dagger import actor_input
from models import load_student
from sensor import Contact
from scripts.tactile_literature_followup.noise import OrientationNoise


def residual_network():
    return nn.Sequential(nn.Linear(128,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,16))


def physical(base,raw,bound):
    return (base+bound*raw.tanh()).clamp(-1,1)


class NoiseMix:
    def __init__(self, calibration, seed, kind, level=0.):
        device=calibration.device
        self.kind,self.level=kind,level
        self.rng=torch.Generator(device=device).manual_seed(seed)
        self.assignment=torch.zeros(len(calibration),device=device,dtype=torch.long)
        self.amplitude=torch.zeros(len(calibration),device=device,dtype=torch.long)
        self.sources=[OrientationNoise(calibration,torch.Generator(device=device).manual_seed(seed+i+1)) for i in range(5)]

    def __call__(self, q, initial, reset):
        if self.kind=="clean":
            return q
        if self.kind!="mixture":
            args={"bias":{"bias_deg":self.level},"delay":{"delay":int(self.level)},
                  "correlated":{"ou_deg":self.level},"independent":{"iid_deg":self.level}}[self.kind]
            return self.sources[0].step(q,initial,reset,**args)
        count=int(reset.sum())
        if count:
            p=q.new_tensor([.25,.25,.25,.15,.10])
            self.assignment[reset]=torch.multinomial(p,count,replacement=True,generator=self.rng)
            self.amplitude[reset]=torch.randint(1,4,(count,),device=q.device,generator=self.rng)
        # Evaluate each dynamics noise process once per physical tick. The
        # mixture index stays fixed within a physical episode.
        draw=[q,self.sources[0].step(q,initial,reset,iid_deg=5.),
              self.sources[1].step(q,initial,reset,ou_deg=5.),
              self.sources[2].step(q,initial,reset,bias_deg=5.),
              self.sources[3].step(q,initial,reset,delay=2)]
        delay_one=self.sources[4].step(q,initial,reset,delay=1)
        v=torch.stack(draw)[self.assignment,torch.arange(len(q),device=q.device)]
        weight=q.new_tensor([0.,.2,.6,1.])[self.amplitude,None]
        # Power along the shortest geodesic scales each bias angle exactly.
        delta=multiply(v,quat_conj(q))
        delta=torch.where(delta[:,:1]<0,-delta,delta)
        angle=torch.atan2(delta[:,1:].norm(dim=-1,keepdim=True),delta[:,:1])
        axis=torch.nn.functional.normalize(delta[:,1:],dim=-1)
        scaled=torch.cat(((angle*weight).cos(),axis*(angle*weight).sin()),-1)
        return torch.where((self.assignment==4)[:,None],
                           torch.where((self.amplitude==1)[:,None],delay_one,v),multiply(scaled,q))


def observed(env,obs,contacts,reset,noise=None):
    contacts["F1"][reset]=0
    x=actor_input(obs,env.calibrated,contacts,"F1","O2")
    if noise is not None:
        q=noise(obs[:,35:39],env.calibrated,reset)
        x[:,-4:]=multiply(q,quat_conj(obs[:,48:52]))
    return x
