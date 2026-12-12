"""Physically anchored teacher embeddings and isolated causal student histories."""
import torch
from torch import nn

from scripts.active_tactile_stage1.model import mlp
from scripts.progressive_masking_lewm.model import Encoder


class TeacherEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Sequential(nn.Linear(18,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32))
        self.current = nn.Sequential(nn.Linear(30,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
        self.initial_readout = mlp(32,64,18)
        self.current_readout = mlp(64,128,30)

    def forward(self, initial, current):
        return self.initial(initial),self.current(current)


class Student(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.encoder=Encoder(stats)
        self.initial=mlp(128,256,128,32)
        self.current=mlp(128,256,128,64)

    def step(self, sensors, reset, acting, shadow, rgb=None, visible=None, boxes=None):
        # Separate state tuples retain distinct references and memories even
        # when an originally sighted lane temporarily loses every view.
        f=self.encoder.features(*sensors,rgb,visible,boxes)
        blind=self.encoder.features(*sensors)
        z,ar,ah=self.encoder.step(f,reset,*acting)
        zz,br,bh=self.encoder.step(blind,reset,*shadow)
        return (self.initial(z),self.current(z)),(self.initial(zz),self.current(zz)),(ar,ah),(br,bh)


def student_loss(acting,blind,teacher,available):
    def branch(predicted):
        error=[(a-b.detach()).square().mean(-1) for a,b in zip(predicted,teacher)]
        losses=[torch.where(k,x,0).sum()/k.sum().clamp_min(1) for x,k in zip(error,available)]
        return .6*losses[0]+.4*losses[1]
    return .75*branch(acting)+.25*branch(blind)


def exploration_reward(arm,failed,command,previous,initial_before,initial_after,current_after,
                       initial_valid,current_valid,scales,beta=1.):
    base=-2*failed.float()-.001*(command-previous).square().mean(-1)
    if arm=="A":
        return base
    if arm not in ("B","C"):
        raise ValueError(arm)
    s0,s1=scales
    first=((initial_before/s0).clamp(0,1)-(initial_after/s0).clamp(0,1))
    first=torch.where(initial_valid & ~failed,first,0)
    last=torch.where(current_valid & ~failed,(current_after/s1).clamp(0,1),1.)
    return base+beta*(.75*first-.25*last/128)
