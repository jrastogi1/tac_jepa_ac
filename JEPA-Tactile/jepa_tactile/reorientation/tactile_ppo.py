"""Recurrent tactile actor; privileged features are restricted to a separate critic."""
import copy
import torch
from torch import nn
from .models import Encoder


class TactileActor(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.encoder=copy.deepcopy(source.encoder)
        for key in ('input_mean','input_std','latent_mean','latent_std'):
            self.register_buffer(key,getattr(source,key).detach().clone())
        self.memory=nn.GRU(39,128,batch_first=True)
        self.mean=nn.Linear(128,4)
        nn.init.orthogonal_(self.mean.weight,gain=.01)
        nn.init.zeros_(self.mean.bias)
        self.log_std=nn.Parameter(torch.full((4,),-.6))

    def preprocess(self, raw):
        return ((torch.sign(raw)*torch.log1p(raw.abs())-self.input_mean)/self.input_std).clamp(-10,10)

    def encode(self,raw):
        return (self.encoder(self.preprocess(raw))-self.latent_mean)/self.latent_std

    def forward(self, raw, previous, goal, hidden=None):
        z=self.encode(raw)
        belief,hidden=self.memory(torch.cat((z,previous,goal),-1),hidden)
        return torch.tanh(self.mean(belief)),hidden

    def distribution(self,mean):
        return torch.distributions.Normal(mean,self.log_std.clamp(-2.5,.5).exp())


class PrivilegedCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(51,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1))

    def forward(self,features):
        return self.net(features).squeeze(-1)


def quaternion_multiply(a,b):
    aw,av=a[...,:1],a[...,1:]
    bw,bv=b[...,:1],b[...,1:]
    return torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.linalg.cross(av,bv)),-1)


def relative_rotvec(initial,current):
    conjugate=torch.cat((initial[...,:1],-initial[...,1:]),-1)
    q=quaternion_multiply(current,conjugate)
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    q=torch.where(q[...,:1]<0,-q,q)
    sine=q[...,1:].norm(dim=-1,keepdim=True)
    angle=2*torch.atan2(sine,q[...,:1])
    return q[...,1:]*(angle/sine.clamp_min(1e-8))


def goal_quaternion(initial,goal):
    rotvec=goal*(torch.pi/6.)
    angle=rotvec.norm(dim=-1,keepdim=True)
    delta=torch.cat((torch.cos(angle/2),.5*torch.sinc(angle/(2*torch.pi))*rotvec),-1)
    return quaternion_multiply(delta,initial)


def quaternion_error(current,target):
    current=current/current.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    target=target/target.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    return 2*torch.acos((current*target).sum(-1).abs().clamp(0,1))*(180/torch.pi)


def load_actor(path,device='cpu'):
    """Load deployment weights without constructing a privileged critic.

    All encoder and normalization state is embedded in the actor checkpoint;
    the original encoder/pretraining path is not an inference dependency.
    """
    from types import SimpleNamespace
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    state=checkpoint['actor']
    shape=state['input_mean'].shape
    input_dim=state['encoder.net.0.weight'].shape[1]
    if tuple(shape)!=(16,3) or input_dim!=480:
        raise ValueError('This deployment actor expects ten frames of 16 three-axis normal forces')
    with torch.random.fork_rng(devices=[]):
        source=SimpleNamespace(encoder=Encoder(input_dim),**{key:state[key] for key in
            ('input_mean','input_std','latent_mean','latent_std')})
        if checkpoint['settings'].get('actor_type','goal-conditioned')=='goal-free-memory':
            from .predictive_memory import PredictiveMemoryActor
            actor=PredictiveMemoryActor(source)
        else:
            actor=TactileActor(source)
    actor.load_state_dict(state)
    return actor.to(device).eval().requires_grad_(False),checkpoint['settings']
