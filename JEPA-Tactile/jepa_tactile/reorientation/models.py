"""Matched 32D tactile encoders and action-conditioned outcome models."""
import torch
from torch import nn
KINDS=('raw','random','ae','mae','jepa','jepa_shuffled')
class Encoder(nn.Module):
 def __init__(self,input_dim=480):
  super().__init__();self.net=nn.Sequential(nn.Linear(input_dim,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,32))
 def forward(self,x):return self.net(x.flatten(-3))
class Dynamics(nn.Module):
 def __init__(self,dim):
  super().__init__();self.net=nn.Sequential(nn.Linear(dim+4,256),nn.GELU(),nn.Linear(256,256),nn.GELU());self.delta=nn.Linear(256,dim);self.contact=nn.Linear(256,1)
 def forward(self,z,action):
  h=self.net(torch.cat((z,action),-1));return z+self.delta(h),self.contact(h).squeeze(-1)
class OutcomeModel(nn.Module):
 def __init__(self,kind,input_dim=480):
  super().__init__();self.kind=kind;self.encoder=Encoder(input_dim) if kind!='raw' else nn.Identity();self.dim=32 if kind!='raw' else input_dim
  self.register_buffer('input_mean',torch.zeros(16,3));self.register_buffer('input_std',torch.ones(16,3))
  self.register_buffer('latent_mean',torch.zeros(self.dim));self.register_buffer('latent_std',torch.ones(self.dim));self.dynamics=Dynamics(self.dim)
 def preprocess(self,x):return ((torch.sign(x)*torch.log1p(x.abs())-self.input_mean)/self.input_std).clamp(-10,10)
 def encode(self,x):
  x=self.preprocess(x);z=self.encoder(x) if self.kind!='raw' else x.flatten(-3)
  return (z-self.latent_mean)/self.latent_std
 def predict(self,x,action):return self.dynamics(self.encode(x),action)
 def energy(self,z,goal,contact_logit):
  if hasattr(self,'goal_head'):return self.goal_head(z,goal)+2*torch.sigmoid(-contact_logit)
  return ((z-goal).square().mean(-1)/getattr(self,'energy_scale',1.)+2*torch.sigmoid(-contact_logit))
class GoalHead(nn.Module):
 def __init__(self,dim):
  super().__init__();self.net=nn.Sequential(nn.Linear(2*dim,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,1))
 def forward(self,z,goal):return torch.nn.functional.softplus(self.net(torch.cat((z,goal.expand_as(z)),-1)).squeeze(-1))

def load(path,device='cpu'):
 ckpt=torch.load(path,map_location=device,weights_only=False);m=OutcomeModel(ckpt['kind']).to(device);m.load_state_dict(ckpt['model']);m.eval();return m,ckpt
