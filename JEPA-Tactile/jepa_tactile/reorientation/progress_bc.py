"""Small identical BC core after the same 64D input projection."""
import torch
from torch import nn
class BCPolicy(nn.Module):
 def __init__(self,dim,seed=1):
  super().__init__();torch.manual_seed(seed);self.core=nn.Sequential(nn.Linear(67,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,4),nn.Tanh());self.projection=nn.Linear(dim,64)
 def forward(self,z,goal):return self.core(torch.cat((self.projection(z),goal),-1))
