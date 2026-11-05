"""Frozen-feature, explicit-goal physical-progress MLP with optional causal GRU."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class ProgressPredictor(nn.Module):
 def __init__(self,dim,form='current',seed=1):
  super().__init__();self.form=form;self.dim=dim
  # Identical downstream core initialization/capacity after input projection.
  torch.manual_seed(seed);self.core=nn.Sequential(nn.Linear(90,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,1))
  self.projection=nn.Linear(64 if form.startswith('memory')else dim+32 if form=='proprio'else dim,64)
  if form.startswith('memory'):self.memory=nn.GRU(dim+4,64,batch_first=True)
  self.register_buffer('proprio_mean',torch.zeros(32));self.register_buffer('proprio_std',torch.ones(32))
 def belief(self,features,lengths,previous_actions,proprio):
  last=features[torch.arange(len(features),device=features.device),lengths-1]
  if self.form.startswith('memory'):
   forces=features;commands=previous_actions
   if self.form=='memory-force':commands=torch.zeros_like(commands)
   if self.form=='memory-command':
    forces=torch.zeros_like(features);forces[torch.arange(len(features),device=features.device),lengths-1]=last
   seq=pack_padded_sequence(torch.cat((forces,commands),-1),lengths.cpu(),batch_first=True,enforce_sorted=False);_,state=self.memory(seq);state=state[0]
  elif self.form=='proprio':state=torch.cat((last,(proprio[torch.arange(len(features),device=features.device),lengths-1]-self.proprio_mean)/self.proprio_std),-1)
  else:state=last
  return self.projection(state)
 def from_belief(self,belief,actions,goal,horizon):
  k=torch.tensor([1,3,5],device=belief.device)[horizon]
  mask=torch.arange(5,device=belief.device)[None,None,:,None]<k[:,None,None,None]
  prefix=(actions*mask).flatten(-2);g=goal[:,None].expand(-1,actions.shape[1],-1);time=torch.nn.functional.one_hot(horizon,3).float()[:,None].expand(-1,actions.shape[1],-1)
  return self.core(torch.cat((belief[:,None].expand(-1,actions.shape[1],-1),prefix,g,time),-1)).squeeze(-1)
 def forward(self,features,lengths,previous_actions,proprio,actions,goal,horizon):
  return self.from_belief(self.belief(features,lengths,previous_actions,proprio),actions,goal,horizon)
