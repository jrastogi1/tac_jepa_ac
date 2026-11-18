"""Goal-conditioned GRU BC with explicit per-episode hidden state."""
import numpy as np
import torch
from torch import nn
from .ppo import actor_observation, ACTOR_DIM


def observation(obs, goal):
    return np.r_[actor_observation(obs),np.asarray(goal,dtype=np.float32)].astype(np.float32)


class RecurrentPolicy(nn.Module):
    def __init__(self,bounds,hidden=128):
        super().__init__();self.hidden=hidden
        self.register_buffer('bounds',torch.as_tensor(bounds,dtype=torch.float32))
        scale=torch.ones(ACTOR_DIM+3);scale[1104:1126]=torch.pi;scale[1126:1148]=2
        self.register_buffer('scale',scale)
        self.encoder=nn.Sequential(nn.Linear(ACTOR_DIM+3,128),nn.LayerNorm(128),nn.Tanh())
        self.memory=nn.GRU(128,hidden,batch_first=True)
        # Half the units start with a long retention time so localization
        # evidence can survive the several-hundred-step probing sequence.
        # The remaining units respond quickly to current contact and motion.
        with torch.no_grad():
            self.memory.bias_ih_l0[hidden:hidden+hidden//2].fill_(5.)
        self.head=nn.Linear(hidden,22)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,x,state=None):
        encoded=self.encoder(x/self.scale)
        z,state=self.memory(encoded,state)
        q=x[...,1104:1126]
        baseline=torch.atanh((2*(q-self.bounds[:,0])/(self.bounds[:,1]-self.bounds[:,0])-1).clamp(-.999,.999))
        return torch.tanh(baseline+self.head(z)),state

    @torch.no_grad()
    def act(self,obs,goal,state=None):
        device=self.bounds.device
        x=torch.as_tensor(observation(obs,goal),device=device)[None,None]
        action,state=self(x,state)
        return action[0,0].cpu().numpy(),state


def load(path,device='cpu'):
    ckpt=torch.load(path,map_location=device,weights_only=False)
    model=RecurrentPolicy(ckpt['policy']['bounds'],ckpt['hidden']).to(device)
    model.load_state_dict(ckpt['policy']);model.eval()
    return model
