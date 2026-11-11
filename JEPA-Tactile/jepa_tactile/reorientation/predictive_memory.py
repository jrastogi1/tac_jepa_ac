"""Goal-independent tactile memory and causal multi-horizon latent prediction."""
import torch
from torch import nn
from .tactile_ppo import TactileActor


class PredictiveMemoryActor(TactileActor):
    def __init__(self,source):
        super().__init__(source)
        self.memory=nn.GRU(36,128,batch_first=True)
        self.mean=nn.Sequential(nn.Linear(131,128),nn.Tanh(),nn.Linear(128,4))
        nn.init.orthogonal_(self.mean[-1].weight,gain=.01)
        nn.init.zeros_(self.mean[-1].bias)

    def infer(self,raw,previous,hidden=None):
        return self.memory(torch.cat((self.encode(raw),previous),-1),hidden)

    def with_belief(self,raw,previous,goal,hidden=None):
        belief,hidden=self.infer(raw,previous,hidden)
        mean=torch.tanh(self.mean(torch.cat((belief,goal),-1)))
        return mean,hidden,belief

    def forward(self,raw,previous,goal,hidden=None):
        mean,hidden,_=self.with_belief(raw,previous,goal,hidden)
        return mean,hidden


class MemoryPredictor(nn.Module):
    """Predict a latent residual from memory and planned executed commands.

    Actions are padded to five physical steps. A horizon code distinguishes
    padding from an actual zero command. No future observation enters this net.
    """
    horizons=(1,3,5)

    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(128+20+3,128),nn.GELU(),nn.Linear(128,32))

    def forward(self,belief,actions,horizon_index):
        horizon=torch.as_tensor(self.horizons,device=actions.device)[horizon_index]
        valid=torch.arange(5,device=actions.device)[None]<horizon[:,None]
        commands=(actions*valid[:,:,None]).flatten(1)
        code=torch.nn.functional.one_hot(horizon_index,3).to(actions.dtype)
        return self.net(torch.cat((belief,commands,code),-1))


def sample_predictions(belief,observations,next_observations,actions,count=256):
    """Gather causal prefixes and targets without crossing episode boundaries."""
    batch,steps=actions.shape[:2]
    if steps<5:
        raise ValueError('Multi-horizon training requires at least five physical steps')
    device=actions.device
    episode=torch.randint(batch,(count,),device=device)
    horizon_index=torch.randint(3,(count,),device=device)
    horizon=torch.as_tensor(MemoryPredictor.horizons,device=device)[horizon_index]
    time=(torch.rand(count,device=device)*(steps-horizon+1)).long()
    action_time=(time[:,None]+torch.arange(5,device=device)[None]).clamp_max(steps-1)
    return dict(belief=belief[episode,time],present=observations[episode,time],
        future=next_observations[episode,time+horizon-1],
        actions=actions[episode[:,None],action_time].clamp(-1,1),
        horizon_index=horizon_index,episode=episode,time=time,horizon=horizon)
