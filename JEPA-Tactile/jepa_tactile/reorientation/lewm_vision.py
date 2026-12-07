"""Multiview LeWM and goal-image actor with optional tactile fusion."""
import torch
from torch import nn

from .lewm_jai import ActionBlock, sigreg


class VisualLeWM(nn.Module):
    context = 3
    latent = 64

    def __init__(self, actions, tactile):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(6,32,5,stride=2,padding=2), nn.GroupNorm(4,32), nn.SiLU(),
            nn.Conv2d(32,48,3,stride=2,padding=1), nn.GroupNorm(4,48), nn.SiLU(),
            nn.Conv2d(48,64,3,stride=2,padding=1), nn.GroupNorm(4,64), nn.SiLU(),
            nn.Flatten(), nn.Linear(64*4*4,self.latent))
        self.touch = nn.Sequential(nn.Linear(48,128),nn.LayerNorm(128),nn.SiLU(),
                                   nn.Linear(128,64)) if tactile else None
        self.embed = nn.Sequential(nn.LayerNorm(128 if tactile else 64), nn.SiLU(),
                                   nn.Linear(128 if tactile else 64,self.latent))
        self.action = nn.Sequential(nn.Linear(actions,128),nn.SiLU(),nn.Linear(128,128))
        self.input = nn.Linear(self.latent,128)
        self.position = nn.Parameter(torch.randn(self.context,128)*.02)
        self.blocks = nn.ModuleList([ActionBlock(128) for _ in range(3)])
        self.output = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,self.latent))
        self.register_buffer('causal',torch.ones(self.context,self.context,dtype=torch.bool).triu(1))

    def sight(self, frames):
        x = frames.reshape(-1,*frames.shape[-3:]).float()/255. - .5
        return self.visual(x).reshape(*frames.shape[:-3],self.latent)

    def encode(self, frames, forces):
        z = self.sight(frames)
        if self.touch is not None:
            x = forces.flatten(-2)
            z = torch.cat([z,self.touch(x.sign()*x.abs().log1p())],-1)
        return self.embed(z)

    def predict(self, z, actions):
        n = z.shape[-2]
        tokens = self.input(z) + self.position[:n]
        acts = self.action(actions)
        for block in self.blocks:
            tokens = block(tokens,acts,self.causal[:n,:n])
        return self.output(tokens)

    def losses(self, z, actions):
        pred = self.predict(z[:,:-1],actions)
        mse = (pred-z[:,1:]).square().mean()
        reg = sigreg(z,256)
        return mse+.09*reg, mse, reg


class GoalImageActor(nn.Module):
    def __init__(self, world, action_count):
        super().__init__()
        self.world = world
        self.policy = nn.Sequential(nn.Linear(3*world.latent+action_count+1,192),nn.LayerNorm(192),nn.SiLU(),
                                    nn.Linear(192,192),nn.SiLU(),nn.Linear(192,action_count))
        self.log_std = nn.Parameter(torch.full((action_count,),-1.4))
        nn.init.orthogonal_(self.policy[-1].weight,gain=.01)
        nn.init.zeros_(self.policy[-1].bias)

    def distribution(self, z, past, goal, time):
        predicted = self.world.predict(z[:,:-1],past)[:,-1]
        mean = self.policy(torch.cat([z[:,-1],predicted,goal,past[:,-1],time],-1))
        return torch.distributions.Normal(mean,self.log_std.clamp(-3.5,-.1).exp())
