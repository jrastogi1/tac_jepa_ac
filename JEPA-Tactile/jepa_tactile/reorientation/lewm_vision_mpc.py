"""Autoregressive LeWM and cross-entropy planning for camera-based reorientation."""
import torch
from torch import nn
from torch.nn import functional as F

from .lewm_vision import VisualLeWM
from .tactile_ppo import quaternion_multiply


def rotation_error(prediction, target):
    """Square chord loss on the unit-quaternion double cover."""
    return torch.minimum((prediction-target).square().sum(-1),
                         (prediction+target).square().sum(-1))


def conjugate(q):
    return torch.cat([q[...,:1],-q[...,1:]],-1)


class PlanningLeWM(VisualLeWM):
    def __init__(self, actions, tactile):
        super().__init__(actions,tactile)
        self.orientation = nn.Sequential(nn.Linear(self.latent,128),nn.SiLU(),nn.Linear(128,4))
        self.retention = nn.Sequential(nn.Linear(self.latent,64),nn.SiLU(),nn.Linear(64,1))
        self.goal_orientation = nn.Sequential(nn.Linear(self.latent,128),nn.SiLU(),nn.Linear(128,4))

    def target(self, image):
        return F.normalize(self.goal_orientation(self.sight(image)),dim=-1,eps=1e-6)

    def read(self, z):
        return F.normalize(self.orientation(z),dim=-1,eps=1e-6),self.retention(z).squeeze(-1)

    def simulate(self, context, commands, previous):
        predicted = []
        for command in commands.unbind(1):
            history = torch.cat([previous,command[:,None]],1)
            future = self.predict(context,history)[:,-1:]
            predicted.append(future)
            context = torch.cat([context[:,1:],future],1)
            previous = history[:,1:]
        return torch.cat(predicted,1)


class CEM:
    def __init__(self, world, library, candidates, rounds, horizon, generator):
        self.world = world
        self.library = library
        self.candidates = candidates
        self.rounds = rounds
        self.horizon = horizon
        self.generator = generator

    @torch.no_grad()
    def plan(self, context, past, target, last, horizon, exploration):
        count, n, h = len(context), self.candidates, horizon
        width = past.shape[-1]
        previous = past[:,-1]
        if last is None:
            mean = previous[:,None].expand(-1,h,-1).clone()
        else:
            mean = torch.cat([last[:,1:],last[:,-1:]],1)[:,:h].clone()
        proposal = mean.clone()
        std = torch.full_like(mean,.40)
        std[...,4:] = .28
        # Templates come from realized, retained training trajectories. They
        # seed the search and are scored by the same learned model as noise.
        current = self.world.read(context[:,-1])[0]
        remaining = quaternion_multiply(target,conjugate(current))
        templates, deltas = self.library[h]
        score = (remaining@deltas.T).abs()
        template = templates[score.topk(min(8,len(deltas))).indices]
        ctx = context.repeat_interleave(n,0)
        past = past.repeat_interleave(n,0)
        row = torch.arange(count,device=context.device)
        incumbent, incumbent_cost = mean, torch.full((count,),torch.inf,device=context.device)
        for turn in range(self.rounds):
            noise = torch.randn(count,n,h,width,device=context.device,generator=self.generator)
            # Temporally correlated perturbations sample coherent maneuvers.
            noise = .72*noise+.55*noise[:,:,:1]
            candidate = (mean[:,None]+std[:,None]*noise).clamp(-1,1)
            candidate[:,0] = incumbent
            candidate[:,1] = proposal
            candidate[:,2] = previous[:,None]
            candidate[:,3] = 0
            candidate[:,4:4+template.shape[1]] = template
            z = self.world.simulate(ctx,candidate.flatten(0,1),past)
            q, retain = self.world.read(z)
            angle = 2.*(q.reshape(count,n,h,4)*target[:,None,None]).sum(-1).abs().clamp(0,1).acos()
            risk = (1-retain.sigmoid()).reshape(count,n,h)
            delta = torch.diff(candidate,dim=2,prepend=previous[:,None,None].expand(-1,n,-1,-1))
            cost = angle[:,:,-1]+.35*angle.mean(-1)+2.5*risk.amax(-1)+.12*delta.square().mean((-2,-1))
            elite_ids = cost.topk(max(3,n//10),largest=False).indices
            elite = candidate[row[:,None],elite_ids]
            new_cost = cost[row,elite_ids[:,0]]
            better = new_cost < incumbent_cost
            incumbent = torch.where(better[:,None,None],elite[:,0],incumbent)
            incumbent_cost = torch.minimum(new_cost,incumbent_cost)
            mean = elite.mean(1)
            std = elite.std(1,unbiased=False).clamp_min(.06)
        command = incumbent[:,0]
        if exploration:
            # Dampen randomization near drops, while covering actions that the
            # planner itself would otherwise never execute.
            perturbation = torch.randn(command.shape,device=context.device,generator=self.generator)
            command = (command+exploration*perturbation).clamp(-1,1)
        return command,incumbent
