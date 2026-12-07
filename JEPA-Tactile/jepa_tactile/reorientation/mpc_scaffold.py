"""Pose-aware simulation expert for the Allegro reorientation task."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .tactile_ppo import relative_rotvec


def observation(env, initial, target, previous, step, rich=False):
    """Inputs available before issuing the next command. Quaternions are wxyz."""
    score = env.score_state()
    state = score['state']
    joint = env.hand.data.joint_pos[:, env.ids]
    inputs = torch.cat([
        relative_rotvec(state[:, 3:7], target) * 4,
        relative_rotvec(initial[:, 3:7], state[:, 3:7]) * 4,
        initial[:, 3:7], (state[:, :3] - initial[:, :3]) * 50,
        state[:, 7:10] * 5, state[:, 10:13] * .2,
        joint, (joint - env.base) * 3, env.hand.data.joint_vel[:, env.ids] * .1,
        previous, torch.full_like(previous[:, :1], step / 50),
    ], dim=-1)

    if rich:
        forces = score['force'].flatten(1)
        inputs = torch.cat([inputs, state[:, :3] * 50,
                            forces.sign() * torch.log1p(forces.abs())], dim=-1)
    return inputs


class Expert(nn.Module):
    def __init__(self, inputs, width=256, actions=4):
        super().__init__()
        self.actions = actions
        self.rich = inputs == 83 + actions
        self.body = nn.Sequential(nn.Linear(inputs, width), nn.LayerNorm(width), nn.Tanh(),
                                  nn.Linear(width, width), nn.LayerNorm(width), nn.Tanh())
        self.mean = nn.Linear(width, actions)
        self.log_std = nn.Linear(width, actions)
        self.register_buffer('center', torch.zeros(inputs))
        self.register_buffer('scale', torch.ones(inputs))
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, math.log(.3))

    def parameters_at(self, obs):
        hidden = self.body(((obs - self.center) / self.scale).clamp(-8, 8))
        mean = self.mean(hidden)
        if self.rich:
            # A near-hold can preserve the last joint targets without relearning identity.
            mean = mean + (.95 * obs[:, 67:67+self.actions]).clamp(-.98, .98).atanh()
        return mean, self.log_std(hidden).clamp(-6, math.log(5))

    def forward(self, obs):
        mean, _ = self.parameters_at(obs)
        return mean.tanh()

    def sample(self, obs, recorded=None):
        mean, log_std = self.parameters_at(obs)
        z = (mean + log_std.exp() * torch.randn_like(mean) if recorded is None
             else recorded.clamp(-.98, .98).atanh())
        gaussian = -.5 * ((z - mean) / log_std.exp()).square() - log_std - .5 * math.log(2 * math.pi)
        jacobian = 2 * (math.log(2) - z - F.softplus(-2 * z))
        return z.tanh(), (gaussian - jacobian).sum(-1)


def load_expert(path, device='cpu'):
    record = torch.load(path, map_location=device, weights_only=True)
    actor = Expert(record['inputs'], actions=record.get('actions', 4)).to(device)
    actor.load_state_dict(record['actor'])
    actor.hold = int(record['hold'])
    return actor.eval(), record['physics']


@torch.no_grad()
def initialize_actor(actor, prior):
    """Embed the old policy in the first four directions of the larger interface."""
    if actor.actions == prior.actions:
        actor.load_state_dict(prior.state_dict())
        return
    if not (actor.rich and prior.rich and actor.actions == 16 and prior.actions == 4):
        raise ValueError('Unsupported action expansion')
    indices = torch.cat((torch.arange(71, device=actor.center.device),
                         torch.arange(83, 99, device=actor.center.device)))
    actor.body[0].weight.zero_()
    actor.body[0].weight[:, indices] = prior.body[0].weight
    actor.body[0].bias.copy_(prior.body[0].bias)
    actor.body[1:].load_state_dict(prior.body[1:].state_dict())
    actor.center[indices] = prior.center
    actor.scale[indices] = prior.scale
    for head, old in ((actor.mean, prior.mean), (actor.log_std, prior.log_std)):
        head.weight.zero_()
        head.weight[:4].copy_(old.weight)
        head.bias[:4].copy_(old.bias)
    actor.mean.bias[4:].zero_()
    actor.log_std.bias[4:].fill_(math.log(.10))


class CriticEnsemble(nn.Module):
    """Independent Q networks evaluated in batched matrix multiplies."""
    def __init__(self, inputs, size=10, width=128, actions=4):
        super().__init__()
        self.size = size
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        self.gains, self.offsets = nn.ParameterList(), nn.ParameterList()
        for din, dout in [(inputs + actions, width), (width, width), (width, 1)]:
            w = torch.empty(size, din, dout).uniform_(-1 / math.sqrt(din), 1 / math.sqrt(din))
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(torch.zeros(size, 1, dout)))
            if dout > 1:
                self.gains.append(nn.Parameter(torch.ones(size, 1, dout)))
                self.offsets.append(nn.Parameter(torch.zeros(size, 1, dout)))

    def forward(self, obs, action, ids=None):
        x = torch.cat([obs, action], -1)
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            w, b = (weight, bias) if ids is None else (weight[ids], bias[ids])
            x = torch.matmul(x, w) + b
            if i < len(self.gains):
                g, o = self.gains[i], self.offsets[i]
                if ids is not None:
                    g, o = g[ids], o[ids]
                x = (F.layer_norm(x, (x.shape[-1],)) * g + o).tanh()
        return x.squeeze(-1)


class SAC:
    def __init__(self, inputs, device, actions=4):
        self.actor = Expert(inputs, actions=actions).to(device)
        self.critic = CriticEnsemble(inputs, actions=actions).to(device)
        self.target_entropy = 4 if actions == 4 else actions / 2
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.log_alpha = torch.tensor(math.log(.05), device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=1e-4)

    def normalized(self, obs):
        return ((obs - self.actor.center) / self.actor.scale).clamp(-8, 8)

    def update(self, batch, offline=False, imitation_weight=0.):
        obs, action, reward, after, terminal, next_demo = batch[:6]
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            sampled, logp = self.actor.sample(after, next_demo if offline else None)
            # SARSA evaluates the recorded next action, including saturated commands.
            next_action = next_demo if offline else sampled
            pair = torch.randperm(self.critic.size, device=obs.device)[:2]
            q = self.target(self.normalized(after), next_action, pair).min(0).values
            soft_value = q - (.02 if offline else alpha) * logp
            target = reward + .995 * (1 - terminal) * soft_value
        x = self.normalized(obs)
        values = self.critic(x, action)
        loss = (values - target[None]).square().mean()
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_opt.step()
        with torch.no_grad():
            for old, new in zip(self.target.parameters(), self.critic.parameters()):
                old.lerp_(new, .01)
        if not offline:
            self.critic.requires_grad_(False)
            sampled, logp = self.actor.sample(obs)
            objective = (alpha * logp - self.critic(x, sampled).mean(0)).mean()
            if imitation_weight:
                expert = batch[6]
                predicted = self.actor(obs)
                with torch.no_grad():
                    demo_q = self.critic(x, action).mean(0)
                    actor_q = self.critic(x, predicted).mean(0)
                    keep = expert * (demo_q >= actor_q)
                imitation = (predicted - action).square().mean(-1)
                objective += imitation_weight * (keep * imitation).sum() / keep.sum().clamp_min(1)
            self.actor_opt.zero_grad(set_to_none=True)
            objective.backward()
            self.actor_opt.step()
            self.critic.requires_grad_(True)
            self.alpha_opt.zero_grad(set_to_none=True)
            (-(self.log_alpha * (logp.detach() - self.target_entropy)).mean()).backward()
            self.alpha_opt.step()
