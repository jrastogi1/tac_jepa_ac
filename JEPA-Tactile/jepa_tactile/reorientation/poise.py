"""POISE-style rotation policy, curriculum and contact-wrench reward."""
import torch
from torch import distributed as distributed
from torch import nn
from torch.nn import functional as F

from .tactile_ppo import goal_quaternion, quaternion_error


def wrench_coverage(forces, contacts, center, object_radius, friction):
    """Approximate balanced force and torque coverage from four rays per contact."""
    strength = forces.norm(dim=-1, keepdim=True)
    normals = forces / strength.clamp_min(1e-6)
    finite = contacts.isfinite().all(-1, keepdim=True)
    arm = torch.where(finite, contacts - center[:, None], 0.) / object_radius
    vertical = normals.new_tensor((0., 0., 1.))
    horizontal = normals.new_tensor((0., 1., 0.))
    reference = torch.where(normals[..., 2:3].abs() < .9, vertical, horizontal)
    first = F.normalize(torch.cross(normals, reference, dim=-1), dim=-1)
    second = torch.cross(normals, first, dim=-1)
    tangent = torch.stack((first, -first, second, -second), dim=-2)
    rays = (normals.unsqueeze(-2) + friction * tangent)
    rays *= (finite * (strength / .5).clamp(0, 1)).unsqueeze(-2)
    moments = torch.cross(arm.unsqueeze(-2).expand_as(rays), rays, dim=-1)
    wrenches = torch.cat((rays, moments), dim=-1).flatten(1, 2)
    margins = torch.minimum(wrenches.amax(1), -wrenches.amin(1)).clamp(0, 1)
    eps = .01
    return ((margins + eps).pow(-8).mean(-1).pow(-.125) - eps).clamp(0, 1)


def task_goal(state, angle):
    axis = torch.zeros((len(state), 3), device=state.device)
    axis[:, 1] = angle / 30
    return goal_quaternion(state[:, 3:7], axis)


def signed_goals(n, frontier, device, generator, adaptive=True):
    choice = torch.rand(n, device=device, generator=generator)
    u = torch.rand(n, device=device, generator=generator)
    direction = torch.where(torch.rand(n, device=device, generator=generator) < .5, -1., 1.)
    lower = max(5., frontier - 5)
    exposed = 5 + (frontier - 5) * u
    edge = lower + (frontier - lower) * u
    angle = torch.where(choice < .6, edge, torch.where(choice < .9, exposed, frontier))
    return (direction * angle, (choice < .6) | (choice >= .9)) if adaptive else (
        direction * exposed, exposed >= frontier - 5)


class Curriculum:
    def __init__(self, adaptive=True, start=10):
        self.adaptive = adaptive
        self.frontier = start if adaptive else 180
        self.success = 0
        self.trials = 0

    def update(self, success, trials):
        self.success += success
        self.trials += trials
        rate = self.success / max(1, self.trials)
        if self.trials < 128:
            return rate, False
        self.success = self.trials = 0
        advance = self.adaptive and rate >= .4 and self.frontier < 180
        if advance:
            self.frontier = min(180, self.frontier + 10)
        return rate, advance

    def sample(self, n, device, generator):
        return signed_goals(n, self.frontier, device, generator, self.adaptive)


def rotation_reward(error, previous_error, position, quality, quality_ref, torque, power,
                    aligned, verified, dropped, grasp_weight):
    rotation = .35 * (-error / 30).exp() + .25 * ((previous_error-error)/15).clamp(-1, 1)
    position_weight = torch.where(error > 45, .03, torch.where(error > 25, .08, .18))
    position_scale = torch.where(error > 45, .030, torch.where(error > 25, .020, .015))
    position_reward = position_weight * (-position / position_scale).exp()
    quality_loss = ((quality_ref - quality) / quality_ref.clamp_min(.08)).clamp(0, 1).square()
    return (rotation + position_reward + grasp_weight * (1 - quality_loss)
            + .35 * aligned + 6. * verified - 15. * dropped
            - .008 * torque - .004 * power)


def tower(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 256),
                         nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, outputs))


class Policy(nn.Module):
    def __init__(self, observation_dim, privileged_dim):
        super().__init__()
        self.actor = tower(observation_dim, 16)
        self.critic = tower(observation_dim + privileged_dim, 1)
        self.log_std = nn.Parameter(torch.full((16,), -1.6))
        with torch.no_grad():
            self.actor[-1].weight.mul_(.05)
            self.actor[-1].bias.zero_()

    def distribution(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.clamp(-3.5, 0.).exp())

    def value(self, obs, privileged):
        return self.critic(torch.cat((obs, privileged), dim=-1)).squeeze(-1)


def gae(reward, done, value, next_value, gamma=.99, lam=.95):
    result = torch.empty_like(reward)
    carry = torch.zeros_like(next_value)
    for i in reversed(range(len(reward))):
        live = (~done[i]).to(reward.dtype)
        delta = reward[i] + gamma * live * next_value - value[i]
        carry = delta + gamma * lam * live * carry
        result[i] = carry
        next_value = value[i]
    return result, result + value


def ppo_update(policy, optimizer, buffers, bootstrap, epochs, minibatch, demos=None, anchor=0., target_kl=0.):
    obs, privileged, raw, old_logp, values, reward, done = buffers
    advantages, returns = gae(reward, done, values, bootstrap)
    workers = distributed.get_world_size() if distributed.is_initialized() else 1
    if workers > 1:
        moments = torch.stack((advantages.mean(), advantages.square().mean()))
        distributed.all_reduce(moments)
        mean, square_mean = moments / workers
        advantages = (advantages-mean) / (square_mean-mean.square()).clamp_min(1e-12).sqrt()
    else:
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    parameters = list(policy.parameters())
    obs, privileged, raw = [x.flatten(0, 1) for x in (obs, privileged, raw)]
    old_logp, values, advantages, returns = [x.flatten() for x in (old_logp, values, advantages, returns)]
    stats = torch.zeros(3, device=obs.device)
    updates = 0
    for _ in range(epochs):
        epoch_kl = torch.zeros((), device=obs.device)
        count = 0
        for idx in torch.randperm(len(obs), device=obs.device).split(minibatch):
            dist = policy.distribution(obs[idx])
            delta = dist.log_prob(raw[idx]).sum(-1) - old_logp[idx]
            ratio = delta.exp()
            pg = -torch.minimum(ratio * advantages[idx], ratio.clamp(.8, 1.2) * advantages[idx]).mean()
            v = policy.value(obs[idx], privileged[idx])
            value_anchor = values[idx]
            v_loss = torch.maximum((v - returns[idx]).square(),
                                   (value_anchor + (v-value_anchor).clamp(-.2, .2) - returns[idx]).square()).mean()
            entropy = dist.entropy().sum(-1).mean()
            loss = pg + .25 * v_loss - .002 * entropy
            if anchor and demos is not None:
                demo_obs, demo_cmd, weights = demos
                demo_idx = torch.randint(len(demo_obs), (max(1,minibatch//2),), device=obs.device)
                error = F.smooth_l1_loss(policy.actor(demo_obs[demo_idx]).tanh(),
                                         demo_cmd[demo_idx], reduction='none').mean(-1)
                loss += anchor * (weights[demo_idx]*error).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if workers > 1:
                grad = torch.cat([p.grad.reshape(-1) for p in parameters])
                distributed.all_reduce(grad)
                grad.div_(workers)
                for param, averaged in zip(parameters, grad.split([p.numel() for p in parameters])):
                    param.grad.copy_(averaged.view_as(param))
            nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            approx_kl = ((ratio - 1) - delta).detach().mean()
            stats += torch.stack((pg.detach(), v_loss.detach(), approx_kl))
            epoch_kl += approx_kl
            count += 1
            updates += 1
        if target_kl and workers > 1:
            distributed.all_reduce(epoch_kl)
            epoch_kl.div_(workers)
        if target_kl and epoch_kl / count > 1.5 * target_kl:
            break
    if workers > 1:
        distributed.all_reduce(stats)
    return (stats / (updates * workers)).tolist()


def error_degrees(state, target):
    return quaternion_error(state[:, 3:7], target)
