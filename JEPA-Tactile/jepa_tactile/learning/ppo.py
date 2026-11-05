"""Small on-policy PPO; simulator state is restricted to an optional critic."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

ACTOR_DIM = 368 * 3 + 69
PRIVILEGED_DIM = 21


def actor_observation(obs):
    """Current force frame only, without history, task state, reward or info."""
    force = np.asarray(obs['tactile_force'], dtype=np.float32).reshape(368, 3)
    proprio = np.asarray(obs['proprioception'], dtype=np.float32).reshape(69)
    x = np.concatenate((np.sign(force).ravel() * np.log1p(np.abs(force).ravel() / 2), proprio))
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite actor observation')
    return x


def privileged_observation(env, task):
    """Object pose/velocity, goal, and task progress; never passed to actor."""
    state = env.object.data.root_state_w[0].detach().cpu().numpy().copy()
    goal = np.zeros(3, dtype=np.float32)
    progress = np.zeros(5, dtype=np.float32)
    if task == 'grasp':
        goal[:] = env.goal
        progress[0] = float(env.evaluator.ever_lifted)
    elif task == 'door':
        progress[:2] = env.angles()
        progress[2] = float(env.latch.released)
        goal[:] = env.handle_position()
    elif task == 'valve':
        progress[:2] = [env.angle(), env.initial_angle]
        goal[:] = env.center()
    else:
        raise ValueError(task)
    x = np.concatenate((state, goal, progress)).astype(np.float32)
    if x.shape != (PRIVILEGED_DIM,) or not np.isfinite(x).all():
        raise ValueError('Invalid privileged observation')
    return x


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, outputs))


class Policy(nn.Module):
    def __init__(self, privileged=False):
        super().__init__()
        self.privileged = privileged
        self.actor = mlp(ACTOR_DIM, 22)
        self.critic = mlp(ACTOR_DIM + (PRIVILEGED_DIM if privileged else 0), 1)
        self.log_std = nn.Parameter(torch.full((22,), -1.0))
        nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, actor):
        return Normal(self.actor(actor), self.log_std.clamp(-5, 1).exp())

    def value(self, actor, privileged=None):
        if self.privileged:
            if privileged is None:
                raise ValueError('Privileged critic requires simulator state')
            actor = torch.cat((actor, privileged), dim=-1)
        return self.critic(actor).squeeze(-1)

    def log_prob(self, actor, raw_action):
        # Stable tanh Jacobian; PPO stores pre-squash actions, never clipped ones.
        correction = 2 * (np.log(2) - raw_action - nn.functional.softplus(-2 * raw_action))
        return (self.distribution(actor).log_prob(raw_action) - correction).sum(-1)

    @torch.no_grad()
    def act(self, actor, deterministic=False):
        dist = self.distribution(actor)
        raw = dist.mean if deterministic else dist.sample()
        return raw.tanh(), raw, self.log_prob(actor, raw)


def advantages(rewards, values, next_values, terminated, ended, gamma=.99, lam=.95):
    """Bootstrap time limits, but never propagate GAE across resets."""
    result = torch.zeros_like(rewards)
    carry = 0.
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * next_values[i] * (~terminated[i]) - values[i]
        carry = delta + gamma * lam * (~ended[i]) * carry
        result[i] = carry
    return result, result + values


def update(policy, optimizer, batch, epochs=4, minibatch=64, clip=.2):
    adv, returns = advantages(batch['reward'], batch['value'], batch['next_value'], batch['terminated'], batch['ended'])
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    metrics = []
    for _ in range(epochs):
        for ids in torch.randperm(len(adv), device=adv.device).split(minibatch):
            logp = policy.log_prob(batch['actor'][ids], batch['raw'][ids])
            ratio = (logp - batch['logp'][ids]).exp()
            surrogate = torch.minimum(ratio * adv[ids], ratio.clamp(1-clip, 1+clip) * adv[ids])
            value = policy.value(batch['actor'][ids], batch['privileged'][ids] if policy.privileged else None)
            value_loss = .5 * (value - returns[ids]).square().mean()
            # Monte Carlo entropy of the squashed distribution, with fresh samples.
            raw = policy.distribution(batch['actor'][ids]).rsample()
            entropy = -policy.log_prob(batch['actor'][ids], raw).mean()
            loss = -surrogate.mean() + .5 * value_loss - .001 * entropy
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite PPO loss')
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            metrics.append([loss.item(), value_loss.item(), entropy.item()])
    return dict(zip(('loss', 'value_loss', 'entropy'), np.mean(metrics, axis=0).tolist()))
