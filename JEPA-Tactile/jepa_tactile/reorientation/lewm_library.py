"""Retrieve feasible plan seeds from successful expert training episodes."""
import torch
from torch import nn

from .lewm import as_quat
from .tactile_ppo import quaternion_multiply


def _orientation(q):
    # qq^T is continuous at 180 degrees and identical for q and -q.
    return (q.unsqueeze(-1) * q.unsqueeze(-2)).flatten(-2)


def _descriptor(obs):
    error = as_quat(obs[..., :3] / 4)
    current = as_quat(obs[..., 3:6] / 4)
    target = quaternion_multiply(error, current)
    base = obs[..., 19:35] - obs[..., 35:51] / 3
    origin = obs[..., 84:87] - obs[..., 10:13]
    # Physical scales and group sizes balance goal, grasp and current hand state.
    return torch.cat((2.5 * _orientation(target), 1.5 * _orientation(current),
                      .8 * _orientation(obs[..., 6:10]), .7 * base, .5 * origin,
                      .4 * obs[..., 10:13], .4 * obs[..., 35:51], .5 * obs[..., 67:83],
                      .2 * obs[..., 16:19].clamp(-3, 3), .08 * obs[..., 87:99].clamp(-4, 4)), -1)


class ExpertLibrary(nn.Module):
    def __init__(self, keys, norms, center, commands):
        super().__init__()
        self.register_buffer('keys', keys)
        self.register_buffer('norms', norms)
        self.register_buffer('center', center)
        self.register_buffer('commands', commands)

    def _at_step(self, query, step, horizon, count):
        # One matrix product per synchronized simulator decision. The squared
        # query norm is identical for all episodes and cancels in the ranking.
        distances = self.norms[step] - 2 * (query @ self.keys[step].T)
        nearby = distances.topk(min(3 * count, distances.shape[-1]), largest=False).indices
        times = (step + torch.arange(horizon, device=query.device)).clamp_max(self.keys.shape[0]-1)
        candidates = self.commands[nearby[..., None], times]
        # Keep the nearest seed, then cover distinct command sequences among the
        # local matches. The nearest half receive greater weight in tied modes.
        opening = candidates[:, :, :min(horizon, 3)].flatten(2).contiguous()
        pairwise = torch.cdist(opening, opening)
        rows = torch.arange(len(query), device=query.device)
        first = torch.zeros_like(rows)
        choices = [first]
        novelty = pairwise[rows, first]
        available = torch.ones_like(novelty, dtype=torch.bool)
        preference = torch.linspace(1., .5, novelty.shape[1], device=query.device)
        for _ in range(1, count):
            available[rows, choices[-1]] = False
            index = (novelty * preference).masked_fill(~available, -1).argmax(-1)
            choices.append(index)
            novelty = torch.minimum(novelty, pairwise[rows, index])
        return candidates[rows[:, None], torch.stack(choices, dim=1)]

    @torch.no_grad()
    def retrieve(self, obs, horizon, count, remaining=None):
        count = min(count, self.commands.shape[0])
        query = _descriptor(obs) - self.center
        decisions = self.keys.shape[0]
        if remaining is not None:
            return self._at_step(query, max(0, min(decisions-remaining, decisions-1)), horizon, count)
        # External callers can submit asynchronous decisions from several episodes.
        steps = (obs[:, 83] * decisions).round().long().clamp(0, decisions-1)
        result = obs.new_empty(len(obs), count, horizon, self.commands.shape[-1])
        for step in steps.unique().tolist():
            subset = steps == step
            result[subset] = self._at_step(query[subset], step, horizon, count)
        return result


@torch.no_grad()
def attach_expert_library(model, expert):
    """Build once from the expert train split, before adding any online replay."""
    complete = expert.success & ~expert.drop & expert.valid.all(-1)
    if not complete.any():
        raise ValueError('The expert training library requires at least one successful complete trajectory')
    raw = _descriptor(expert.features[complete, :-1])
    center = raw.mean((0, 1))
    keys = (raw-center).transpose(0, 1).contiguous()
    model.expert_library = ExpertLibrary(keys, keys.square().sum(-1), center, expert.actions[complete])
    return model.expert_library


def restore_expert_library(model, state_dict):
    prefix = 'expert_library.'
    if prefix + 'keys' in state_dict:
        tensors = [torch.empty_like(state_dict[prefix + name], device=model.center.device)
                   for name in ('keys', 'norms', 'center', 'commands')]
        model.expert_library = ExpertLibrary(*tensors)
