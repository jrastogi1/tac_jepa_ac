"""Split complete encoder lanes and PPO minibatches across a local GPU pair."""
import copy

import torch
from torch import nn

from .model import SENSORY


def gpu_pair(module):
    device = next(module.parameters()).device
    return device.type == "cuda" and torch.cuda.device_count() == 2


class EpisodeEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, current, first, hidden, full=False, blind=False):
        def encode(batch):
            visible = batch["valid"][..., None].expand_as(batch["visible"]) if full else batch["visible"]
            return self.encoder.features(*(batch[key] for key in SENSORY),
                                         None if blind else batch.get("rgb"), visible,
                                         None if full else batch["box"])

        f = encode(current)
        reference = encode(first)[:, 0]
        z, hidden = self.encoder.sequence(f, reference, hidden.transpose(0, 1).contiguous())
        return z, hidden.transpose(0, 1).contiguous()


def training_encoder(encoder):
    lanes = EpisodeEncoder(encoder)
    return nn.DataParallel(lanes, device_ids=[0, 1]) if gpu_pair(encoder) else lanes


class EvaluationFeatures:
    """Hold a read-only encoder replica for a validation pass.

    Feature extraction is frame-local. Callers retain the original recurrent
    order and lane-specific reset references when consuming the gathered features.
    """
    def __init__(self, encoder):
        self.encoder = encoder
        self.replica = copy.deepcopy(encoder).to("cuda:1").eval() if gpu_pair(encoder) else None

    def __call__(self, tactile, pos, vel, prev, rgb=None, visible=None, boxes=None):
        shape = tactile.shape[:-1]
        args = (tactile, pos, vel, prev, rgb, visible, boxes)
        frames = tactile.numel() // tactile.shape[-1]
        if self.replica is None or frames < 2:
            return self.encoder.features(*args)
        flat = [x.flatten(0, len(shape)-1) if x is not None else None for x in args]
        mid = frames // 2
        left_inputs = [x[:mid] if x is not None else None for x in flat]
        right_inputs = [x[mid:].to("cuda:1", non_blocking=True) if x is not None else None for x in flat]
        # Each GPU has its own weights and executes the assigned half of the frames.
        right = self.replica.features(*right_inputs)
        left = self.encoder.features(*left_inputs)
        return torch.cat((left, right.to(tactile.device, non_blocking=True)), 0).reshape(*shape, -1)


def update_policy(algorithm):
    policy = algorithm.policy
    if not gpu_pair(policy):
        return algorithm.update()
    actor, critic = policy.actor, policy.critic
    policy.actor = nn.DataParallel(actor, device_ids=[0, 1])
    policy.critic = nn.DataParallel(critic, device_ids=[0, 1])
    try:
        return algorithm.update()
    finally:
        # Keep stable state-dict keys and retain the same optimized parameters.
        policy.actor, policy.critic = actor, critic
