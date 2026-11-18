"""Synchronous rollout pooling and parameter broadcast for small PPO policies."""
import numpy as np
import torch
import torch.distributed as dist


def pool_rollouts(rollouts, device):
    """Preserve independent GAE chains while concatenating worker experience."""
    eligible = [r for r in rollouts if len(r['reward'])]
    if not eligible:
        raise ValueError('Empty distributed rollout')
    batches = []
    for r in eligible:
        batch = {k: torch.as_tensor(np.array(v, copy=True), device=device) for k, v in r.items()}
        # A worker boundary cuts GAE recurrence, while next_value still
        # bootstraps the final observation unless physically terminated.
        batch['ended'][-1] = True
        batches.append(batch)
    return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}


def sync_policy(policy, source=0):
    """Gloo CPU broadcast; each simulator uses its own CUDA-visible GPU."""
    with torch.no_grad():
        flat = torch.nn.utils.parameters_to_vector(policy.parameters()).detach().cpu()
        dist.broadcast(flat, src=source)
        torch.nn.utils.vector_to_parameters(flat.to(next(policy.parameters()).device), policy.parameters())
