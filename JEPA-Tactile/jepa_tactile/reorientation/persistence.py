"""Causal baselines for overlapping tactile-history forecasts."""
import torch

def history_shift_persistence(history,k):
    """Age known frames by k and hold the last observed force for new frames.

    Works in raw or elementwise-preprocessed coordinates. Never reads a future
    history. For H_t=[f_{t-9},...,f_t], k=3 returns
    [f_{t-6},...,f_t,f_t,f_t,f_t].
    """
    if not isinstance(k,int) or not 1<=k<=history.shape[1]:
        raise ValueError('Require 1 <= horizon <= history length')
    return torch.cat((history[:,k:],history[:,-1:].expand(-1,k,*history.shape[2:])),dim=1)

def shuffled_example_indices(count,seed=731):
    """Deterministic example derangement, preserving each action prefix order."""
    import numpy as np
    if count<2:raise ValueError('Need at least two examples to shuffle')
    order=np.random.default_rng(seed).permutation(count)
    donor=np.empty(count,dtype=np.int64);donor[order]=np.roll(order,1)
    assert (donor!=np.arange(count)).all()
    return donor
