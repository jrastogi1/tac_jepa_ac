"""Sensor-only augmentations for a matched contact-JEPA research experiment.

The 16 entries are link-level normal resultants, not Xela taxels or shear.
Link order is index/middle/ring/thumb, four links each (see env.LINKS).
"""
import torch


ARMS = ('terminal', 'contact', 'invariant', 'shuffled', 'mae', 'random')
CONDITIONS = ('clean', 'gain_1.4', 'dead_middle', 'delay_2', 'noise_0.02')


def contact_mask(raw, generator=None):
    """Hide a whole finger or eight scattered links, preserving some contact.

    The same mask applies to all history frames and XYZ channels. If all
    measured active links were hidden, reveal the strongest one. No state,
    pose, action, goal, or downstream label determines this mask.
    """
    batch = len(raw)
    device = raw.device
    visible = torch.ones(batch, 16, dtype=torch.bool, device=device)
    local = torch.rand(batch, device=device, generator=generator) < .5
    finger = torch.randint(4, (batch,), device=device, generator=generator)
    links = torch.arange(16, device=device)[None]
    visible[local] = (links // 4 != finger[:, None])[local]
    order = torch.rand(batch, 16, device=device, generator=generator).argsort(1)
    scattered = torch.ones_like(visible)
    scattered.scatter_(1, order[:, :8], False)
    visible[~local] = scattered[~local]
    strength = raw.square().sum(-1).amax(1)
    active = strength > 1e-8
    lost = active.any(1) & ~(visible & active).any(1)
    visible[lost, strength[lost].argmax(1)] = True
    return visible[:, None, :, None]


def augment(raw, scale, generator=None):
    """A modest sensor-calibration nuisance, not a physical invariance claim."""
    shape = (len(raw),) + (1,) * (raw.ndim - 3) + (16, 1)
    gain = .8 + .4 * torch.rand(shape, device=raw.device, generator=generator)
    noise = torch.randn(raw.shape, device=raw.device, generator=generator) * scale * .005
    return raw * gain + noise


def corrupt(raw, condition, scale):
    """Fixed, deterministic held-out sensor shifts; never used for training."""
    if condition == 'clean':
        return raw
    if condition == 'gain_1.4':
        return raw * 1.4
    if condition == 'dead_middle':
        result = raw.clone()
        result[..., 4:8, :] = 0
        return result
    if condition == 'delay_2':
        # Delay within each causal history, without reading future frames.
        return torch.cat((raw[..., :1, :, :].expand(*raw.shape[:-3], 2, 16, 3), raw[..., :-2, :, :]), -3)
    if condition == 'noise_0.02':
        # Reproducible per-example noise; adding a batch dimension leaves the
        # corruption of an existing sample unchanged.
        index = torch.arange(raw.shape[-3] * 48, device=raw.device, dtype=raw.dtype)
        noise = torch.sin(index * 12.9898 + 78.233).reshape(raw.shape[-3:])
        return raw + .02 * scale * noise
    raise ValueError(condition)
