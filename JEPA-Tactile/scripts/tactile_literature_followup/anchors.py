"""Training-only anchors for recursive physical-state prediction."""

import torch


def unroll(estimator, observations, initial, resets, calibrations, anchor_mask, anchors):
    """Anchor the prior at t-1 before predicting the state at t.

    Physical resets take precedence over anchors. Inputs and outputs remain
    aligned to the same frame. Detach oracle labels and the carried boundary
    state so gradients only traverse this training sequence.
    """
    if resets.shape != anchor_mask.shape or observations.shape[:2] != resets.shape:
        raise ValueError('Observations, resets, and anchors must share time and lane axes')
    current = initial.detach()
    predictions = []
    for obs, reset, calibration, use_anchor, anchor in zip(
            observations, resets, calibrations, anchor_mask, anchors, strict=True):
        prior = torch.where((use_anchor & ~reset)[:, None], anchor.detach(), current)
        predicted = estimator(obs, prior)
        current = torch.where(reset[:, None], calibration.detach(), predicted)
        predictions.append(current)
    return torch.stack(predictions)
