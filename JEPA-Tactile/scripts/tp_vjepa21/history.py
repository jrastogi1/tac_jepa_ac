"""Causal histories ending exactly at the evaluated decision."""
import numpy as np


def histories(values, offset, endpoints, steps):
    indices = np.asarray(endpoints)[:, None] + np.arange(1 - steps, 1)
    valid = indices >= 0
    x = values[offset + np.maximum(indices, 0)].copy()
    x[~valid] = 0
    return x, valid
