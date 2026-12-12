"""Sample chronological action prefixes and causal histories from completed episodes."""

import json
from pathlib import Path

import h5py
import hdf5plugin  # Required for exact-pixel virtual sidecars.
import numpy as np
import torch
from torch.utils.data import Dataset


def history_indices(length, ends):
    ends = np.asarray(ends, dtype=np.int64)
    indices = ends[:, None] + np.arange(1 - length, 1)
    return indices.clip(min=0), indices >= 0


def causal_history(frames, actions, ends, length, action_mean, action_scale):
    indices, valid = history_indices(length, ends)
    incoming = np.zeros((*indices.shape, actions.shape[-1]), np.float32)
    has_action = (indices > 0) & valid
    incoming[has_action] = (actions[indices[has_action] - 1] - action_mean) / action_scale
    result = {
        key: np.where(valid.reshape(*valid.shape, *([1] * (value.ndim - 1))), value[indices], 0)
        for key, value in frames.items()
    }
    result.update(past_action=incoming, valid=valid)
    return result


class ReplayWindows(Dataset):
    """Training inputs come solely from synchronized sensory and command arrays."""

    def __init__(self, replay_root, split, history=8, block_size=5, blocks=5, count=None):
        self.root = Path(replay_root)
        self.history = history
        self.block_size = block_size
        self.horizon = block_size * blocks
        self.index = []
        manifest = json.loads((self.root / "validation.json").read_text())
        self.stats = manifest["normalization"]
        self.action_mean = np.asarray(self.stats["action"]["mean"], dtype=np.float32)
        self.action_scale = np.asarray(self.stats["action"]["scale"], dtype=np.float32)
        self.episode_ids = manifest["episodes"][split][:count]
        if not self.episode_ids:
            raise ValueError(f"No usable episodes in {split}")
        for episode in self.episode_ids:
            self.index.extend((episode, start)
                              for start in range(manifest["lengths"][str(episode)] - block_size))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        episode, start = self.index[idx]
        with h5py.File(self.root / f"episode-{episode}.h5", "r") as file:
            return self.window(episode, start, file["sensory"])

    def window(self, episode, start, sensory, targets_cache=None):
        last = min(start + self.horizon, len(sensory["proprio"]) - 1)
        targets = start + np.arange(self.block_size, self.horizon + 1, self.block_size)
        prefix_valid = targets <= last
        ends = np.concatenate(([start], np.minimum(targets, last)))
        first = max(0, start + 1 - self.history)
        frames = {key: sensory[key][first:last + 1] for key in ("tactile", "proprio", "tactile_valid")}
        raw = sensory["action"][max(0, first - 1):last]
        include_previous = int(first > 0)
        if include_previous:
            frames = {k: np.concatenate((np.zeros_like(v[:1]), v), axis=0)
                      for k, v in frames.items()}
        histories = causal_history(frames, raw, ends - first + include_previous, self.history,
                                   self.action_mean, self.action_scale)
        if targets_cache is None:
            unique, inverse = np.unique(ends, return_inverse=True)
            inputs = {"pixels": torch.from_numpy(sensory["pixels"][unique][inverse])}
        else:
            inputs = {"teacher_targets": targets_cache[ends]}
        commands = sensory["action"][start:last]
        packed = np.zeros((self.horizon, self.action_mean.size), dtype=np.float32)
        packed[:len(commands)] = (commands - self.action_mean) / self.action_scale
        return {
            **{key: torch.from_numpy(value) for key, value in histories.items()},
            **inputs, "actions": torch.from_numpy(packed.reshape(len(targets), -1)),
            "prefix_valid": torch.from_numpy(prefix_valid), "episode": episode, "step": start,
        }
