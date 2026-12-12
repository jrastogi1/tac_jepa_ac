import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from .source import save_json
from .windows import ReplayWindows


class WindowTests(unittest.TestCase):
    def test_causal_transition_index_and_episode_tail(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)
            states = np.arange(32, dtype=np.float32)
            actions = np.column_stack((states, -states))
            with h5py.File(path / "episode-9.h5", "w") as file:
                group = file.create_group("sensory")
                group["tactile"] = np.broadcast_to(states[:, None, None], (32, 16, 3))
                group["tactile_valid"] = states > 0
                group["proprio"] = np.broadcast_to(states[:, None], (32, 4))
                group["pixels"] = states[:, None, None, None].astype(np.uint8)
                group["action"] = actions
            save_json(path / "validation.json", {
                "episodes": {"train": [9]}, "lengths": {"9": 32},
                "normalization": {"action": {"mean": [0, 0], "scale": [1, 1]}},
            })
            windows = ReplayWindows(path, "train", history=8)
            self.assertEqual(windows[0]["valid"][0].tolist(), [False] * 7 + [True])
            initial = windows[12]
            self.assertEqual(initial["past_action"][0, :, 0].tolist(), list(range(4, 12)))
            self.assertEqual(initial["proprio"][0, :, 0].tolist(), list(range(5, 13)))
            self.assertEqual(initial["actions"][0, ::2].tolist(), list(range(12, 17)))
            self.assertEqual(initial["pixels"][:, 0, 0, 0].tolist(), [12, 17, 22, 27, 31, 31])
            self.assertEqual(initial["prefix_valid"].tolist(), [True, True, True, False, False])
            self.assertTrue(windows[26]["prefix_valid"][0])
            self.assertEqual(len(windows), 27)
