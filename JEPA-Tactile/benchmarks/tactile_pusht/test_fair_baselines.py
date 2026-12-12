import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from .evaluate import make_goal, visual_goal_inputs
from .fair_baselines import BehavioralCloning, CloningWindows, Suite, adapter
from .followup import read


class FairBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = read(Path(__file__).with_name("config.json"))["model"]
        cls.stats = {name: {"mean": [1.] * width, "scale": [2.] * width}
                     for name, width in (("action", 2), ("proprio", 4), ("tactile", 3))}

    def test_windows_bind_actions_and_goal_to_same_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, cache = [], {}
            for episode in (10, 20):
                path = Path(directory) / f"episode-{episode}.h5"
                paths.append(path)
                with h5py.File(path, "w") as file:
                    sensory = file.create_group("sensory")
                    sensory["tactile"] = np.zeros((4, 32, 3), np.float32)
                    sensory["proprio"] = np.broadcast_to(
                        np.arange(episode, episode + 4, dtype=np.float32)[:, None], (4, 4))
                    sensory["tactile_valid"] = np.arange(4) > 0
                    sensory["action"] = np.broadcast_to(
                        np.arange(episode, episode + 3, dtype=np.float32)[:, None], (3, 2))
                cache[episode] = {"teacher": torch.arange(episode, episode + 4)[:, None]}
            dataset = CloningWindows(paths, cache, self.spec, self.stats["action"], 25)
            self.assertEqual(len(dataset), 12)
            inputs, goal, actions, valid = dataset[4]
            self.assertEqual(goal.item(), 13)
            np.testing.assert_array_equal(inputs["valid"], [0, 0, 0, 0, 0, 0, 1, 1])
            np.testing.assert_array_equal(inputs["proprio"][-2:, 0], [10, 11])
            np.testing.assert_allclose(inputs["past_action"][-1], [4.5, 4.5])
            np.testing.assert_allclose(actions[:2, 0], [5, 5.5])
            self.assertEqual(valid.sum(), 2)
            self.assertEqual(dataset[6][1].item(), 21)

    def test_bc_is_vision_invariant_and_masks_targets(self):
        model = BehavioralCloning(self.spec, self.stats, 25).eval()
        rgb = torch.zeros((2, 224, 224, 3), dtype=torch.uint8)
        inputs = visual_goal_inputs(rgb, torch.zeros((2, 4)), self.spec, "cpu")
        goal = torch.zeros((2, 192))
        with torch.no_grad():
            with patch.object(model.encoder, "visual", side_effect=AssertionError("Online vision accessed")):
                actual = model(inputs, goal)
                clean = model({key: value for key, value in inputs.items() if key != "pixels"}, goal)
                inputs["pixels"].random_(0, 255)
                torch.testing.assert_close(model(inputs, goal), clean)
                torch.testing.assert_close(actual, clean)
        suite = object.__new__(Suite)
        suite.device = "cpu"
        valid = torch.arange(25)[None].expand(2, -1) < 2
        targets = actual.clone()
        targets[~valid] = 999
        error, count, horizon = suite.batch_error(model, (inputs, goal, targets, valid), "bc")
        self.assertEqual(count.item(), 8)
        torch.testing.assert_close(error, torch.zeros_like(error))
        self.assertTrue((horizon[:, 2:] == 0).all())

    def test_goal_helper_marks_only_current_proprio_and_vision(self):
        class GoalEncoder:
            def encode(self, inputs):
                return inputs
        state = np.arange(7).tolist()
        result = make_goal({"pixels": np.zeros((1, 224, 224, 3), np.uint8)},
                           {"episode": 10, "goal_row": 0, "goal_state": state}, GoalEncoder(),
                           {"model": self.spec, "device": "cpu"}, self.stats["action"], "full", Path("."))
        self.assertEqual(result["valid"].sum().item(), 1)
        self.assertEqual(result["proprio"][0, -1].tolist(), [0, 1, 5, 6])
        self.assertFalse(result["past_action"].any())
        self.assertFalse(result["tactile_valid"].any())
        self.assertEqual(adapter(192)(torch.zeros(3, 192)).shape, (3, 192))


if __name__ == "__main__":
    unittest.main()
