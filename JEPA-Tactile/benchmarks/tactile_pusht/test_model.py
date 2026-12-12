import os
import unittest

import torch

from .model import MultimodalJEPA
from .planning import Planner
from .source import load_backbone


@unittest.skipUnless(os.getenv("PUSHT_RUNTIME"), "Set PUSHT_RUNTIME to test the official checkpoint")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backbone = load_backbone(os.environ["PUSHT_RUNTIME"])
        cls.model = MultimodalJEPA(
            backbone, {"history": 8, "patch_size": 14, "image_size": 224, "latent_dim": 192, "taxels": 32},
            {"tactile": {"mean": [0] * 3, "scale": [1] * 3},
             "proprio": {"mean": [0] * 4, "scale": [1] * 4}},
        ).eval()

    def test_blind_bypass_and_rgb_invariance(self):
        m = self.model
        sensory = {"tactile": torch.randn(1, 8, 32, 3), "proprio": torch.randn(1, 8, 4),
                   "past_action": torch.zeros(1, 8, 2),
                   "valid": torch.tensor([[False] * 7 + [True]]),
                   "tactile_valid": torch.zeros(1, 8, dtype=torch.bool)}
        hook = m.backbone.encoder.register_forward_pre_hook(
            lambda *args: self.fail("Blind policy invoked the visual encoder"))
        try:
            with torch.inference_mode():
                first = m.encode(sensory)
                second = m.encode({**sensory, "pixels": torch.randint(0, 256, (1, 224, 224, 3))}, drop=1)
                torch.testing.assert_close(first, second, atol=0, rtol=0)
                settings = {"execute": 5, "samples": 8, "elites": 2, "iterations": 2, "consistency": 0}
                planners = [Planner(m.backbone, {"blocks": 5, "block_size": 5}, settings,
                                    {"mean": [0, 0], "scale": [1, 1]}, 2, "cpu") for _ in range(2)]
                first_actions = planners[0].plan(first, first)
                second_actions = planners[1].plan(second, first)
                torch.testing.assert_close(torch.from_numpy(first_actions), torch.from_numpy(second_actions),
                                           atol=0, rtol=0)
        finally:
            hook.remove()

    @torch.inference_mode()
    def test_visual_compatibility(self):
        m = self.model
        pixels = torch.randint(0, 256, (2, 224, 224, 3))
        upstream_input = (pixels.permute(0, 3, 1, 2) / 255 - m.rgb_mean) / m.rgb_scale
        expected = m.backbone.encode({"pixels": upstream_input[:, None]})["emb"][:, 0]
        torch.testing.assert_close(m.encode({"pixels": pixels}, visual_only=True), expected)
