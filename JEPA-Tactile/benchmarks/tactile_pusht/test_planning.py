import os
import unittest

import torch

from .planning import LatentCost
from .source import load_backbone


@unittest.skipUnless(os.getenv("PUSHT_RUNTIME"), "Set PUSHT_RUNTIME to test the official checkpoint")
class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backbone = load_backbone(os.environ["PUSHT_RUNTIME"])

    @torch.inference_mode()
    def test_precomputed_latent_matches_official_candidate_cost(self):
        model = self.backbone
        gen = torch.Generator().manual_seed(42)
        frames = torch.rand(1, 2, 3, 224, 224, generator=gen)
        latents = model.encode({"pixels": frames})["emb"]
        actions = torch.randn(1, 6, 1, 50, generator=gen)
        for weight in (0.0, 1.0):
            with self.subTest(consistency=weight):
                model.consistency_loss_weight = weight
                model.action_num_blocks_per_step = [2, 3]
                official = model.get_cost({
                    "pixels": frames[:, None, :1].expand(1, 6, 1, 3, 224, 224),
                    "goal": frames[:, None, 1:].expand(1, 6, 1, 3, 224, 224),
                    "action": torch.zeros(1, 6, 1, 2),
                }, actions)
                new = LatentCost(model, 5, 5, weight).get_cost({
                    "belief": latents[:, :1].expand(-1, 6, -1),
                    "goal_latent": latents[:, 1:].expand(-1, 6, -1),
                }, actions)
                torch.testing.assert_close(new, official, rtol=1e-4, atol=1e-4)
