import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from scripts.tp_vjepa21.dataset import SensoryBank, publish
from scripts.tp_vjepa21.history import histories
from scripts.tp_vjepa21.loss import objective
from scripts.tp_vjepa21.masking import context_weights, masks
from scripts.tp_vjepa21.model import FINGERS, JEPA, MOMENTUM, gather, positions
from scripts.tp_vjepa21.train import checkpoint, optimizer_for, read, resume, CONFIG

JOINTS = [f"{finger}_joint_{i}" for i in range(4) for finger in FINGERS]


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(90)
        self.model = JEPA(JOINTS, torch.zeros(608), torch.ones(608)).eval()
        self.rng = np.random.default_rng(11)

    def test_mask_and_alignment(self):
        for steps in (8, 32, 64):
            for visible, hidden in masks(self.rng, 12, steps, "cpu"):
                ids = torch.arange(steps * 10).expand(len(visible), -1)
                self.assertTrue(torch.equal(torch.cat((visible, hidden), 1).sort().values, ids))
                self.assertTrue(0.7 <= hidden.shape[1] / ids.shape[1] <= 0.9)
                for partition in (visible, hidden):
                    group = partition % 20
                    self.assertTrue((group < 16).any(1).all() and (group >= 16).any(1).all())
                    self.assertTrue(torch.equal(group[:, :group.shape[1] // (steps // 2)],
                                                group[:, -group.shape[1] // (steps // 2):]))
                for idx in (visible, hidden):
                    time, finger, station = positions(idx)
                    token = time * 20 + torch.where(station == 0, 16 + finger, finger * 4 + station - 1)
                    torch.testing.assert_close(idx, token)
        x = torch.randn(2, 8, 608)
        fixed = masks(self.rng, 2, 8, "cpu")
        target, valid, _ = self.model(x, fixed)
        exact = [(None, gather(target, m), gather(target, c)) for c, m in fixed]
        loss, _ = objective(target, valid, exact, fixed, .5)
        self.assertEqual(loss.item(), 0.)
        self.assertGreater(objective(target, valid, [(x, y.roll(1, 1), z) for x, y, z in exact], fixed, .5)[0], 0.)
        weight = context_weights(torch.tensor([[0, 2, 4, 20]]), torch.tensor([[1]]))
        torch.testing.assert_close(weight, torch.tensor([[1., 1., 5 ** -.5, 2 ** -.25]]))

    def test_tubelet_order_and_sensor_isolation(self):
        encoder = self.model.online
        with torch.no_grad():
            for layer in (encoder.tactile, encoder.proprio):
                layer.weight.zero_()
                layer.weight[:layer.in_features].copy_(torch.eye(layer.in_features))
                layer.bias.zero_()
            encoder.modality.zero_()
        sensor = torch.arange(4 * 608).reshape(1, 4, 608)
        tokens, _ = encoder.tokenize(sensor)
        torch.testing.assert_close(tokens[0, 0, :72], sensor[0, :2, :36].flatten().float())
        joint = [2, 6, 10, 14, 18, 22, 26, 30]
        torch.testing.assert_close(tokens[0, 18, :16], sensor[0, :2, [576 + i for i in joint]].flatten().float())
        torch.testing.assert_close(tokens[0, 35, :72], sensor[0, 2:, 540:576].flatten().float())

    def test_masked_raw_value_invariance(self):
        x = torch.randn(2, 8, 608)
        for family, (visible, hidden) in enumerate(masks(self.rng, len(x), 8, "cpu")):
            changed = x.clone()
            for batch, row in enumerate(hidden):
                for tube, group in zip((row // 20).tolist(), (row % 20).tolist()):
                    frame = slice(tube * 2, tube * 2 + 2)
                    if group < 16:
                        changed[batch, frame, group * 36:(group + 1) * 36] = torch.randn(2, 36)
                    else:
                        finger = group - 16
                        channels = [576 + finger + 4 * i for i in range(8)]
                        changed[batch, frame, channels] = torch.randn(2, 8)
            before = self.model.online(x, ids=visible)
            after = self.model.online(changed, ids=visible)
            torch.testing.assert_close(before, after, rtol=0, atol=0)
            for a, b in zip(self.model.predictor(before, visible, hidden, family),
                            self.model.predictor(after, visible, hidden, family)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertGreater((self.model.target(x) - self.model.target(changed)).abs().max(), .01)

    def test_causality_and_padding(self):
        source = self.rng.normal(size=(23, 608)).astype("float32")
        endpoints = [0, 1, 2, 9]
        samples, valid = histories(source, 0, endpoints, 8)
        source[10:] *= -130
        other, other_valid = histories(source, 0, endpoints, 8)
        other[~other_valid] = np.nan
        encoding = self.model.online(torch.from_numpy(samples), torch.from_numpy(valid))
        check = self.model.online(torch.from_numpy(other), torch.from_numpy(other_valid))
        torch.testing.assert_close(encoding, check, rtol=0, atol=0)
        self.assertTrue(torch.equal(encoding[0, :-20], torch.zeros_like(encoding[0, :-20])))
        self.assertTrue(torch.isfinite(encoding).all())
        self.assertTrue(np.array_equal(samples[:, -1], source[endpoints]))
        target, token_valid, outputs = self.model(torch.from_numpy(samples), masks(self.rng, 4, 8, "cpu"), torch.from_numpy(valid))
        self.assertTrue(torch.isfinite(target).all())
        self.assertEqual(list(token_valid.sum(1).numpy()), [20, 20, 40, 80])

    def test_label_isolation_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            np.save(root / "sensory.npy", self.rng.normal(size=(28, 608)).astype("float32"))
            publish(root / "index.json", {"train": [{"offset": 0, "frames": 12}, {"offset": 12, "frames": 16}]})
            np.save(root / "object_state.npy", self.rng.normal(size=(28, 7)))
            cfg = read(CONFIG)
            opt = optimizer_for(self.model, cfg)
            path = root / "state.pt"
            checkpoint(path, self.model, opt, cfg, {"joints": JOINTS}, "mock", 0)
            fixed = masks(self.rng, 2, 8, "cpu")

            def step():
                x = torch.from_numpy(SensoryBank(root, "train", 8).sample(9, 0, 2))
                target, valid, outputs = self.model(x, fixed)
                loss, _ = objective(target, valid, outputs, fixed, .5)
                opt.zero_grad()
                loss.backward()
                self.assertTrue(all(p.grad is None for p in self.model.target.parameters()))
                for module in (self.model.online, self.model.predictor):
                    self.assertTrue(any(torch.count_nonzero(p.grad) for p in module.parameters() if p.grad is not None))
                before = [p.detach().clone() for p in self.model.target.parameters()]
                opt.step()
                self.model.update_target()
                for old, target, online in zip(before, self.model.target.parameters(), self.model.online.parameters()):
                    torch.testing.assert_close(target, torch.lerp(old, online.detach(), 1 - MOMENTUM), rtol=0, atol=0)
                return loss.detach(), {k: v.clone() for k, v in self.model.state_dict().items()}

            before, weights = step()
            (root / "object_state.npy").unlink()
            self.assertEqual(resume(path, self.model, opt, cfg, "mock"), 0)
            after, changed = step()
            torch.testing.assert_close(before, after, rtol=0, atol=0)
            for k in weights:
                torch.testing.assert_close(weights[k], changed[k], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
