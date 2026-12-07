"""Numerical and sensory-isolation checks run before the GPU pilot."""
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jepa_tactile.reorientation.lewm import sigreg
from scripts.active_tactile_stage1.model import degrees, matrix, rotation
from scripts.active_tactile_stage1.stage1_paths import atomic

from .masking import BLIND, FULL, masks
from .model import Encoder, WorldModel, policy_features
from .parallel import EpisodeEncoder, EvaluationFeatures, gpu_pair, training_encoder


class BlindRuntime(nn.Module):
    """A reset-aware sensory and actor step with an explicit recurrent state."""
    def __init__(self, encoder, actor):
        super().__init__()
        self.encoder = encoder
        self.actor = actor
        # The export contains only the modules used by this interface.
        del self.encoder.visual
        del self.encoder.heads

    def forward(self, tactile, position, velocity, previous, goal, remaining, reset, reference, hidden):
        e = self.encoder
        f = e.features(tactile, position, velocity, previous)
        z, reference, hidden = e.step(f, reset, reference, hidden)
        command = self.actor(policy_features(e, z, position, velocity, previous, goal, remaining))
        return command.clamp(-1, 1), reference, hidden


def example(device, n=2):
    def zeros(*shape):
        return torch.zeros(shape, device=device)
    goal = zeros(n, 6)
    goal[:, 0] = goal[:, 4] = 1.
    return (zeros(n, 576), zeros(n, 16), zeros(n, 16), zeros(n, 16), goal, zeros(n)+1,
            torch.ones(n, device=device, dtype=torch.bool), zeros(n, 256), zeros(1, n, 256))


def same(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def verify(path, device):
    norm = {key: dict(mean=[0.] * width, std=[1.] * width)
            for key, width in dict(rgb=3, f6=576, joint_pos=16, joint_vel=16,
                                   previous=16, position=3, angular=3, linear=3).items()}
    model = WorldModel(norm).to(device).eval()
    e = model.encoder
    if device == "cuda":
        e.optimize_training()
    x = example(device)
    sensors = x[:4]
    rgb = torch.randint(256, (2, 2, 128, 128, 3), device=device, dtype=torch.uint8)
    changed = 255-rgb
    available = torch.zeros(2, 2, device=device, dtype=torch.bool)
    blind = e.features(*sensors)
    for image in (rgb, changed):
        same(e.features(*sensors, image, available), blind)
    actor = nn.Sequential(nn.Linear(183, 256), nn.ELU(), nn.Linear(256, 16)).to(device)
    critic = nn.Linear(183, 1).to(device)
    target = copy.deepcopy(e).requires_grad_(False)
    for reset in (x[6], ~x[6]):
        latents = []
        for image in (rgb, changed):
            f = e.features(*sensors, image, available)
            latent, reference, hidden = e.step(f, reset, x[7], x[8])
            permitted = policy_features(e, latent, *sensors[1:], x[4], x[5])
            target.features(*sensors, image, ~available)
            latents.append((latent, reference, hidden, actor(permitted), critic(permitted),
                            *e.predictions(latent, reset).values()))
        for a, b in zip(*latents):
            same(a, b)
    z_reset, clean_ref, _ = e.step(blind, x[6], x[7]+19, x[8]+23)
    same(clean_ref, blind)
    same(z_reset, e.step(blind, x[6], x[7], x[8])[0])
    same(e.predictions(z_reset, x[6])["accum"], torch.eye(3, device=device).expand(2, 3, 3))
    box = torch.tensor([8, 16, 64, 96], device=device).expand(2, 2, 4)
    corrupted = rgb.clone()
    corrupted[:, :, 8:64, 16:96] = changed[:, :, 8:64, 16:96]
    same(e.features(*sensors, rgb, ~available, box), e.features(*sensors, corrupted, ~available, box))
    assert (masks(BLIND, 0, 600)[0] == 0).all()
    assert masks(FULL, 0, 600)[0].all()
    a, b, _ = masks((0., .4, .5, 8), 42, 600)
    assert a.any() and (~a).any() and b.any()
    np.testing.assert_array_equal(a[0::8], a[7::8])

    f = torch.randn(2, 12, 256, device=device)
    latents = e.sequence(f, f[:, 0], x[8])[0]
    later = f.clone()
    later[:, 6:] += 11
    same(latents[:, :6], e.sequence(later, later[:, 0], x[8])[0][:, :6])
    one, hidden = e.sequence(f[:, :7], f[:, 0], x[8])
    two, _ = e.sequence(f[:, 7:], f[:, 0], hidden)
    torch.testing.assert_close(torch.cat((one, two), 1), latents, atol=2e-6, rtol=2e-6)

    # Change a proposed command, keeping the preceding sensory inputs fixed.
    action = torch.randn(2, 12, 16, device=device)
    valid = torch.ones(2, 12, device=device, dtype=torch.bool)
    model.predictor[-1].weight.data.normal_(std=.02)
    proposed = action.clone()
    proposed[:, 7] += 4
    expected = model.predict(latents, action, valid)
    modified = model.predict(latents, proposed, valid)
    same(expected[:, :7], modified[:, :7])
    assert not torch.equal(expected[:, 7], modified[:, 7])
    open_loop = model.rollout(latents[:, :8], action[:, :7], valid[:, :8], action[:, 7:11])
    torch.testing.assert_close(open_loop[:, 0], expected[:, 7], atol=1e-6, rtol=1e-6)
    recursive = model.predict(torch.cat((latents[:, 1:8], open_loop[:, :1]), 1),
                              action[:, 1:9], valid[:, :8])
    torch.testing.assert_close(recursive[:, -1], open_loop[:, 1], atol=1e-6, rtol=1e-6)

    root = rotation(torch.tensor([.70710678, .70710678, 0, 0], device=device))
    delta = rotation(torch.tensor([0., 0, 1, 0], device=device))
    current = delta @ root
    torch.testing.assert_close(current @ root.T, delta, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(degrees(delta, torch.eye(3, device=device)), delta.new_tensor(180.))
    torch.testing.assert_close(matrix(root[:, :2].T.flatten()), root, atol=1e-6, rtol=1e-6)

    v = torch.randn(1024, 128, device=device, requires_grad=True)
    regularizer = sigreg(v)
    assert regularizer < sigreg(torch.zeros_like(v))
    regularizer.backward()
    assert torch.isfinite(v.grad).all() and v.grad.norm() > 0
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp) / "numerical.pt"
        torch.save(model.state_dict(), p)
        restored = WorldModel(norm).to(device)
        restored.load_state_dict(torch.load(p, weights_only=True))
        same(restored.predict(latents, action, valid), expected)
    if gpu_pair(e):
        frames = dict(f6=sensors[0][:, None], joint_pos=sensors[1][:, None],
                      joint_vel=sensors[2][:, None], previous=sensors[3][:, None],
                      rgb=rgb[:, None], visible=~available[:, None],
                      valid=torch.ones((2, 1), device=device, dtype=torch.bool), box=box[:, None])
        h = x[8].transpose(0, 1).contiguous()
        e.train()
        primary = EpisodeEncoder(e)
        split = training_encoder(e)
        zh, hh = primary(frames, frames, h)
        grad1, = torch.autograd.grad(zh.sum(), e.project.weight)
        z2, h2 = split(frames, frames, h)
        grad2, = torch.autograd.grad(z2.sum(), e.project.weight)
        for expected, actual in ((zh, z2), (hh, h2), (grad1, grad2)):
            torch.testing.assert_close(expected, actual, atol=3e-3, rtol=5e-3)
        assert torch.cuda.max_memory_allocated(1) > 0
        e.eval()
        validated = EvaluationFeatures(e)(*sensors, rgb, ~available, box)
        torch.testing.assert_close(validated, e.features(*sensors, rgb, ~available, box),
                                   atol=3e-3, rtol=5e-3)
    runtime = BlindRuntime(copy.deepcopy(e), actor)
    trace = torch.jit.trace(runtime, x)
    for out, reference in zip(trace(*example(device, 3)), runtime(*example(device, 3))):
        same(out, reference)
    atomic(path, dict(passed=True, device=device, gpu_count=torch.cuda.device_count() if device == "cuda" else 0, checks=["blind reset and recurrence", "actor and critic isolation",
                "frozen target isolation", "masked raw pixels", "mask schedule", "causal history",
                "previous and proposed action alignment", "recursive prediction", "SO(3) half-turn",
                "SIGReg gradients", "checkpoint restoration", "standalone blind inference"]))


if __name__ == "__main__":
    import sys
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else "cpu")
