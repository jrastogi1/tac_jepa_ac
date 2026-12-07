"""Causal AP-JEPA teacher and separated physical readouts."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from scripts.active_perception_jepa.teacher import DIAG, INDICES, columns, cubic
from scripts.active_tactile_stage1.model import degrees, matrix, mlp, rotation, symmetry
from scripts.reorientation_diagnostics.position import PositionHead
from scripts.reorientation_diagnostics.sensor_rollout import SensorReadout

GROUPS = ("initial_geometry", "initial_position", "current_geometry", "accumulated",
          "incremental", "current_position")
COHORTS = ("expert", "exploratory", "active_rotation", "action_diverse")
ANGLES = (0, 2, 3, 4)
POSITIONS = (1, 5)
POSITION_MODES = ("original_geometry", "learned_position", "learned_correction", "residual_gated")
WIDTHS = (15, 3, 15, 6, 6, 3)
LATENTS = (24, 8, 24, 16, 16, 8)
# Position errors are represented in millimetres, all rotations in degrees.
LIMITS = (15, 5, 8, 25, 5, 5)
SENSOR_FIELDS = ("rgb", "f6", "joint_pos", "joint_vel", "previous", "palm_q", "palm_p")
PRIOR = DIAG / "absolute-diverse" / "best.pt"
POSITION_PRIOR = DIAG / "position" / "best.pt"


class Observation(NamedTuple):
    rgb: torch.Tensor
    f6: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    previous: torch.Tensor
    palm_q: torch.Tensor
    palm_p: torch.Tensor


class Tracker:
    def __init__(self, device, normals, batch, prior=PRIOR, state=None, stats=None, executor=None):
        self.solver = SensorReadout(device, prior, normals, batch, True, .008, encoder_state=state, encoder_stats=stats, executor=executor)
        self.reset = None
        self.previous = None
        self.residual = None
        self.tick = 0

    def close(self):
        self.solver.close()

    @torch.inference_mode()
    def measure(self, observation: Observation, active):
        image, touch, joints, velocities, command, palm_q, palm_p = observation
        q, p, _, _, residual = self.solver.measure(
            image, touch, torch.cat((joints, velocities, command), -1), active)
        r = rotation(q)
        palm = rotation(palm_q).transpose(-1, -2)
        position = (palm @ (p - palm_p).unsqueeze(-1)).squeeze(-1)
        if self.reset is None:
            self.reset = r
            self.previous = r
        geometric = palm @ r
        accumulated = r @ self.reset.transpose(-1, -2)
        incremental = r @ self.previous.transpose(-1, -2)
        physical = (cubic(geometric), position, columns(accumulated), columns(incremental))
        quality = torch.as_tensor([999 if x is None else x for x in residual], device=r.device)
        missing = quality == 999
        if self.residual is None:
            self.residual = quality
        touch_level = touch.float().flatten(1).abs().mean(1)
        motion = velocities.float().square().mean(-1).sqrt()
        lagged = self.residual
        sensor_quality = torch.stack((quality.clamp_max(.1), lagged.clamp_max(.1), missing.float(),
                                      touch_level.log1p(), motion.log1p(),
                                      (quality <= .008).float(),
                                      torch.full_like(quality, np.log1p(self.tick)),
                                      degrees(incremental, torch.eye(3, device=r.device)),
                                      degrees(accumulated, torch.eye(3, device=r.device))), -1)
        self.previous = r
        self.residual = quality
        self.tick += 1
        return dict(geom=geometric, acc=accumulated, inc=incremental, pos=position, q=q,
                    physical=physical, feature=self.solver.last_feature.float(), quality=sensor_quality)


def labels(frame):
    palm = rotation(frame["palm_q"]).transpose(-1, -2)
    return dict(geom=palm @ rotation(frame["world"]), acc=rotation(frame["accum"]),
                inc=rotation(frame["increment"]), pos=frame["position"].float())


class Position(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.learned = PositionHead(stats)
        self.correction = mlp(259, 128, 64, 3)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, feature, geometric):
        direct = self.learned(feature)
        offset = self.correction(torch.cat((feature, (geometric-self.learned.mean)/self.learned.std), -1))
        return torch.stack((geometric, direct, geometric + .01*offset), -2)


def modes(predictions, quality):
    disagreement = (predictions[..., 0, :] - predictions[..., 1, :]).norm(dim=-1)
    routed = torch.where((quality[..., 5].bool() & (disagreement < .008)).unsqueeze(-1),
                         predictions[..., 0, :], predictions[..., 1, :])
    return torch.cat((predictions, routed.unsqueeze(-2)), -2)


class PhysicalGroup(nn.Module):
    """Keep normalized source coordinates alongside learned features in each group."""
    def __init__(self, width, latent):
        super().__init__()
        self.encode = mlp(width, 48, latent-width)
        self.read = mlp(latent, 48, width)
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
        self.register_buffer("source_mean", torch.zeros(width))
        self.register_buffer("source_scale", torch.ones(width))
        self.register_buffer("latent_mean", torch.zeros(latent))
        self.register_buffer("latent_scale", torch.ones(latent))
        self.register_buffer("correction", torch.ones(()))

    def raw_latent(self, source):
        source = (source - self.source_mean) / self.source_scale
        return torch.cat((source, self.encode(source)), -1)

    def forward(self, source):
        return (self.raw_latent(source) - self.latent_mean) / self.latent_scale

    def decode(self, latent):
        latent = latent * self.latent_scale + self.latent_mean
        physical = latent[..., :len(self.source_mean)] + self.correction * self.read(latent)
        return physical * self.source_scale + self.source_mean


TENSOR_INDICES = [INDICES.index(tuple(sorted((i, j, k, l))))
                  for i in range(3) for j in range(3) for k in range(3) for l in range(3)]


def cube_axes(components):
    # Choose the contraction whose eigenvalues best separate the three cube axes.
    tensor = components[..., TENSOR_INDICES].unflatten(-1, (3, 3, 3, 3))
    probes = components.new_tensor([[1,2,4], [4,-1,2], [3,4,-1], [2,-4,3]]) / 5
    contractions = torch.einsum("...ijkl,pk,pl->...pij", tensor, probes, probes)
    eigenvalues, axes = torch.linalg.eigh(contractions)
    choice = eigenvalues.diff(dim=-1).amin(-1).argmax(-1)
    return axes.gather(-3, choice[..., None, None, None].expand(*choice.shape,1,3,3)).squeeze(-3)


def group_error(index, physical, truth):
    if index in POSITIONS:
        return (physical - truth).norm(dim=-1) * 1000
    if index in (0, 2):
        if physical.shape[-1] == 15:
            physical = cube_axes(physical)
        # Eigenvectors may form a left-handed frame. Cube axes are unsigned.
        sign = torch.where(torch.linalg.det(physical) < 0, -1., 1.)
        physical = torch.cat((physical[..., :, :2], physical[..., :, 2:] * sign[..., None, None]), -1)
        return degrees(physical, truth, symmetry().to(truth.device))
    return degrees(matrix(physical) if physical.shape[-1] == 6 else physical, truth)


def quality_inputs(quality, position_candidates, index):
    # The orientation confidence predictors are isolated from position estimates.
    if index in POSITIONS:
        diff = (position_candidates[..., 1:, :] - position_candidates[..., :1, :]).norm(dim=-1)
        return torch.cat((quality, diff), -1)
    return quality


class Reliability(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = mlp(width, 32, 16, 1)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("threshold", torch.tensor(1.01))

    def forward(self, features):
        probability = self.score(((features-self.mean)/self.scale).clamp(-10,10)).squeeze(-1).sigmoid()
        return probability, probability >= self.threshold


class FullTeacher(nn.Module):
    """Load once per process. Start a fresh synchronized tracker for each batch of resets."""
    def __init__(self, checkpoint, device="cuda"):
        super().__init__()
        bundle = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.bundle = bundle
        self.position = Position(bundle["stats"])
        self.position.load_state_dict(bundle["position"])
        self.embeddings = nn.ModuleList(PhysicalGroup(w,l) for w,l in zip(WIDTHS,LATENTS))
        self.embeddings.load_state_dict(bundle["embeddings"])
        self.calibration = nn.ModuleList(
            Reliability(bundle["calibration"][f"{i}.mean"].numel()) for i in range(len(GROUPS))
        )
        self.calibration.load_state_dict(bundle["calibration"])
        self.to(device).eval().requires_grad_(False)
        self.device = device

    def tracker(self, batch, executor=None):
        return Tracker(self.device, self.bundle["normals"].numpy(), batch,
                       prior=None, state=self.bundle["orientation"],
                       stats=self.bundle["stats"], executor=executor)

    @torch.inference_mode()
    def read(self, index, source, quality, candidates):
        latent = self.embeddings[index](source)
        physical = self.embeddings[index].decode(latent)
        confidence, accepted = self.calibration[index](quality_inputs(quality, candidates, index))
        return dict(latent=latent, physical=physical, confidence=confidence, accepted=accepted)

    @torch.inference_mode()
    def targets(self, tracker, observation: Observation, active):
        estimate = tracker.measure(observation, active)
        return self.targets_from_estimate(estimate, tracker.tick == 1)

    @torch.inference_mode()
    def targets_from_estimate(self, estimate, reset):
        geo, pos, accum, inc = estimate["physical"]
        quality = estimate["quality"]
        candidates = modes(self.position(estimate["feature"], pos), quality)
        position = candidates[..., self.bundle["position_mode"], :]
        initial_position = candidates[..., self.bundle["reset_position_mode"], :]
        inputs = (geo, initial_position, geo, accum, inc, position)
        return {GROUPS[i]: self.read(i, inputs[i], quality, candidates)
                for i in range(0 if reset else 2, 6)}
