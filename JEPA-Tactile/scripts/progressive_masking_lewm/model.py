"""Reset-conditioned sensory encoder and causal latent dynamics for PM-LeWM."""
import torch
from torch import nn
from torch.nn import functional as F

from jepa_tactile.reorientation.lewm import network, sigreg
from scripts.active_tactile_stage1.model import Teacher, WEIGHTS, objective

CONTEXT = 8
SENSORY = ("f6", "joint_pos", "joint_vel", "previous")


class Encoder(Teacher):
    def __init__(self, stats):
        super().__init__(stats, reconstruct=False)
        self.missing = nn.Parameter(torch.zeros(2, 128))
        self.mask = nn.Sequential(nn.Linear(10, 32), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(480, 256), nn.LayerNorm(256), nn.SiLU())
        self.condition = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU())
        self.register_buffer("pixels", torch.arange(128), persistent=False)

    def features(self, tactile, position, velocity, previous, rgb=None, visible=None, boxes=None):
        shape = tactile.shape[:-1]
        visual = self.missing.expand(*shape, 2, 128)
        if visible is None:
            visible = torch.zeros((*shape, 2), device=tactile.device, dtype=torch.bool)
        if boxes is None:
            boxes = tactile.new_zeros((*shape, 2, 4))
        if rgb is not None:
            pixels = rgb.flatten(0, rgb.ndim - 4)
            if pixels.ndim == 5:
                pixels = pixels.flatten(0, 1)
            flat = visible.flatten()
            ids = flat.nonzero().flatten()
            if ids.numel():
                selected = pixels.index_select(0, ids)
                selected = self.norm("rgb", selected.float() / 255)
                bounds = boxes.reshape(-1, 4)[ids]
                y0, x0, y1, x1 = bounds.unbind(-1)
                yy, xx = self.pixels[None, :, None], self.pixels[None, None, :]
                hidden = ((yy >= y0[:, None, None]) & (yy < y1[:, None, None]) &
                          (xx >= x0[:, None, None]) & (xx < x1[:, None, None]))
                selected = selected.masked_fill(hidden[..., None], 0)
                selected = selected.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.fast_visual):
                    embeddings = self.visual(selected)
                visual = visual.reshape(-1, 128).index_copy(0, ids, embeddings.float()).reshape(*shape, 2, 128)
        mask = self.mask(torch.cat((visible.float(), (boxes / 128).flatten(-2)), -1))
        touch = self.touch(self.norm("f6", tactile.float()))
        hand = self.proprio(torch.cat((self.norm("joint_pos", position.float()),
                                      self.norm("joint_vel", velocity.float()),
                                      self.norm("previous", previous.float())), -1))
        return self.fuse(torch.cat((visual.flatten(-2), touch, hand, mask), -1))

    def sequence(self, features, reference, hidden):
        inputs = self.condition(torch.cat((features, reference[:, None].expand_as(features)), -1))
        states, hidden = self.gru(inputs, hidden)
        return self.project(states), hidden

    def step(self, features, reset, reference, hidden):
        reference = torch.where(reset[:, None], features, reference)
        hidden = torch.where(reset[None, :, None], 0, hidden)
        latent, hidden = self.sequence(features[:, None], reference, hidden)
        return latent[:, 0], reference, hidden

    def predictions(self, z, reset=None):
        result = super().predictions(z)
        if reset is not None:
            identity = torch.eye(3, device=z.device)
            result["accum"] = torch.where(reset[..., None, None], identity, result["accum"])
        return result


class WorldModel(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.encoder = Encoder(stats)
        # Reuse the validated LeWM residual MLP, without its privileged pose inputs.
        self.predictor = network(CONTEXT * (128 + 16 + 1), 128)
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)

    def predict(self, z, action, valid):
        tokens = torch.cat((z, action.float(), valid[..., None].float()), -1)
        tokens = tokens * valid[..., None]
        windows = F.pad(tokens, (0, 0, CONTEXT - 1, 0)).unfold(-2, CONTEXT, 1)
        return z + self.predictor(windows.transpose(-1, -2).flatten(-2))

    def rollout(self, z, prior_actions, valid, actions):
        values = []
        for command in actions.unbind(-2):
            aligned = torch.cat((prior_actions, command[..., None, :]), -2)
            next_z = self.predict(z[..., -CONTEXT:, :], aligned[..., -CONTEXT:, :],
                                  valid[..., -CONTEXT:])[..., -1, :]
            values.append(next_z)
            z = torch.cat((z, next_z[..., None, :]), -2)[..., -CONTEXT:, :]
            prior_actions = aligned[..., -(CONTEXT - 1):, :]
            valid = torch.cat((valid, torch.ones_like(valid[..., :1])), -1)[..., -CONTEXT:]
        return torch.stack(values, -2)

    def losses(self, z, target, prediction, batch, keep, align):
        physical, _ = objective(self.encoder, z, batch, exact_reset=True)
        result = dict(physical)
        result["physical"] = sum(WEIGHTS[k] * v for k, v in physical.items())
        error = (prediction - target).square().mean(-1)
        result["dynamics"] = (error * keep).sum() / keep.sum().clamp_min(1)
        result["sigreg"] = sigreg(z[batch["valid"]].float())
        if align is not None:
            result["alignment"] = F.mse_loss(z[batch["valid"]], align[batch["valid"]])
        return result


def policy_features(encoder, latent, position, velocity, previous, goal, remaining):
    return torch.cat((latent, encoder.norm("joint_pos", position.float()),
                      encoder.norm("joint_vel", velocity.float()), previous.float(), goal,
                      remaining[:, None]), -1)
