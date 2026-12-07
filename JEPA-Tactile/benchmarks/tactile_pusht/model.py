"""Causal tactile/proprioceptive observations in Fast-LeWM's latent space."""

import torch
from torch import nn

from .planning import predict_prefixes


class MultimodalJEPA(nn.Module):
    def __init__(self, backbone, config, stats):
        super().__init__()
        self.backbone = backbone
        width, tactile_width = 128, 16
        self.history = config["history"]
        self.patch = config["patch_size"]
        self.image_size = config["image_size"]
        self.latent_dim = config["latent_dim"]
        self.tactile_encoder = nn.Sequential(
            nn.Conv1d(3, tactile_width, 5, padding=2, padding_mode="circular"),
            nn.GELU(), nn.Conv1d(tactile_width, tactile_width, 3, padding=1, padding_mode="circular"),
            nn.GELU(), nn.Flatten(), nn.Linear(tactile_width * config["taxels"], 64),
        )
        self.proprio_encoder = nn.Sequential(nn.Linear(4, 32), nn.LayerNorm(32), nn.GELU())
        self.token = nn.Linear(64 + 32 + 2 + 2, width)
        self.temporal_position = nn.Parameter(torch.zeros(self.history, width))
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 256, dropout=0.0, batch_first=True,
                                       norm_first=True, activation="gelu"),
            num_layers=2, enable_nested_tensor=False,
        )
        self.residual = nn.Sequential(nn.LayerNorm(width + 4), nn.Linear(width + 4, 192),
                                      nn.GELU(), nn.Linear(192, self.latent_dim))
        self.missing_visual = nn.Parameter(torch.zeros(self.latent_dim))
        self.residual_scale = nn.Parameter(torch.tensor(.01))
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("rgb_scale", torch.tensor([.229, .224, .225])[None, :, None, None])
        for key in ("tactile", "proprio"):
            self.register_buffer(f"{key}_mean", torch.tensor(stats[key]["mean"], dtype=torch.float32))
            self.register_buffer(f"{key}_scale", torch.tensor(stats[key]["scale"], dtype=torch.float32))

    def visual(self, pixels, spatial=0.0, generator=None):
        x = pixels.permute(0, 3, 1, 2).contiguous().float() / 255
        x = (x - self.rgb_mean) / self.rgb_scale
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = nn.functional.interpolate(x, (self.image_size, self.image_size),
                                          mode="bilinear", antialias=True, align_corners=False)
        if spatial:
            side = self.image_size // self.patch
            hidden = round(spatial * side * side)
            order = torch.rand((len(x), side * side), device=x.device, generator=generator)
            mask = order.argsort(dim=1).argsort(dim=1) < hidden
            mask = mask.reshape(-1, 1, side, side).repeat_interleave(self.patch, -1)
            mask = mask.repeat_interleave(self.patch, -2)
            x = x.masked_fill(mask, 0)
        return self.backbone.encode({"pixels": x[:, None]})["emb"][:, 0]

    def encode(self, observation, *, spatial=0.0, drop=0.0, generator=None,
               tactile=True, proprio=True, visual_only=False, visual_latent=None,
               return_visibility=False, normalized=False):
        if visual_only:
            return self.visual(observation["pixels"])
        valid = observation["valid"].bool()
        count, length = valid.shape
        missing = self.missing_visual.expand(count, -1)
        visible = torch.zeros(count, dtype=torch.bool, device=valid.device)
        if "pixels" in observation and drop < 1 and spatial < 1:
            visible = torch.rand(count, device=valid.device, generator=generator) >= drop if drop else ~visible
        visual = missing
        if visible.any():
            indices = visible.nonzero(as_tuple=True)[0]
            if visual_latent is not None:
                if drop or spatial:
                    raise ValueError("Cached full vision is incompatible with visual masks")
                embedded = visual_latent
            else:
                embedded = self.visual(observation["pixels"][indices], spatial, generator)
            visual = missing.index_copy(0, indices, embedded.to(missing.dtype))

        x = observation["tactile"]
        if not normalized:
            x = (x - self.tactile_mean) / self.tactile_scale
        contact_valid = observation["tactile_valid"].bool() & valid & tactile
        x = x.masked_fill(~contact_valid[..., None, None], 0)
        x = self.tactile_encoder(x.flatten(0, 1).transpose(1, 2)).reshape(count, length, -1)
        x = x.masked_fill(~contact_valid[..., None], 0)
        p = observation["proprio"]
        if not normalized:
            p = (p - self.proprio_mean) / self.proprio_scale
        proprio_valid = observation.get("proprio_valid", valid).bool() & valid & proprio
        p = self.proprio_encoder(p).masked_fill(~proprio_valid[..., None], 0)
        token = self.token(torch.cat((x, p, observation["past_action"], valid[..., None],
                                      contact_valid[..., None]), dim=-1))
        token = (token + self.temporal_position[-length:]).masked_fill(~valid[..., None], 0)
        causal = torch.ones((length, length), dtype=torch.bool, device=token.device).triu(1)
        context = self.temporal(token, mask=causal, is_causal=True)[:, -1]
        availability = torch.stack((
            visible.float(),
            visible.float() * (round(spatial * (self.image_size // self.patch) ** 2)
                               / (self.image_size // self.patch) ** 2),
            torch.full_like(visible, tactile).float(),
            torch.full_like(visible, proprio).float(),
        ), dim=-1)
        result = visual + self.residual_scale * self.residual(torch.cat((context, availability), -1))
        return (result, availability[:, :2]) if return_visibility else result

    def predict(self, latent, actions):
        return predict_prefixes(self.backbone, latent, actions)
