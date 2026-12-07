"""Dense V-JEPA 2.1 encoder and predictor with anatomical tubelets."""
# Derived from Meta Platforms, Inc., V-JEPA 2.1 (MIT). See LICENSE.
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

FINGERS = ("index", "middle", "ring", "thumb")
GROUPS = 20
DEPTHS = (2, 4, 6, 8)
WIDTH = 192
MOMENTUM = .99925


def layout(joints):
    """Resolve the recorded articulation order from joint names."""
    finger_joints = [[i for i, name in enumerate(joints) if name.startswith(finger + "_")]
                     for finger in FINGERS]
    if any(len(ids) != 4 for ids in finger_joints) or len(joints) != 16:
        raise ValueError(f"Incompatible articulation order: {joints}")
    return finger_joints


def positions(ids):
    group = ids % GROUPS
    finger = torch.where(group < 16, group // 4, group - 16)
    station = torch.where(group < 16, group % 4 + 1, 0)
    return ids // GROUPS, finger, station


def gather(x, ids):
    index = ids.reshape(*ids.shape, *([1] * (x.ndim - 2)))
    return x.gather(1, index.expand(*ids.shape, *x.shape[2:]))


def expand_groups(groups, time):
    order = torch.arange(time, device=groups.device) * GROUPS
    return (order[None, :, None] + groups[:, None, :]).flatten(1)


def rotary(ids, dtype):
    # Upstream rotates three 10-channel axis groups and preserves the last two.
    frequency = 10000 ** (-torch.arange(5, device=ids.device).float() / 5)
    angle = torch.stack(positions(ids), dim=-1).float()[..., None] * frequency
    return angle.cos().to(dtype)[:, None], angle.sin().to(dtype)[:, None]


def rotate(x, factors):
    cosine, sine = factors
    rotated = x[..., :30].reshape(*x.shape[:-1], 3, 5, 2)
    first, second = rotated.unbind(dim=-1)
    result = torch.stack((first * cosine - second * sine, second * cosine + first * sine), dim=-1)
    return torch.cat((result.flatten(-3), x[..., 30:]), dim=-1)


class Block(nn.Module):
    """Upstream pre-norm residual block and Q/K rotary SDPA."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, factors, attention_mask):
        q, k, v = self.qkv(self.norm1(x)).unflatten(-1, (3, self.heads, 32)).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(rotate(q, factors), rotate(k, factors), v,
                                                  attn_mask=attention_mask)
        x = x + self.projection(attended.transpose(1, 2).flatten(2))
        return x + self.mlp(self.norm2(x))


def initialize(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=.02)
        nn.init.zeros_(module.bias)


def rescale(blocks):
    with torch.no_grad():
        for depth, block in enumerate(blocks, 1):
            block.projection.weight.div_(math.sqrt(2 * depth))
            block.mlp[-1].weight.div_(math.sqrt(2 * depth))


class Encoder(nn.Module):
    def __init__(self, joints, mean, std):
        super().__init__()
        self.register_buffer("joint_index", torch.tensor(layout(joints)))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.tactile = nn.Linear(72, WIDTH)
        self.proprio = nn.Linear(16, WIDTH)
        self.modality = nn.Parameter(torch.empty(2, WIDTH))
        self.blocks = nn.ModuleList(Block(WIDTH, 6) for _ in range(8))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH, eps=1e-6) for _ in DEPTHS)
        self.apply(initialize)
        nn.init.normal_(self.modality, std=1e-6)
        rescale(self.blocks)

    def tokenize(self, sensory, valid=None):
        batch, steps, channels = sensory.shape
        if steps % 2 or channels != 608:
            raise ValueError("Expected an even number of observations with 608 sensory channels")
        x = (sensory.float() - self.mean) / self.std
        if valid is not None:
            x = x.masked_fill(~valid[..., None], 0)
        tactile = x[..., :576].reshape(batch, steps // 2, 2, 16, 36).transpose(2, 3).flatten(-2)
        proprio = torch.cat((x[..., 576:592][..., self.joint_index], x[..., 592:][..., self.joint_index]), -1)
        proprio = proprio.reshape(batch, steps // 2, 2, 4, 8).transpose(2, 3).flatten(-2)
        tactile = self.tactile(tactile)
        proprio = self.proprio(proprio)
        tokens = torch.cat((tactile + self.modality[0].to(tactile),
                            proprio + self.modality[1].to(proprio)), dim=2).flatten(1, 2)
        token_valid = None if valid is None else valid.reshape(batch, -1, 2).any(-1).repeat_interleave(GROUPS, 1)
        return tokens, token_valid

    def encode(self, tokens, ids, valid=None):
        x = gather(tokens, ids)
        factors = rotary(ids, x.dtype)
        attention_mask = None if valid is None else gather(valid, ids)[:, None, None, :]
        features = []
        for depth, block in enumerate(self.blocks, 1):
            x = block(x, factors, attention_mask)
            if depth in DEPTHS:
                features.append(self.norms[len(features)](x))
        features = torch.stack(features, dim=2)
        if attention_mask is not None:
            features = features.masked_fill(~attention_mask[:, 0, 0, :, None, None], 0)
        return features

    def forward(self, sensory, valid=None, ids=None):
        tokens, token_valid = self.tokenize(sensory, valid)
        if ids is None:
            ids = torch.arange(tokens.shape[1], device=tokens.device)[None].expand(len(tokens), -1)
        return self.encode(tokens, ids, token_valid)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(4 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 128))
        self.tokens = nn.Parameter(torch.zeros(2, 128))
        self.modality = nn.Parameter(torch.empty(2, 128))
        self.blocks = nn.ModuleList(Block(128, 4) for _ in range(4))
        self.norm = nn.LayerNorm(128, eps=1e-6)
        self.masked_projection = nn.Linear(128, 4 * WIDTH)
        self.visible_projection = nn.Linear(128, 4 * WIDTH)
        self.apply(initialize)
        nn.init.normal_(self.modality, std=1e-6)
        rescale(self.blocks)

    def forward(self, features, visible, masked, family, valid=None):
        context = self.fusion(features.flatten(2))
        missing = self.tokens[family].to(context).expand(len(context), masked.shape[1], -1)
        ids = torch.cat((visible, masked), dim=1)
        # Attention is permutation-equivariant with explicit RoPE IDs. A
        # visible-then-masked layout avoids upstream's sort and inverse sort.
        x = torch.cat((context, missing), dim=1)
        x = x + self.modality[(ids % GROUPS >= 16).long()].to(x)
        factors = rotary(ids, x.dtype)
        attention_mask = None if valid is None else gather(valid, ids)[:, None, None, :]
        for block in self.blocks:
            x = block(x, factors, attention_mask)
        x = self.norm(x)
        left, right = x.split((visible.shape[1], masked.shape[1]), dim=1)
        return self.masked_projection(right).unflatten(-1, (4, WIDTH)), self.visible_projection(left).unflatten(-1, (4, WIDTH))


class JEPA(nn.Module):
    def __init__(self, joints, mean, std):
        super().__init__()
        self.online = Encoder(joints, mean, std)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.predictor = Predictor()

    @torch.no_grad()
    def update_target(self):
        torch._foreach_lerp_(list(self.target.parameters()), list(self.online.parameters()), 1 - MOMENTUM)

    def forward(self, sensory, masks, valid=None):
        with torch.no_grad():
            target = F.layer_norm(self.target(sensory, valid).float(), (WIDTH,))
        tokens, token_valid = self.online.tokenize(sensory, valid)
        outputs = []
        for family, (visible, masked) in enumerate(masks):
            features = self.online.encode(tokens, visible, token_valid)
            predictions = self.predictor(features, visible, masked, family, token_valid)
            outputs.append((features, *predictions))
        return target, token_valid, outputs
