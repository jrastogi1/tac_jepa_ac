"""Tactile adaptation of LeWorldModel (Maes et al.), with one token per force frame."""
import torch
from torch import nn
from torch.nn import functional as F


class ActionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def forward(self, x, action, mask):
        shift, scale, gate, shift2, scale2, gate2 = self.condition(action).chunk(6, -1)
        query = self.norm(x) * (1 + scale) + shift
        x = x + gate * self.attn(query, query, query, attn_mask=mask, need_weights=False)[0]
        return x + gate2 * self.mlp(self.norm(x) * (1 + scale2) + shift2)


class TactileLeWM(nn.Module):
    context = 3
    latent = 64

    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(48))
        self.register_buffer('scale', torch.ones(48))
        self.encoder = nn.Sequential(nn.Linear(48, 192), nn.LayerNorm(192), nn.GELU(),
                                     nn.Linear(192, 192), nn.GELU(), nn.Linear(192, self.latent))
        self.action = nn.Sequential(nn.Linear(4, 128), nn.SiLU(), nn.Linear(128, 128))
        self.input = nn.Linear(self.latent, 128)
        self.position = nn.Parameter(torch.randn(self.context, 128) * .02)
        self.blocks = nn.ModuleList([ActionBlock(128) for _ in range(3)])
        self.output = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, self.latent))
        self.register_buffer('causal', torch.ones(self.context, self.context, dtype=torch.bool).triu(1))

    @staticmethod
    def transform(force):
        x = force.flatten(-2)
        return x.sign() * x.abs().log1p()

    def encode(self, force):
        return self.encoder((self.transform(force) - self.center) / self.scale)

    def predict(self, z, actions):
        length = z.shape[-2]
        tokens = self.input(z) + self.position[:length]
        condition = self.action(actions)
        for block in self.blocks:
            tokens = block(tokens, condition, self.causal[:length, :length])
        return self.output(tokens)


def sigreg(z, projections=1024):
    """Batch characteristic-function discrepancy, integrated separately per timestep."""
    directions = F.normalize(torch.randn(z.shape[-1], projections, device=z.device), dim=0)
    t = torch.linspace(0., 3., 17, device=z.device)
    gaussian = (-.5 * t.square()).exp()
    angle = (z @ directions).unsqueeze(-1) * t
    discrepancy = (angle.cos().mean(0) - gaussian).square() + angle.sin().mean(0).square()
    return (2 * z.shape[0] * torch.trapezoid(discrepancy * gaussian, t, dim=-1)).mean()
