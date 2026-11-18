"""Local force-domain JEPA: masked taxel prediction and an EMA teacher.

Adapts the context/target/predictor objective of the pinned Tactile-JEPA source;
this is a new four-layer force encoder, not the released magnetic checkpoint.
"""
import copy
import json
import torch
from torch import nn
from torch.nn import functional as F
from .upstream import ROOT


def transformer(dim, heads, depth):
    layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.,
        activation='gelu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class ForceEncoder(nn.Module):
    output_dim = 192
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        d = architecture['dim']
        self.output_dim = d
        self.scale = architecture['force_scale']
        self.register_buffer('mean', torch.zeros(1, 1, 1, 3))
        self.register_buffer('std', torch.ones(1, 1, 1, 3))
        self.embed = nn.Linear(30, d)
        self.position = nn.Parameter(torch.randn(1, 368, d) * .02)
        self.blocks = transformer(d, architecture['heads'], architecture['depth'])
        self.norm = nn.LayerNorm(d)

    def transform_force(self, history):
        return torch.sign(history) * torch.log1p(history.abs() / self.scale)

    def forward(self, history, indices=None):
        if history.shape[1:] != (10, 368, 3) or not torch.isfinite(history).all():
            raise ValueError('Expected finite force histories [B,10,368,3]')
        x = (self.transform_force(history) - self.mean) / self.std
        x = self.embed(x.transpose(1, 2).flatten(2)) + self.position
        # Remove targets BEFORE attention; their input forces cannot leak.
        if indices is not None:
            x = x[:, indices]
        return self.norm(self.blocks(x))


class ForceJEPA(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.context = ForceEncoder(architecture)
        self.teacher = copy.deepcopy(self.context).eval().requires_grad_(False)
        d = architecture['dim']
        self.predictor = transformer(d, architecture['heads'], architecture['predictor_depth'])
        self.mask = nn.Parameter(torch.zeros(1, 1, d))
        self.pred_position = nn.Parameter(torch.randn(1, 368, d) * .02)
        self.pred_norm = nn.LayerNorm(d)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def predict(self, history, context, targets):
        visible = self.context(history, context) + self.pred_position[:, context]
        hidden = self.mask.expand(len(history), len(targets), -1) + self.pred_position[:, targets]
        return self.pred_norm(self.predictor(torch.cat([visible, hidden], dim=1))[:, -len(targets):])

    def loss(self, history, context, targets):
        with torch.no_grad():
            target = self.teacher(history)[:, targets]
        return F.mse_loss(self.predict(history, context, targets), target)

    @torch.no_grad()
    def update_teacher(self, momentum):
        for teacher, student in zip(self.teacher.parameters(), self.context.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1 - momentum)
        for teacher, student in zip(self.teacher.buffers(), self.context.buffers()):
            teacher.copy_(student)


class GeometryMasks:
    """Two local within-patch regions and two global stratified taxel sets."""
    def __init__(self, seed):
        import numpy as np
        self.rng = np.random.default_rng(seed)
        self.patches = json.loads((ROOT / 'configs/xela-layout.json').read_text())['patches']

    def sample(self, device):
        import numpy as np
        selected = []
        for _ in range(2):
            patch = self.patches[int(self.rng.integers(len(self.patches)))]
            positions = np.asarray(patch['positions_body_m'])
            center = positions[int(self.rng.integers(len(positions)))]
            selected.extend((patch['start'] + np.argsort(((positions - center) ** 2).sum(-1))[:12]).tolist())
        for _ in range(2):
            for patch in self.patches:
                selected.extend(self.rng.choice(np.arange(patch['start'], patch['stop']), 2, replace=False).tolist())
        targets = np.unique(selected)
        context = np.setdiff1d(np.arange(368), targets)
        assert len(context) and not np.intersect1d(context, targets).size
        return torch.as_tensor(context, device=device), torch.as_tensor(targets, device=device)


class FrozenForceJEPA(nn.Module):
    output_dim = 192
    def __init__(self, path):
        super().__init__()
        from pathlib import Path
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if checkpoint['format'] != 'force-jepa-v1' or checkpoint['domain'] != 'force':
            raise ValueError('Not a force JEPA checkpoint')
        self.encoder = ForceEncoder(checkpoint['architecture'])
        self.encoder.load_state_dict(checkpoint['teacher'], strict=True)
        if self.encoder.output_dim != 192:
            raise ValueError('Pipeline observable signature requires 192-dimensional tactile tokens')
        self.encoder.eval().requires_grad_(False)
        self.checkpoint_training = checkpoint['training_provenance']

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, history, domain='force'):
        if domain != 'force':
            raise ValueError('Force JEPA accepts simulated forces only')
        with torch.no_grad():
            return self.encoder(history)
