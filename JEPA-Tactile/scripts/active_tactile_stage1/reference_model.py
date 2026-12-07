"""Reference-conditioned causal teachers and same-time masked feature prediction."""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import Teacher, WEIGHTS, objective
from stage1_paths import MODALITIES

# F6 is link-major: 16 links, each carrying nine local four-channel taxels.
LINKS = 16
PREDICTIVE = dict(jepa_state=1., jepa_visual_mask=.5, jepa_visual_visible=.125, jepa_touch=.5)
CONDITIONS = ("clean", "spatial", "single_camera", "visual_dropout", "tactile_dropout", "exteroceptive_dropout")


def masks(valid, reset, rng, condition=None):
    """Generate independent bounded masks per chunk with an independent RNG."""
    lanes, steps = valid.shape
    visual = np.zeros((lanes, steps, 2, 4, 4), dtype=bool)
    tactile = np.zeros((lanes, steps, LINKS), dtype=bool)
    if condition != "clean":
        mode = condition or rng.choice(("spatial", "temporal", "cross"), p=(.4, .3, .3))
        for lane in range(lanes):
            n = int(valid[lane].sum())
            if not n:
                continue
            views = rng.permutation(2)[:int(rng.integers(1, 3))]
            links = rng.choice(LINKS, 4, replace=False)
            if mode == "single_camera":
                visual[lane, :n, views[0]] = True
                continue
            if mode == "spatial":
                row, col = rng.integers(0, 3), rng.integers(0, 2)
                visual[lane, :n, views, row:row+2, col:col+3] = True
                continue
            spans = np.zeros(n, dtype=bool)
            coverage = .3 if mode in ("cross", "tactile_dropout") else .25
            # Place separated 2/4/8-decision spans in a shuffled set of starts.
            for start in rng.permutation(n):
                if spans.sum() >= max(1, round(n*coverage)):
                    break
                size = int(rng.choice((2, 4, 8)))
                end = min(n, start+size)
                if not spans[max(0, start-1):min(n, end+1)].any():
                    spans[start:end] = True
            span_indices = np.flatnonzero(spans)
            if mode == "cross":
                visual[lane, span_indices, views[0]] = True
            elif mode != "tactile_dropout":
                visual[lane, span_indices] = True
            if (mode in ("cross", "tactile_dropout", "exteroceptive_dropout")
                    or (mode == "temporal" and rng.random() < .5)):
                tactile[lane][np.ix_(span_indices, links)] = True
    valid_context = valid & ~reset
    return visual & valid_context[..., None, None, None], tactile & valid_context[..., None]


def mask_tensors(valid, reset, rng, device, condition=None):
    return tuple(torch.as_tensor(x, device=device) for x in masks(valid, reset, rng, condition))


class Encoder(nn.Module):
    def __init__(self, original):
        super().__init__()
        for name in ("visual", "touch", "proprio", "fuse", "gru", "project"):
            setattr(self, name, getattr(original, name))
        for name in MODALITIES:
            for stat in ("mean", "std"):
                key = f"{name}_{stat}"
                self.register_buffer(key, getattr(original, key).clone())
        self.reference = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU())
        self.fast = False

    def norm(self, key, x):
        return (x-getattr(self, key+"_mean"))/getattr(self, key+"_std")

    def initialize_reference(self, observations):
        fused, _, _ = self.features(observations)
        return fused[:, 0]

    def features(self, observations, visual_mask=None, touch_mask=None):
        rgb = self.norm("rgb", observations["rgb"].float()/255.)
        if visual_mask is not None:
            pixels = visual_mask.repeat_interleave(32, -2).repeat_interleave(32, -1)
            rgb = rgb.masked_fill(pixels[..., None], 0)
        n, t = rgb.shape[:2]
        views = rgb.reshape(-1, 128, 128, 3).permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.fast):
            grid = self.visual[:13](views)
            global_views = self.visual[13:](grid).reshape(n, t, 256)
        touch = self.norm("f6", observations["f6"].float())
        if touch_mask is not None:
            touch = touch.unflatten(-1, (LINKS, 36)).masked_fill(touch_mask[..., None], 0).flatten(-2)
        tactile = self.touch(touch)
        hand = self.proprio(torch.cat([self.norm(k, observations[k].float()) for k in MODALITIES[2:]], -1))
        fused = self.fuse(torch.cat((global_views, tactile, hand), -1))
        tokens = grid.flatten(2).transpose(1, 2).reshape(n, t, 32, 128)
        return fused, tokens, tactile

    def encode(self, observations, reference, hidden, visual_mask=None, touch_mask=None):
        current, tokens, tactile = self.features(observations, visual_mask, touch_mask)
        inputs = self.reference(torch.cat((current, reference[:, None].expand_as(current)), -1))
        recurrent, hidden = self.gru(inputs, hidden.transpose(0, 1).contiguous())
        return self.project(recurrent), hidden.transpose(0, 1).contiguous(), tokens, tactile


def predictor(width):
    return nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.SiLU(),
                         nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 128))


def normalize(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


def feature_error(prediction, target):
    return (normalize(prediction)-normalize(target)).abs().mean(-1)


def total(error, keep):
    return torch.stack(((error*keep).sum(), keep.sum()))[None]


class ReferenceTeacher(Teacher):
    def __init__(self, stats, predictive=False):
        super().__init__(stats, reconstruct=False)
        self.online = Encoder(self)
        for name in ("visual", "touch", "proprio", "fuse", "gru", "project"):
            delattr(self, name)
        self.predictive = predictive
        if predictive:
            self.target = deepcopy(self.online).requires_grad_(False).eval()
            self.shared_predictor = predictor(128+32+LINKS)
            self.tactile_predictor = predictor(128+LINKS)
            self.visual_predictor = predictor(128+3*16)
            self.camera = nn.Embedding(2, 16)
            self.position = nn.Embedding(16, 16)
            self.visibility = nn.Embedding(2, 16)

    def optimize(self):
        self.online.fast = True
        self.online.visual.to(memory_format=torch.channels_last)
        if self.predictive:
            self.target.fast = True
            self.target.visual.to(memory_format=torch.channels_last)

    def initialize_reference(self, observations):
        return self.online.initialize_reference(observations)

    def encode(self, observations, reference, hidden, visual_mask=None, touch_mask=None):
        return self.online.encode(observations, reference, hidden, visual_mask, touch_mask)[:2]

    def predict_physical_state(self, latent, reset):
        pred = self.predictions(latent)
        identity = torch.eye(3, device=latent.device)
        pred["accum"] = torch.where(reset[..., None, None], identity, pred["accum"])
        return pred

    @torch.no_grad()
    def update_target(self, coefficient):
        for target, online in zip(self.target.parameters(), self.online.parameters()):
            target.lerp_(online, 1-coefficient)

    def predict_features(self, context, visual_mask, touch_mask):
        flat_mask = visual_mask.flatten(-3)
        shared = self.shared_predictor(torch.cat((context, flat_mask, touch_mask), -1))
        touch = self.tactile_predictor(torch.cat((context, touch_mask), -1))
        ids = torch.arange(32, device=context.device)
        shape = (*context.shape[:2], 32, 16)
        dense = self.visual_predictor(torch.cat((context.unsqueeze(-2).expand(-1, -1, 32, -1),
            self.camera(ids//16).expand(shape), self.position(ids%16).expand(shape),
            self.visibility(flat_mask.long())), -1))
        return shared, dense, touch

    def forward(self, batch, reference_raw, hidden, visual_mask, touch_mask):
        observations = {key:batch[key] for key in MODALITIES}
        reference = self.initialize_reference(reference_raw)
        clean, next_clean = self.encode(observations, reference, hidden["clean"])
        totals, _ = objective(self, clean, batch, return_totals=True, exact_reset=True)
        states = {"clean": next_clean.detach()}
        if self.predictive:
            masked, next_masked = self.encode(observations, reference, hidden["masked"], visual_mask, touch_mask)
            with torch.no_grad():
                target_ref = self.target.initialize_reference(reference_raw)
                target, next_target, tokens, tactile = self.target.encode(observations, target_ref, hidden["target"])
            shared, dense, touch = self.predict_features(masked, visual_mask, touch_mask)
            valid = batch["valid"] & ~batch["reset"]
            cells = visual_mask.flatten(-3)
            missing_touch = touch_mask.any(-1)
            totals.update(jepa_state=total(feature_error(shared, target), valid & (cells.any(-1) | missing_touch)),
                          jepa_visual_mask=total(feature_error(dense, tokens), valid[..., None] & cells),
                          jepa_visual_visible=total(feature_error(dense, tokens), valid[..., None] & ~cells),
                          jepa_touch=total(feature_error(touch, tactile), valid & missing_touch))
            states.update(masked=next_masked.detach(), target=next_target.detach())
        return totals, states


def reduce_losses(totals):
    losses = {}
    for name, parts in totals.items():
        numerator, denominator = parts.sum(0).unbind()
        losses[name] = numerator/denominator.clamp_min(1)
    return losses


def combined(losses, step):
    physical = sum(weight*losses[k] for k, weight in WEIGHTS.items() if k in losses)
    predictive = sum(weight*losses[k] for k, weight in PREDICTIVE.items() if k in losses)
    return physical + min(1., step/1000)*predictive


def ema_coefficient(step, updates):
    return .996 + (.9995-.996)*(1-math.cos(math.pi*(step-1)/max(updates-1, 1)))/2


def load_reference(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    teacher = ReferenceTeacher(checkpoint["stats"]).to(device)
    teacher.load_state_dict({k:v for k,v in checkpoint["model"].items() if k in teacher.state_dict()})
    return teacher.eval().requires_grad_(False)
