"""Frozen, causal probe readouts and physical metrics."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from scripts.active_tactile_stage1.model import chord, degrees, rotation, symmetry
from jepa_tactile.tactile_gawm.model import matrix

HORIZONS = (1, 2, 4, 8, 16, 32)
ROTATIONS = ("geometry", "absolute", "reset_relative", *(f"relative_{n}" for n in HORIZONS))
VECTORS = ("position", "angular", "linear")
CONTACT = ("contact", "hand_contact", "contact_transition", "drop")
WIDTH = dict.fromkeys(ROTATIONS, 6) | dict.fromkeys(VECTORS, 3) | dict(contact=4, hand_contact=1,
                                                                        contact_transition=4, drop=1)
IDENTITY_6D = torch.tensor([1., 0., 0., 0., 1., 0.])


class Probe(nn.Module):
    def __init__(self, kind, name, channels, targets, tail):
        super().__init__()
        self.kind, self.name, self.tail = kind, name, tail
        raw = name == "raw"
        if kind == "attention":
            self.input = nn.Identity() if channels == 192 else nn.Linear(channels, 192)
            self.query = nn.Parameter(torch.randn(1, 2, 192) * .02)
            self.attend = nn.MultiheadAttention(192, 4, batch_first=True)
            self.norm = nn.LayerNorm(192)
            self.trunk = nn.Sequential(nn.Linear(384, 192), nn.GELU(), nn.Linear(192, 128), nn.GELU())
            width = 128
        elif kind == "reset_pair":
            self.trunk = nn.Sequential(nn.Linear(2 * channels, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU())
            width = 128
        elif kind == "recurrent":
            self.trunk = nn.GRU(channels, 128, batch_first=True)
            width = 128
        else:
            width = channels * 6 if raw else channels
            self.trunk = nn.Identity()
            if kind == "mlp":
                self.trunk = nn.Sequential(nn.Linear(width, 64 if raw else 256), nn.GELU(),
                                           nn.Linear(64 if raw else 256, 128), nn.GELU())
                width = 128
        targets = ("reset_relative",) if kind in ("reset_pair", "recurrent") else targets
        self.heads = nn.ModuleDict({key: nn.Linear(width, WIDTH[key]) for key in targets})
        with torch.no_grad():
            for key in targets:
                if key in ROTATIONS:
                    self.heads[key].bias.copy_(IDENTITY_6D)

    def forward(self, x, keep, supplementary=None, supplementary_valid=None):
        if self.kind == "attention":
            x = self.input(x)
            query = self.query.expand(len(x), -1, -1)
            pooled, _ = self.attend(query, x, x, key_padding_mask=~keep, need_weights=False)
            z = self.trunk(self.norm(pooled + query).flatten(1))
        elif self.kind == "reset_pair":
            z = self.trunk(torch.cat((supplementary, pool(x, keep, False, self.tail)), dim=-1))
        elif self.kind == "recurrent":
            # Left-aligned sequences start at reset. Subsequent padded
            # positions cannot affect the recorded causal endpoint.
            features, _ = self.trunk(supplementary)
            z = features[torch.arange(len(x), device=x.device), supplementary_valid.sum(1) - 1]
        else:
            z = self.trunk(pool(x, keep, self.name == "raw", self.tail))
        return {key: head(z) for key, head in self.heads.items()}


def pool(x, keep, raw, tail):
    if raw:
        groups = x.reshape(len(x), 4, 8, -1)
        valid = keep.reshape(len(x), 4, 8, 1)
        averages = (groups * valid).sum(2) / valid.sum(2).clamp_min(1)
        delta = (x[:, -1] - x[:, -2]) * keep[:, -2, None]
        return torch.cat((averages.flatten(1), x[:, -1], delta), dim=-1)
    x, keep = x[:, -tail:], keep[:, -tail:]
    return (x * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp_min(1)


def fit_stats(y):
    result = {}
    for key in VECTORS:
        result[key] = (y[key].mean(0), y[key].std(0, unbiased=False).clamp_min(1e-4))
    for key in ROTATIONS:
        if key.startswith("relative_") and key in y:
            valid = y[f"valid_{key}"]
            mag = degrees(torch.eye(3, device=valid.device), y[key][valid])
            active = mag[mag > .1]
            thresholds = torch.cat((mag.new_tensor([.1]), active.quantile(mag.new_tensor([.50, .85]))
                                    if len(active) else mag.new_tensor([.1, .1])))
            result[key] = (thresholds, (mag.quantile(.85).deg2rad() ** 2 * 2).clamp_min(.01))
    for key in CONTACT:
        positive = y[key].float().mean(0)
        result[key] = ((1 - positive) / positive.clamp_min(.005)).clamp(.25, 20.)
    return result


def terms(output, y, stats, sym):
    values = {}
    for key, prediction in output.items():
        if key in ROTATIONS:
            value = chord(matrix(prediction), y[key], sym if key == "geometry" else None)
            if key.startswith("relative_"):
                mask = y[f"valid_{key}"]
                value = (value * mask).sum() / mask.sum().clamp_min(1) / stats[key][1]
            else:
                value = value.mean()
        elif key in CONTACT:
            value = F.binary_cross_entropy_with_logits(prediction, y[key].float(), pos_weight=stats[key])
        else:
            mean, spread = stats[key]
            value = (prediction - (y[key] - mean) / spread).square().mean()
        values[key] = value
    return values


def describe(x):
    if not len(x):
        return None
    return dict(n=len(x), mean=x.mean().item(), median=x.quantile(.5).item(), p90=x.quantile(.9).item(),
                rmse=x.square().mean().sqrt().item(),
                within_5=(x <= 5).float().mean().item())


def classify(logits, target, selected):
    p = logits[selected] >= 0
    y = target[selected].bool()
    positive = int(y.sum())
    true = int((p & y).sum())
    fp = int((p & ~y).sum())
    return dict(n=int(y.numel()), positive=positive, accuracy=(p == y).float().mean().item(),
                precision=true / max(1, true + fp), recall=true / max(1, positive),
                f1=2 * true / max(1, positive + true + fp))


def integrated(predicted, truth, y):
    """Compose predicted increments over contiguous sampled runs."""
    errors = []
    identity = []
    episode, ticks = y["episode"].tolist(), y["tick"].tolist()
    rotation_pred = torch.eye(3, device=predicted.device)
    rotation_true = rotation_pred.clone()
    run = 0
    for i in range(1, len(ticks)):
        if episode[i] != episode[i - 1] or ticks[i] != ticks[i - 1] + 1:
            run = 0
            rotation_pred = torch.eye(3, device=predicted.device)
            rotation_true = rotation_pred.clone()
            continue
        rotation_pred = predicted[i] @ rotation_pred
        rotation_true = truth[i] @ rotation_true
        run += 1
        if run >= 4 and run % 4 == 0:
            errors.append(degrees(rotation_pred, rotation_true))
            identity.append(degrees(torch.eye(3, device=predicted.device), rotation_true))
    return dict(probe=describe(torch.stack(errors)) if errors else None,
                identity=describe(torch.stack(identity)) if identity else None)


def axis_vector(r):
    vector = torch.stack((r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                          r[..., 1, 0] - r[..., 0, 1]), -1)
    return F.normalize(vector, dim=-1)


def score(output, y, stats, sym):
    n = len(y["tick"])
    all_rows = torch.ones(n, dtype=torch.bool, device=y["tick"].device)
    group = {"all": all_rows, "reset_in_window": y["reset_in_window"], "reset_outside_window": ~y["reset_in_window"],
             "contact_transition": y["contact_transition"].any(1), "recent_contact_loss": y["contact_loss"].any(1),
             "recent_drop": y["recent_drop"].flatten(), "stage1": y["source"] == 0, "gawm": y["source"] == 1,
             "active_motion": y["motion_deg"] > stats["relative_8"][0][1]}
    for name, select in (("hold", y["angle"] < 1e-3), ("small", (y["angle"] > 1e-3) & (y["angle"] < 30)),
                         ("medium", (y["angle"] >= 30) & (y["angle"] < 120)),
                         ("large", (y["angle"] >= 120) & (y["angle"] < 179.999)),
                         ("half_turn", y["angle"] >= 179.999)):
        group[f"goal_angle/{name}"] = select
    for index, name in enumerate(("x", "y", "z")):
        group[f"goal_axis/{name}"] = (y["axis"] == index) & (y["angle"] > 1e-3)
    result = {name: {} for name, select in group.items() if select.any()}
    eye = torch.eye(3, device=y["tick"].device)
    for key, estimate in output.items():
        if key in ROTATIONS:
            pred, true = matrix(estimate), y[key]
            err = degrees(pred, true, sym if key == "geometry" else None)
            if key.startswith("relative_"):
                valid = y[f"valid_{key}"]
                true_mag = degrees(eye, true)
                est_mag = degrees(eye, pred)
                lower, middle, high = stats[key][0]
                for label, select in (("static", true_mag <= lower), ("small", (true_mag > lower) & (true_mag <= middle)),
                                      ("moderate", (true_mag > middle) & (true_mag <= high)), ("large", true_mag > high)):
                    group_name = f"motion/{label}"
                    rows = select & valid
                    if rows.any():
                        result.setdefault(group_name, {})[key] = dict(
                            probe=describe(err[rows]), identity=describe(true_mag[rows]),
                            persistence=describe(degrees(y[f"persist_{key}"], true)[rows]),
                            true_magnitude=describe(true_mag[rows]), predicted_magnitude=describe(est_mag[rows]),
                            axis_cosine=(axis_vector(pred[rows]) * axis_vector(true[rows])).sum(-1).mean().item(),
                            axis_cosine_when_moving=(axis_vector(pred[rows & (true_mag > .1)]) *
                                                     axis_vector(true[rows & (true_mag > .1)])).sum(-1).mean().item()
                                                     if (rows & (true_mag > .1)).any() else None)
                if key == "relative_1":
                    result["integrated_increments"] = integrated(pred, true, y)
            else:
                valid = all_rows
            for name, selected in group.items():
                rows = selected & valid
                if rows.any():
                    result[name][key] = describe(err[rows])
                    if key.startswith("relative_") or key == "reset_relative":
                        result[name][f"identity_{key}"] = describe(degrees(eye, true)[rows])
                    if key.startswith("relative_"):
                        result[name][f"persistence_{key}"] = describe(degrees(y[f"persist_{key}"], true)[rows])
        elif key in CONTACT:
            for name, rows in group.items():
                if rows.any():
                    result[name][key] = classify(estimate, y[key], rows)
                    if key == "contact":
                        result[name]["per_finger_contact"] = [classify(estimate[:, i], y[key][:, i], rows)
                                                               for i in range(4)]
        else:
            mean, spread = stats[key]
            scale = 1000. if key == "position" else 1.
            error = (estimate * spread + mean - y[key]).norm(dim=-1) * scale
            for name, rows in group.items():
                if rows.any():
                    result[name][key] = describe(error[rows])
                    if key == "angular":
                        result[name]["zero_angular"] = describe(y[key][rows].norm(dim=-1))
    return result


def batch_inputs(bank, ids, device, probe):
    if probe.kind == "attention" or probe.name == "raw":
        frames = torch.as_tensor(bank["tokens"][ids], device=device).float()
        valid = torch.as_tensor(bank["valid"][ids], device=device)
    else:
        frames = torch.as_tensor(bank["pooled"][ids, None], device=device)
        valid = torch.ones((len(ids), 1), device=device, dtype=torch.bool)
    local = None
    local_valid = None
    if probe.kind == "reset_pair":
        local = torch.as_tensor(bank["reset"][ids], device=device).float()
    if probe.kind == "recurrent":
        members = bank["members"][ids]
        local_valid = torch.as_tensor(members >= 0, device=device)
        local = torch.as_tensor(bank["pooled"][members.clip(min=0)], device=device).float()
    return frames, valid, local, local_valid


def fit(name, kind, seed, train, validation, tests, updates, device, ablations=()):
    torch.manual_seed(seed)
    channels = train["tokens"].shape[-1]
    targets = tuple(key for key in WIDTH if key in train["y"])
    probe = Probe(kind, name, channels, targets, train["tail"]).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=.001, weight_decay=.01)
    sym = symmetry().to(device)
    train_y = {k: v.to(device) for k, v in train["y"].items()}
    val_y = {k: v.to(device) for k, v in validation["y"].items()}
    stats = fit_stats(train_y)
    rng = torch.Generator().manual_seed(seed + 1)
    best = None
    trace = []
    sums = {}

    def predict(bank, indices):
        return probe(*batch_inputs(bank, indices, device, probe))

    @torch.no_grad()
    def predictions(bank):
        probe.eval()
        result = {}
        for idx in torch.arange(len(bank["tokens"])).split(128):
            for key, value in predict(bank, idx.numpy()).items():
                result.setdefault(key, []).append(value)
        return {k: torch.cat(v) for k, v in result.items()}

    for step in range(1, updates + 1):
        probe.train()
        indices = torch.randint(len(train_y["tick"]), (128,), generator=rng)
        out = predict(train, indices.numpy())
        losses = terms(out, {k: v[indices] for k, v in train_y.items()}, stats, sym)
        loss = torch.stack(list(losses.values())).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.) + value.detach()
        interval = min(100, updates)
        if step % interval == 0 or step == updates:
            hold = {key: value.item() for key, value in terms(predictions(validation), val_y, stats, sym).items()}
            comparison = sum(hold.values()) / len(hold)
            trace.append(dict(step=step, training={key: value.item() / interval for key, value in sums.items()},
                              validation=hold, mean_validation=comparison))
            sums = {}
            if best is None or comparison < best[0] - 1e-5:
                best = comparison, step, deepcopy(probe.state_dict())
            elif step - best[1] >= 400:
                break
    probe.load_state_dict(best[2])
    results = {"validation": score(predictions(validation), val_y, stats, sym)}
    for split, data in dict(tests, **dict(ablations)).items():
        targets = {key: x.to(device) for key, x in data["y"].items()}
        results[split] = score(predictions(data), targets, stats, sym)
    return dict(seed=seed, architecture=kind, best_step=best[1], parameters=sum(p.numel() for p in probe.parameters()),
                trace=trace, rotation_bins_deg={key: stats[key][0].tolist() for key in ROTATIONS if key.startswith("relative_") and key in stats},
                results=results), {k: v.cpu() for k, v in best[2].items()}
