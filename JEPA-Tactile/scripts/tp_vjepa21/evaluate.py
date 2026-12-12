"""Extract frozen causal histories and fit prespecified matched probes."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees, rotation
from .dataset import LABELS, digest, publish, read, verify
from .history import histories
from .model import expand_groups
from .probes import HORIZONS, fit
from .train import build, precision

LEGACY = Path("/fs/nexus-scratch/shane10j/multimodal-representation-qualification")
E3 = Path("runs/active-tactile-distillation/active-exploration-e3/production/inference.pt")
SEEDS = (23871, 39283, 57301)
METHODS = ("linear", "mlp", "attention")
ABLATIONS = ("tactile_only", "proprio_only", "shuffled_touch", "shuffled_proprio", "index_removed",
             "reversed", "shuffled_time")


def balanced(rows, count, seed):
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)
    for idx in rng.permutation(len(rows)):
        row = rows[idx]
        angle = row["angle"]
        regime = int(np.digitize(angle, [1e-3, 30, 120, 179.999]))
        strata[(row["source"], regime)].append(row)
    selected = []
    for index in range(max(map(len, strata.values()))):
        order = rng.permutation(len(strata))
        for j in order:
            group = list(strata.values())[j]
            if len(group) > index:
                selected.append(group[index])
    drops = [row for row in selected if row["drop"]][:max(1, count // 12)]
    reserved = {(row["source"], row["episode"]) for row in drops}
    regular = [row for row in selected if (row["source"], row["episode"]) not in reserved]
    return (drops + regular)[:count]


def ticks_for(row, rng):
    n = row["frames"]
    fixed = [0, 1, 2, 4, 8, 16, 24, 31, 32, n - 1]
    windows = [min(40, n // 3), n // 2, max(0, n - 25), int(rng.integers(n))]
    stride = np.arange(0, n, 8)
    indices = np.unique([*fixed, *stride, *(t for start in windows for t in range(start, start + 8))])
    return indices[(indices >= 0) & (indices < n)]


def labels_for(labels, row, ticks, episode_number, steps):
    offset, n = row["offset"], row["frames"]
    origins = slice(offset, offset + n)
    local = offset + ticks
    world = rotation(torch.from_numpy(np.array(labels["world"][origins])))
    absolute = world[ticks]
    geometric = rotation(torch.from_numpy(np.array(labels["geometric"][local])))
    rotation_8 = absolute @ world[(ticks - 8).clip(min=0)].transpose(-1, -2)
    contact = torch.from_numpy(np.array(labels["contact"][origins])).bool()
    previous = contact[(ticks - 1).clip(min=0)]
    current = contact[ticks]
    transitions = previous != current
    previous8 = contact[(ticks - 8).clip(min=0)]
    loss = (previous8 & ~current) | (previous & ~current)
    drop = np.asarray(labels["drop"][origins], dtype=bool)
    recent_drop = drop[np.minimum(ticks[:, None] + np.arange(0, 3), n - 1)].any(1)
    values = dict(
        geometry=geometric, absolute=absolute, reset_relative=absolute @ world[0].T,
        episode=torch.full((len(ticks),), episode_number),
        tick=torch.from_numpy(ticks), reset_in_window=torch.from_numpy(ticks < steps), source=torch.full((len(ticks),), int(row["source"] == "gawm")),
        angle=torch.full((len(ticks),), row["angle"]),
        axis=torch.full((len(ticks),), int(np.abs(row["goal_rotvec"]).argmax())),
        motion_deg=degrees(torch.eye(3), rotation_8),
        contact=current, hand_contact=current.any(-1, keepdim=True),
        contact_transition=transitions, contact_loss=loss,
        drop=torch.from_numpy(drop[ticks].copy()), recent_drop=torch.from_numpy(recent_drop),
        **{key: torch.from_numpy(np.array(labels[key][local])) for key in ("position", "angular", "linear")},
    )
    for horizon in (value for value in HORIZONS if value < steps):
        k = f"relative_{horizon}"
        values[k] = absolute @ world[(ticks - horizon).clip(min=0)].transpose(-1, -2)
        values[f"valid_{k}"] = torch.from_numpy(ticks >= horizon)
        persist = world[(ticks - 1).clip(min=0)] @ world[(ticks - horizon - 1).clip(min=0)].transpose(-1, -2)
        persist[ticks <= horizon] = torch.eye(3)
        values[f"persist_{k}"] = persist
    return values


def load_frozen(out, name, step, device):
    if name == "raw":
        norm = read(out / "cache" / "normalization.json")
        return (torch.tensor(norm["mean"], device=device), torch.tensor(norm["std"], device=device)), digest(out / "cache" / "normalization.json")
    if name in ("ema", "online"):
        model, _ = build(out, device)
        path = out / "training" / f"step-{step:05}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        branch = "target" if name == "ema" else "online"
        encoder = getattr(model, branch)
        encoder.load_state_dict({k.removeprefix(branch + "."): v for k, v in payload["model"].items()
                                 if k.startswith(branch + ".")})
        return encoder.eval().requires_grad_(False), digest(path)
    if name in ("S0", "J1"):
        from scripts.representation_qualification.model import Encoder
        from scripts.active_tactile_stage1.stage1_paths import ROOT
        path = LEGACY / name / "step-05000.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = Encoder(read(ROOT / "dataset" / "stats.json"), payload["model"])
        model.load_state_dict(payload["model"])
    else:
        from scripts.active_exploration_e3.estimator import Estimator
        path = E3
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = Estimator(payload["stats"])
        model.load_state_dict(payload["estimator"])
    return model.to(device).eval().requires_grad_(False), digest(path)


@torch.inference_mode()
def legacy_sequence(name, model, source, previous, device):
    x = torch.as_tensor(np.array(source), device=device)
    previous = torch.as_tensor(np.array(previous), device=device)
    hand = dict(f6=x[None, :, :576], joint_pos=x[None, :, 576:592], joint_vel=x[None, :, 592:], previous=previous[None])
    if name == "E3":
        reset = model.initialize_reference({k: v[:, 0] for k, v in hand.items()})
        z, _ = model(hand, reset)
        return z[0].cpu().numpy()
    kin = torch.cat((hand["joint_pos"], hand["joint_vel"], hand["previous"]), -1)
    # Same normalized constant input as masking every image patch in the
    # legacy encoder. Compute the constant camera features once per episode.
    vision = (model.visual(x.new_zeros(1, 3, 128, 128)).reshape(1, 1, 1, 128)
              + model.view).flatten(-2).expand(1, len(x), -1)
    fused = model.fuse(torch.cat((vision, model.touch((hand["f6"] - model.f6_mean) / model.f6_std),
                                  model.hand((kin - model.kin_mean) / model.kin_std)), -1))
    hidden, _ = model.gru(fused)
    return model.latent(hidden)[0].cpu().numpy()


def feature_shape(variant, intervention, steps):
    if variant == "raw":
        return steps, 608
    if variant not in ("ema", "online"):
        return steps, 128
    counts = {"tactile_only": 16, "proprio_only": 4, "index_removed": 15}
    return steps // 2 * counts.get(intervention, 20), 192


@torch.inference_mode()
def features_for(model, name, variant, x, valid, alternative, device):
    if name == "raw":
        mean, std = model
        x = (torch.from_numpy(x).to(device) - mean) / std
        x.masked_fill_(~torch.from_numpy(valid).to(device)[..., None], 0)
        return x.cpu().numpy(), valid
    if name not in ("online", "ema"):
        return x, valid
    choices = {"tactile_only": list(range(16)), "proprio_only": list(range(16, 20)),
               "index_removed": [i for i in range(20) if not (i < 4 or i == 16)]}
    if variant in ("shuffled_touch", "shuffled_proprio"):
        key = slice(0, 576) if variant == "shuffled_touch" else slice(576, 608)
        x[..., key] = alternative[..., key]
    if variant in ("reversed", "shuffled_time"):
        rng = np.random.default_rng(581932)
        for frames, keep in zip(x, valid):
            part = frames[keep]
            frames[keep] = part[::-1] if variant == "reversed" else part[rng.permutation(len(part))]
    keep = torch.from_numpy(valid).to(device)
    sensory = torch.from_numpy(x).to(device)
    groups = choices.get(variant, list(range(20)))
    indices = expand_groups(torch.tensor(groups, device=device)[None].expand(len(x), -1), x.shape[1] // 2)
    token_valid = keep.reshape(len(x), -1, 2).any(2).repeat_interleave(len(groups), dim=1)
    with precision(device):
        z = model(sensory, keep if not valid.all() else None, indices)[..., -1, :]
    return z.float().cpu().numpy(), token_valid.cpu().numpy()


def extract(out, work, name, identity, model, split, rows, device, variant="full", steps=32):
    root = work / "cache" / f"{split}-{variant}"
    root.mkdir(parents=True, exist_ok=True)
    expected = dict(checkpoint=identity, episodes=[[row["source"], row["episode"]] for row in rows], variant=variant, steps=steps,
                    sensory_manifest=digest(out / "dataset.json"), implementation=digest(Path(__file__)))
    if not (root / "identity.json").exists():
        source = np.load(out / "cache" / "sensory.npy", mmap_mode="r")
        labels = {k: np.load(out / "evaluation-labels" / f"{k}.npy", mmap_mode="r") for k in LABELS}
        rng = np.random.default_rng(72614)
        ticks = [ticks_for(row, rng) for row in rows]
        count, longest = sum(map(len, ticks)), max(map(len, ticks))
        length, width = feature_shape(name, variant, steps)
        tail = length // (steps // 2) if name in ("ema", "online") else 1
        output = np.lib.format.open_memmap(root / "tokens.npy", mode="w+", dtype=np.float16, shape=(count, length, width))
        token_valid = np.lib.format.open_memmap(root / "valid.npy", mode="w+", dtype=bool, shape=(count, length))
        members = np.full((count, longest), -1, dtype=np.int64)
        pooled = np.empty((count, width), dtype=np.float32)
        reset = np.empty_like(pooled)
        result = defaultdict(list)
        cursor = 0
        for i, (row, endpoints) in enumerate(zip(rows, ticks)):
            offset, n = row["offset"], row["frames"]
            sensory = source
            base = offset
            if name not in ("raw", "ema", "online"):
                observations = slice(offset, offset + n)
                sensory = legacy_sequence(name, model, source[observations], labels["previous"][observations], device)
                base = 0
            last = cursor + len(endpoints)
            for start in range(0, len(endpoints), 16):
                end = min(start + 16, len(endpoints))
                sample, sample_valid = histories(sensory, base, endpoints[start:end], steps)
                alternative = None
                if variant.startswith("shuffled_") and variant != "shuffled_time":
                    other = rows[(i + max(len(rows) // 2, 1)) % len(rows)]
                    alternative, _ = histories(source, other["offset"], endpoints[start:end].clip(max=other["frames"] - 1), steps)
                feats, keep = features_for(model, name, variant, sample, sample_valid, alternative, device)
                verify(np.isfinite(feats).all() and np.abs(feats).max() <= np.finfo(np.float16).max,
                       f"Feature cache cannot represent {name} episode {row['episode']}")
                output[cursor + start:cursor + end] = feats
                token_valid[cursor + start:cursor + end] = keep
                pooled[cursor + start:cursor + end] = feats[:, -tail:].mean(1)
            reset[cursor:last] = pooled[cursor]
            for j in range(len(endpoints)):
                members[cursor + j, :j + 1] = np.arange(cursor, cursor + j + 1)
            for key, tensor in labels_for(labels, row, endpoints, i, steps).items():
                result[key].append(tensor)
            cursor = last
            if (i + 1) % 64 == 0:
                print(f"cache {name} {split}/{variant}: {i + 1}/{len(rows)}", flush=True)
        output.flush()
        token_valid.flush()
        np.save(root / "pooled.npy", pooled)
        np.save(root / "reset.npy", reset)
        np.save(root / "members.npy", members)
        torch.save({key: torch.cat(value) for key, value in result.items()}, root / "targets.pt")
        publish(root / "identity.json", expected)
    else:
        verify(read(root / "identity.json") == expected, f"Feature cache provenance mismatch in {root}")
    data = {key: np.load(root / f"{key}.npy", mmap_mode="r") for key in ("tokens", "valid", "pooled", "reset", "members")}
    data["tail"] = data["tokens"].shape[1] // (steps // 2) if name in ("ema", "online") else 1
    data["y"] = torch.load(root / "targets.pt", weights_only=True)
    return data


def main(args):
    out, name, step = args.output, args.model, args.step
    steps = args.history
    verify(steps == 32 or name in ("ema", "online"), "Only TP-VJEPA supports the 64-decision protocol")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    selected = read(out / "evaluation-labels" / "episodes.json")
    token = f"{name}-{step:05}" + ("-64" if steps == 64 else "") + ("-smoke" if args.smoke else "")
    work = out / "probes" / token
    work.mkdir(parents=True, exist_ok=True)
    model, identity = load_frozen(out, name, step, device)
    n, v, t = (8, 4, 0) if args.smoke else (256, 96, 128)
    train_rows = balanced(selected["train"], n, 34082)
    validation_rows = balanced(selected["validation"], v, 34083)
    locked_rows = [] if args.smoke else balanced(selected["test"], t, 34084)
    exploratory_rows = [] if args.smoke else balanced([r for r in selected["exploratory"]
                                                      if r["original_split"] == "test"], 64, 34085)
    publish(work / "protocol.json", dict(model=name, step=step, inputs=(
            "F6, joint positions and velocities, previous commands" if name in ("S0", "J1", "E3") else
            "F6, joint positions and velocities"),
            history="causal full episode" if name in ("S0", "J1", "E3") else f"causal trailing {steps} decisions",
            train=len(train_rows), validation=len(validation_rows), test=len(locked_rows),
            exploratory=len(exploratory_rows), checkpoint=identity, seeds=list(SEEDS),
            ticks="one evaluation every 8 decisions plus reset, final and fixed contiguous motion runs",
            relative_32_evaluated=steps > 32))
    train = extract(out, work, name, identity, model, "train", train_rows, device, steps=steps)
    val = extract(out, work, name, identity, model, "validation", validation_rows, device, steps=steps)
    tests = {}
    # Online versus EMA is selected on the development bank only.
    if not args.smoke and name != "online":
        for split, rows in (("locked_test", locked_rows), ("exploratory_test", exploratory_rows)):
            tests[split] = extract(out, work, name, identity, model, split, rows, device, steps=steps)
    interventions = {}
    if name == "ema" and step == 5000 and not args.smoke:
        for variant in ABLATIONS:
            interventions[f"development_{variant}"] = extract(out, work, name, identity, model, "ablation_dev",
                                                                validation_rows[:32], device, variant, steps)
        interventions["development_ablation_control"] = extract(out, work, name, identity, model, "ablation_dev",
                                                                 validation_rows[:32], device, steps=steps)
    del model
    recipes = [(kind, seed) for kind in METHODS for seed in (SEEDS[:1] if args.smoke or name == "online" else SEEDS)]
    if name == "ema":
        recipes.extend((kind, SEEDS[0]) for kind in ("reset_pair", "recurrent"))
    started = time.perf_counter()
    for kind, seed in recipes:
        file = work / f"{kind}-{seed}.json"
        if file.exists():
            continue
        panel = interventions if (kind, seed) == ("attention", SEEDS[0]) else {}
        result, weights = fit(name, kind, seed, train, val, tests, 3 if args.smoke else args.updates,
                              device, panel.items())
        torch.save(weights, file.with_suffix(".pt"))
        publish(file, result)
        print(f"probe {token} {kind} seed {seed}: best update {result['best_step']}", flush=True)
    publish(work / "complete.json", dict(recipes=len(recipes), seconds=time.perf_counter() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("ema", "online", "raw", "S0", "J1", "E3"), default="ema")
    parser.add_argument("--step", type=int, default=5000)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--history", type=int, choices=(32, 64), default=32)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
