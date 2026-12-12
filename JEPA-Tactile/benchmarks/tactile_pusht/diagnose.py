"""Frozen-latent diagnostics for prediction, action ranking and physical probes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

from .env import TactilePushT, restore, sensing
from .evaluate import SensoryHistory, make_goal
from .source import save_json
from .train import load_model, observations, sample_batches
from .windows import ReplayWindows


def errors(model, teacher, data, device, mode, seed, batches, features, self_target):
    generator = torch.Generator(device=device).manual_seed(seed)
    loader = DataLoader(data, batch_sampler=sample_batches(len(data), 8, seed, 0, batches))
    totals = defaultdict(list)
    representations = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        initial = observations(batch, 0)
        future = observations(batch)
        if self_target:
            future.pop("pixels", None)
        target = teacher.encode(future).reshape(len(initial["valid"]), -1, 192)
        if mode != "full":
            initial.pop("pixels")
        latent = model.encode(initial, **features)
        representations.extend(latent.cpu().numpy())
        actions = batch["actions"]
        zeros = torch.as_tensor(-data.action_mean / data.action_scale, device=device).repeat(actions.shape[-1] // 2)
        alternatives = {"recorded": model.predict(latent, actions),
                        "shuffled": model.predict(latent, actions.roll(1, dims=0)),
                        "zero_raw_action": model.predict(latent, zeros.expand_as(actions)),
                        "random": model.predict(latent, torch.randn(actions.shape, device=device, generator=generator)),
                        "persistence": latent[:, None].expand_as(target[:, 1:])}
        contact = initial["tactile"][..., 2].amax(-1) > 0
        current = contact[:, -1]
        previously = contact[:, :-1].any(-1)
        for name, prediction in alternatives.items():
            mse = (prediction - target[:, 1:]).square().mean(-1)
            for subgroup, mask in {
                "all": torch.ones_like(current),
                "no_contact_history": ~current & ~previously,
                "first_contact": current & ~previously,
                "sustained_contact": current & previously,
                "recent_contact_loss": ~current & previously,
            }.items():
                valid = batch["prefix_valid"] & mask[:, None]
                totals[f"{name}/{subgroup}"].append(mse.masked_fill(~valid, float("nan")).cpu().numpy())
        if mode == "full":
            for name, altered in {
                "tactile_shuffled": {**initial, "tactile": initial["tactile"].roll(1, 0)},
                "proprio_shuffled": {**initial, "proprio": initial["proprio"].roll(1, 0)},
                "actions_shuffled": {**initial, "past_action": initial["past_action"].roll(1, 0)},
            }.items():
                delta = (model.encode(altered, **features) - latent).square().mean(-1)
                totals[name].append(delta[:, None].cpu().numpy())
            for name, encoded in {
                "tactile_removed": model.encode(initial, tactile=False),
                "proprio_removed": model.encode(initial, proprio=False),
                "vision_removed": model.encode(initial, drop=1.),
                "action_history_removed": model.encode({
                    **initial, "past_action": torch.zeros_like(initial["past_action"]),
                }),
            }.items():
                delta = (encoded - latent).square().mean(-1)
                totals[name].append(delta[:, None].cpu().numpy())
        totals["same_state_alignment"].append((latent - target[:, 0]).square().mean(-1)[:, None].cpu().numpy())
    report = {}
    for name, chunks in totals.items():
        array = np.concatenate(chunks)
        report[name] = [float(col[np.isfinite(col)].mean()) if np.isfinite(col).any() else None
                        for col in array.T]
    matrix = np.asarray(representations)
    spectrum = np.linalg.svd(matrix - matrix.mean(0), compute_uv=False) ** 2
    probs = spectrum / max(1e-15, spectrum.sum())
    rank = np.exp(-np.sum(probs[probs > 0] * np.log(probs[probs > 0])))
    return report, {"effective_rank": float(rank), "latent_variance": float(matrix.var(0).mean()),
                    "covariance_spectrum": (spectrum / max(1, len(matrix) - 1)).tolist()}


def probes(model, datasets, device, mode, seed, batches, features):
    inputs = []
    labels = []
    for data in datasets:
        embed, states = [], []
        loader = DataLoader(data, batch_sampler=sample_batches(len(data), 8, seed, 0, batches))
        for batch in loader:
            initial = observations({key: value.to(device) for key, value in batch.items()}, 0)
            if mode != "full":
                initial.pop("pixels")
            embed.append(model.encode(initial, **features).cpu().numpy())
            for ep, t in zip(batch["episode"], batch["step"]):
                with h5py.File(data.root / f"episode-{int(ep)}.h5", "r") as file:
                    readings = file["diagnostics/replayed_state"]
                    now = readings[t]
                    before = readings[max(0, t - 1)]
                    touched = bool(file["sensory/tactile"][t, :, 2].any())
                    states.append([*now[2:4], np.sin(now[4]), np.cos(now[4]),
                                   *(now[2:4] - before[2:4]), touched])
        inputs.append(np.concatenate(embed))
        labels.append(np.asarray(states))
    estimator = Ridge().fit(inputs[0], labels[0])
    residual = estimator.predict(inputs[1]) - labels[1]
    return dict(zip(("block_x", "block_y", "angle_sin", "angle_cos", "motion_x", "motion_y", "contact"),
                    np.mean(residual ** 2, axis=0).tolist()))


def counterfactuals(ds, model, teacher, split, cfg, stats, mode, max_episodes, replay,
                    features, self_target):
    device = cfg["device"]
    spec = cfg["model"]
    rng = np.random.default_rng(cfg["seed"])
    results = []
    horizon = cfg["prediction"]["blocks"] * cfg["prediction"]["block_size"]
    scale = np.asarray(stats["scale"])
    mean = np.asarray(stats["mean"])
    env = TactilePushT(num_taxels=spec["taxels"])
    try:
        for episode in split["validation"][:max_episodes]:
            row = int(ds["ep_offset"][episode])
            if ds["ep_len"][episode] <= horizon + 8:
                continue
            start = row + 8
            goal_row = start + horizon
            start_state, goal_state = ds["state"][start], ds["state"][goal_row]
            restore_error = None
            commands = ds["action"][row:start]
            goal_mode = "self" if self_target else "full"
            goal = make_goal(ds, {"episode": episode, "goal_row": goal_row,
                                  "goal_state": goal_state}, teacher, cfg, stats, goal_mode, replay)
            sequences = [ds["action"][start:goal_row]]
            sequences.extend([rng.permutation(sequences[0]), np.zeros_like(sequences[0])])
            sequences.extend(rng.uniform(-1, 1, size=(5, horizon, 2)).astype(np.float32))
            latent = None
            achieved = []
            baseline = None
            for sequence in sequences:
                restore(env, ds["state"][row], goal_state, cfg["seed"])
                history = SensoryHistory(spec["history"], spec["taxels"], stats, device)
                initial = sensing(env)
                history.append(initial["tactile"], initial["proprio"], None)
                for command in commands:
                    sensory, _, _, _, _ = env.step(command)
                    history.append(sensory["tactile"], sensory["proprio"], command)
                if latent is None:
                    vision = env.render() if mode == "full" else None
                    latent = model.encode(history.model_inputs(vision), **features)
                    restored = env._get_obs()
                    restore_error = float(np.linalg.norm(restored[:2] - start_state[:2]))
                    baseline = float(env.eval_state(goal_state, restored)[1])
                for command in sequence:
                    env.step(command)
                end = env._get_obs()
                achieved.append(float(env.eval_state(goal_state, end)[1]))
            packed = torch.as_tensor((np.asarray(sequences) - mean) / scale, dtype=torch.float32,
                                     device=device).reshape(len(sequences), -1, 10)
            pred = model.predict(latent.expand(len(sequences), -1), packed)[:, -1]
            cost = (pred - goal).square().sum(-1).cpu().numpy()
            rho = spearmanr(cost, achieved).statistic
            results.append({"episode": int(episode), "predicted_cost": cost.tolist(),
                            "achieved_distance": achieved, "initial_distance": baseline,
                            "spearman": float(rho) if np.isfinite(rho) else None,
                            "top1": bool(np.argmin(cost) == np.argmin(achieved)),
                            "restore_position_error": restore_error})
    finally:
        env.close()
    return results


@torch.inference_mode()
def diagnose(args):
    cfg = json.loads(args.config.read_text())
    cfg["device"] = args.device or cfg["device"]
    dataset_args = (cfg["model"]["history"], cfg["prediction"]["block_size"], cfg["prediction"]["blocks"])
    train = ReplayWindows(args.replay, "train", *dataset_args, count=cfg["data"]["train"])
    valid = ReplayWindows(args.replay, "validation", *dataset_args)
    model = load_model(args.runtime, cfg, train.stats, cfg["device"], args.checkpoint).eval()
    resolved = args.checkpoint.parent / "resolved.json"
    variant = json.loads(resolved.read_text())["variant"] if resolved.exists() else None
    self_target = variant in ("scratch", "blind-self")
    features = {"tactile": variant != "proprio", "proprio": variant != "tactile"}
    teacher = model
    if args.teacher and not self_target:
        teacher = load_model(args.runtime, cfg, train.stats, cfg["device"], args.teacher).eval()
    error, latent = errors(model, teacher, valid, cfg["device"], args.mode, cfg["seed"], args.batches,
                           features, self_target)
    probe = probes(model, (train, valid), cfg["device"], args.mode, cfg["seed"], args.batches, features)
    with h5py.File(args.source, "r") as ds:
        rank = counterfactuals(ds, model, teacher, json.loads(args.split.read_text()),
                              cfg, train.stats["action"], args.mode, args.counterfactuals, args.replay,
                              features, self_target)
    save_json(args.output, {"horizon_mse": error, "latent": latent, "probe_mse": probe,
                            "counterfactuals": rank})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    for name in ("runtime", "source", "replay", "split", "output", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--mode", choices=("full", "blind"), default="blind")
    parser.add_argument("--device")
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--counterfactuals", type=int, default=12)
    diagnose(parser.parse_args())
