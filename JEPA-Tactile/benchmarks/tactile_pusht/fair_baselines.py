"""Distributed scratch JEPA and goal-conditioned imitation experiments."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, TensorDataset

from .diagnose import diagnose
from .evaluate import make_goal, rollout, visual_goal_inputs
from .followup import read, summarize
from .model import MultimodalJEPA
from .planning import Planner
from .replay import replay_episode
from .source import MANIFEST, save_json
from .train import load_model, save_checkpoint
from .windows import causal_history


class BehavioralCloning(nn.Module):
    def __init__(self, spec, stats, horizon, explicit=False):
        super().__init__()
        self.encoder = MultimodalJEPA(None, spec, stats)
        width = spec["latent_dim"]
        self.explicit = explicit
        if explicit:
            self.register_buffer("goal_mean", torch.tensor(stats["proprio"]["mean"][:2], dtype=torch.float32))
            self.register_buffer("goal_scale", torch.tensor(stats["proprio"]["scale"][:2], dtype=torch.float32))
        self.head = nn.Sequential(nn.Linear(2 * width + 2 * int(explicit), 256), nn.GELU(),
                                  nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2 * horizon))

    def encode(self, inputs, **kwargs):
        return {key: value for key, value in inputs.items() if key != "pixels"}

    def forward(self, inputs, goal):
        return self.actions(self.encoder.encode(self.encode(inputs)), goal)

    def actions(self, latent, goal):
        if self.explicit:
            goal = torch.cat((goal[..., :-2], (goal[..., -2:] - self.goal_mean) / self.goal_scale), dim=-1)
        return self.head(torch.cat((latent, goal), dim=-1)).reshape(len(latent), -1, 2)


class ChunkPolicy:
    def __init__(self, model, execute, normalization):
        self.model, self.execute = model, execute
        self.mean = np.asarray(normalization["mean"], dtype=np.float32)
        self.scale = np.asarray(normalization["scale"], dtype=np.float32)
        self.latencies = []

    def plan(self, latent, goal):
        start = time.perf_counter()
        actions = self.model(latent, goal)[0, :self.execute].cpu().numpy()
        self.latencies.append(time.perf_counter() - start)
        return actions * self.scale + self.mean


def adapter(width):
    return nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, width))


def histories(frames, commands, ends, spec, normalization):
    return causal_history(frames, commands, ends, spec["history"],
                          np.asarray(normalization["mean"], np.float32),
                          np.asarray(normalization["scale"], np.float32))


def sensory_arrays(sensory):
    return {key: sensory[key][:] for key in ("tactile", "proprio", "tactile_valid")}


class CloningWindows(Dataset):
    def __init__(self, paths, cache, spec, normalization, horizon, explicit=False):
        self.spec, self.normalization, self.horizon = spec, normalization, horizon
        self.episodes = []
        self.offsets = [0]
        for path in paths:
            episode = int(path.stem.split("-")[-1])
            with h5py.File(path) as file:
                sensory = file["sensory"]
                frames = sensory_arrays(sensory)
                commands = sensory["action"][:]
            n = len(commands)
            counts = np.minimum(horizon, n - np.arange(n))
            goals = cache[episode]["teacher"]
            if explicit:
                goals = torch.cat((goals, torch.as_tensor(frames["proprio"][:, :2])), dim=-1)
            self.episodes.append((frames, commands, goals, np.cumsum(counts)))
            self.offsets.append(self.offsets[-1] + int(counts.sum()))
        self.offsets = np.asarray(self.offsets)
        self.mean = np.asarray(normalization["mean"], dtype=np.float32)
        self.scale = np.asarray(normalization["scale"], dtype=np.float32)

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, index):
        episode = self.offsets.searchsorted(index, side="right") - 1
        frames, commands, goals, ends = self.episodes[episode]
        local = index - self.offsets[episode]
        start = ends.searchsorted(local, side="right")
        distance = int(local - (ends[start - 1] if start else 0)) + 1
        goal = start + distance
        history = histories(frames, commands, [start], self.spec, self.normalization)
        targets = np.zeros((self.horizon, 2), dtype=np.float32)
        targets[:distance] = (commands[start:goal] - self.mean) / self.scale
        return {key: value[0] for key, value in history.items()}, goals[goal], targets, np.arange(self.horizon) < distance


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_checkpoint(path, model, step):
    save_checkpoint(path, {"model": model.state_dict(), "step": step})


class Suite:
    def __init__(self, args):
        self.args = args
        self.rank = dist.get_rank()
        self.size = dist.get_world_size()
        assert self.size == 2
        self.device = args.device
        self.root, self.out = args.root.resolve(), args.output.resolve()
        self.replay = self.root / "replay"
        self.manifest = read(self.replay / "validation.json")
        self.stats = self.manifest["normalization"]
        self.cfg = read(args.config)
        self.cfg["device"] = self.device
        if args.smoke:
            self.cfg["evaluation"].update(samples=12, elites=3, iterations=2)
        self.spec = self.cfg["model"]
        self.horizon = self.cfg["prediction"]["block_size"] * self.cfg["prediction"]["blocks"]
        self.scratch = self.root / "scratch-42/latest.pt"
        self.teacher = self.root / "teacher-joint/best.pt"
        self.source = h5py.File(args.source, "r", rdcc_nbytes=64 * 1024**2)
        self.models = {}
        self.out.mkdir(parents=True, exist_ok=True)
        self.paths = {}
        for split in ("train", "validation"):
            episodes = self.manifest["episodes"][split]
            if args.smoke:
                episodes = episodes[:4]
            if split == "train" and not args.smoke:
                episodes = episodes[:self.cfg["data"]["train"]]
                assert len(episodes) == 500
            self.paths[split] = [self.replay / f"episode-{episode}.h5" for episode in episodes]

    def model(self, path):
        if path not in self.models:
            self.models[path] = load_model(self.args.runtime, self.cfg, self.stats, self.device, path).eval()
            self.models[path].requires_grad_(False)
        return self.models[path]

    def release_models(self):
        self.models.clear()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def write(self, path, value):
        if self.rank == 0:
            save_json(path, value)
        dist.barrier()

    def load_banks(self):
        banks = {}
        for label, relative in {"validation": "scratch-42/validation/bank.json",
                                "historical": "scratch-42/test/bank.json",
                                "final": "followup/banks/fresh-final.json"}.items():
            bank = read(self.root / relative)
            if len(bank) != (50 if label == "validation" else 100):
                raise ValueError(f"Unexpected size for {label}")
            if label == "final":
                prior = read(self.root / "splits.json")
                excluded = set().union(*(set(values) for values in prior.values() if isinstance(values, list)))
                excluded.update(row["episode"] for row in read(
                    self.root / "baseline/source-data.json")["official_evaluation_bank"])
                assert not excluded.intersection(row["episode"] for row in bank)
            if self.args.smoke:
                bank = bank[:2]
            path = self.out / "banks" / f"{label}.json"
            if path.exists() and read(path) != bank:
                raise ValueError(f"Evaluation bank changed for {label}")
            self.write(path, bank)
            banks[label] = bank
        return banks

    @torch.inference_mode()
    def evaluate(self, label, bank, checkpoint, goal_kind, execute=25, head=None):
        folder = self.out / label
        folder.mkdir(parents=True, exist_ok=True)
        cfg = {**self.cfg, "evaluation": {**self.cfg["evaluation"], "execute": execute}}
        definition = {"bank": bank, "config": cfg, "controller": label, "checkpoint": str(checkpoint),
                      "goal_protocol": goal_kind, "head": str(head)}
        manifest = folder / "resolved.json"
        if self.rank == 0:
            if manifest.exists() and read(manifest) != definition:
                raise ValueError(f"Evaluation definition changed for {label}")
            save_json(manifest, definition)
        dist.barrier()
        assert read(manifest) == definition
        result_path = folder / "measurements.json"
        cached = [result_path.exists() if self.rank == 0 else None]
        dist.broadcast_object_list(cached, src=0)
        if cached[0]:
            return read(result_path)["summary"]
        started = time.perf_counter()
        mode = {"vision": "vision", "teacher": "full"}.get(goal_kind, "blind")
        if goal_kind == "bc":
            model = BehavioralCloning(self.spec, self.stats, self.horizon).to(self.device).eval()
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
        else:
            model = self.model(checkpoint)
        if goal_kind == "adapter":
            transform = adapter(self.spec["latent_dim"]).to(self.device).eval()
            transform.load_state_dict(torch.load(head, weights_only=True, map_location="cpu")["model"])
        goal_model = model if goal_kind in ("vision", "self", "teacher") else self.model(self.teacher)
        first = len(bank) * self.rank // self.size
        end = len(bank) * (self.rank + 1) // self.size
        recorded_video = set()
        for index in range(first, end):
            item = bank[index]
            path = folder / f"row-{index:03}.json"
            if path.exists():
                prior = read(path)
                if prior.get("video"):
                    recorded_video.add(prior["success"])
                continue
            replay = self.replay
            if goal_kind == "self" and not (replay / f"episode-{item['episode']}.h5").exists():
                replay = self.out / "final-replay"
                replay.mkdir(exist_ok=True)
                if not (replay / f"episode-{item['episode']}.h5").exists():
                    replay_episode(self.source, item["episode"], replay, self.spec["taxels"],
                                   self.cfg["seed"], self.cfg["data"])
            seed = self.cfg["seed"] + item["episode"]
            planner = (ChunkPolicy(model, execute, self.stats["action"]) if goal_kind == "bc"
                       else Planner(model.backbone, cfg["prediction"], cfg["evaluation"],
                                    self.stats["action"], seed, self.device))
            before = time.perf_counter()
            goal = make_goal(self.source, item, goal_model, cfg, self.stats["action"],
                             goal_kind if goal_kind in ("self", "vision") else "full", replay)
            if goal_kind == "adapter":
                goal = transform(goal)
            if self.device == "cuda":
                torch.cuda.synchronize()
            goal_seconds = time.perf_counter() - before
            video = folder / f"episode-{index:03}.mp4" if len(recorded_video) < 2 else None
            row = rollout(self.source, model, goal, item, cfg, self.stats["action"], planner, mode, video=video)
            if video and row["success"] in recorded_video:
                video.unlink()
                video = None
            if video:
                recorded_video.add(row["success"])
            assert row["episode_actions"] == cfg["evaluation"]["budget"]
            assert row["planning_calls"] == math.ceil(row["episode_actions"] / execute)
            row.update(controller=label, checkpoint=str(checkpoint), goal_protocol=goal_kind,
                       execution_interval=execute, seed=seed, initial_row=item["initial_row"],
                       goal_encoding_seconds=goal_seconds, video=bool(video))
            save_json(path, row)
        self.write(folder / "merge-start.json", {"bank_size": len(bank)})
        if self.rank == 0:
            rows = [read(path) for path in sorted(folder.glob("row-*.json"))]
            keys = ("episode", "initial_row", "goal_row")
            actual = [tuple(row[key] for key in keys) for row in rows]
            assert actual == [tuple(row[key] for key in keys) for row in bank]
            assert len(set(actual)) == len(bank)
            save_json(result_path, {"episodes": rows, "summary": summarize(rows),
                                    "evaluation_wall_seconds": time.perf_counter() - started})
            print(label, summarize(rows)["success"], flush=True)
        dist.barrier()
        return read(result_path)["summary"]

    @torch.inference_mode()
    def extract(self):
        folder = self.out / "embeddings"
        folder.mkdir(exist_ok=True)
        fingerprints = {"teacher": sha(self.teacher), "scratch": sha(self.scratch),
                        "replay_manifest": sha(self.replay / "validation.json"),
                        "dataset_revision": MANIFEST["dataset_revision"], "model": self.spec,
                        "goal_preprocessing": "Replay RGB and proprio, missing touch, zero action",
                        "evaluation_goal_preprocessing": "Archived RGB and matching archived proprio"}
        meta = folder / "metadata.json"
        if meta.exists() and read(meta) != fingerprints:
            raise ValueError("Frozen cache provenance changed")
        self.write(meta, fingerprints)
        started = time.perf_counter()
        paths = self.paths["train"] + self.paths["validation"]
        for index in range(self.rank, len(paths), self.size):
            path = paths[index]
            episode = int(path.stem.split("-")[-1])
            target = folder / f"{episode}.pt"
            with h5py.File(path) as file:
                sensory = file["sensory"]
                frames, commands = sensory_arrays(sensory), sensory["action"][:]
                scratch_inputs = histories(frames, commands, np.arange(len(commands) + 1), self.spec,
                                            self.stats["action"])
                teacher, scratch = [], []
                for start in range(0, len(commands) + 1, 32):
                    rows = slice(start, start + (1 if target.exists() else 32))
                    goal = visual_goal_inputs(sensory["pixels"][rows], frames["proprio"][rows],
                                              self.spec, self.device)
                    teacher.append(self.model(self.teacher).encode(goal).cpu())
                    scratch.append(self.model(self.scratch).encode({
                        key: torch.as_tensor(value[rows], device=self.device)
                        for key, value in scratch_inputs.items()}).cpu())
                    if target.exists():
                        saved = torch.load(target, weights_only=True)
                        for key, embedding in (("teacher", teacher[0]), ("scratch", scratch[0])):
                            torch.testing.assert_close(saved[key][:1], embedding, rtol=1e-3, atol=1e-4)
                        break
                if not target.exists():
                    save_checkpoint(target, {
                        "teacher": torch.cat(teacher), "scratch": torch.cat(scratch),
                        "episode": episode, "steps": torch.arange(len(commands) + 1),
                        "contact": torch.as_tensor(frames["tactile"][:, :, 2].max(1) > 0),
                        "pose": torch.as_tensor(file["diagnostics/replayed_state"][:, :5]),
                    })
        dist.barrier()
        self.write(folder / "timing.json", {"wall_seconds": time.perf_counter() - started,
                                           "allocated_gpus": 2})
        self.release_models()
        return {int(path.stem.split("-")[-1]): torch.load(
            folder / f"{path.stem.split('-')[-1]}.pt", weights_only=True) for path in paths}

    def datasets(self, kind, cache):
        datasets = []
        for split in ("train", "validation"):
            paths = self.paths[split]
            if kind == "adapter":
                entries = [cache[int(path.stem.split("-")[-1])] for path in paths]
                datasets.append(TensorDataset(*(torch.cat([entry[key] for entry in entries])
                                                for key in ("teacher", "scratch"))))
            else:
                datasets.append(CloningWindows(paths, cache, self.spec, self.stats["action"], self.horizon,
                                               explicit=kind == "bc-explicit"))
        return datasets

    def batch_error(self, model, batch, kind):
        if kind == "adapter":
            x, y = (item.to(self.device) for item in batch)
            errors = (model(x).float() - y).square()
            return errors.sum(), torch.full((), errors.numel(), device=self.device), None
        inputs, goal, actions, valid = batch
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        valid = valid.to(self.device)
        predictions = model(inputs, goal.to(self.device)).float()
        errors = (predictions - actions.to(self.device)).square().masked_fill(~valid[..., None], 0)
        counts = 2 * valid.sum(dim=0)
        return errors.sum(), counts.sum(), torch.stack((errors.sum(dim=(0, 2)), counts))

    @torch.no_grad()
    def validation_loss(self, model, data, kind, batch):
        model.eval()
        count = min(len(data) // 2, batch * (1 if self.args.smoke else 16))
        indices = np.linspace(0, len(data) - 1, 2 * count, dtype=int)[self.rank::2]
        loader = DataLoader(data, batch_size=batch, sampler=indices.tolist())
        total = torch.zeros(2, device=self.device)
        horizon = torch.zeros((2, self.horizon), device=self.device)
        for values in loader:
            error, denominator, per_horizon = self.batch_error(model, values, kind)
            total += torch.stack((error, denominator))
            if per_horizon is not None:
                horizon += per_horizon
        dist.all_reduce(total)
        dist.all_reduce(horizon)
        model.train()
        return (total[0] / total[1]).item(), [
            float(error / count) if count else None for error, count in horizon.T.cpu()
        ] if kind != "adapter" else None

    def train(self, kind, folder, cache):
        self.release_models()
        folder.mkdir(exist_ok=True)
        latest = folder / f"{kind}-latest.pt"
        steps = (2 if kind == "adapter" else 3) if self.args.smoke else (2000 if kind == "adapter" else 12000)
        snapshots = {1, steps} if self.args.smoke else (
            {500, 1000, 1500, 2000} if kind == "adapter" else {1000, 2000, 4000, 8000, 12000})
        if kind == "bc-explicit" and not self.args.smoke:
            snapshots.update((6000, 10000))
        global_batch = 8 if self.args.smoke else (
            256 if kind == "adapter" else self.cfg["training"]["batch_size"])
        batch = global_batch // self.size
        data, valid = self.datasets(kind, cache)
        metadata = {"training_windows": len(data), "validation_windows": len(valid), "global_batch": global_batch,
                    "rank_batch": batch, "world_size": self.size, "updates": steps, "seed": self.cfg["seed"],
                    "optimizer": "AdamW", "lr": 1e-3 if kind == "adapter" else 1e-4,
                    "weight_decay": 1e-4 if kind == "adapter" else 0.01}
        seed = self.cfg["seed"]
        torch.manual_seed(seed)
        bare = (adapter(self.spec["latent_dim"]) if kind == "adapter"
                else BehavioralCloning(self.spec, self.stats, self.horizon, explicit=kind == "bc-explicit")).to(self.device)
        if kind == "bc-explicit":
            metadata["goal_position_mean"] = bare.goal_mean.tolist()
            metadata["goal_position_scale"] = bare.goal_scale.tolist()
            metadata["parameter_count"] = sum(p.numel() for p in bare.parameters())
        self.write(folder / "training.json", metadata)
        if (folder / "complete.json").exists():
            return sorted(snapshots)
        model = DistributedDataParallel(bare, device_ids=[torch.cuda.current_device()] if self.device == "cuda" else None)
        optimizer = torch.optim.AdamW(model.parameters(), lr=metadata["lr"], weight_decay=metadata["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
        sampler = DistributedSampler(data, num_replicas=self.size, rank=self.rank, seed=seed, drop_last=True)
        loader = DataLoader(data, batch_size=batch, sampler=sampler, drop_last=True,
                            generator=torch.Generator().manual_seed(seed))
        step, best, elapsed, peak_bytes = 0, float("inf"), 0., [0, 0]
        if latest.exists():
            state = torch.load(latest, weights_only=True, map_location="cpu")
            assert state["metadata"] == metadata
            bare.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.random.set_rng_state(state["rng"][self.rank][0])
            if self.device == "cuda":
                torch.cuda.set_rng_state(state["rng"][self.rank][1])
            step, best, elapsed = state["step"], state["best"], state["wall_seconds"]
            peak_bytes = state["peak_gpu_bytes_by_rank"]
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        epoch, skip = divmod(step, len(loader))
        started = time.perf_counter()
        while step < steps:
            sampler.set_epoch(epoch)
            for index, values in enumerate(loader):
                if index < skip:
                    continue
                step += 1
                optimizer.zero_grad(set_to_none=True)
                mixed = kind != "adapter" and self.device == "cuda" and torch.cuda.is_bf16_supported()
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=mixed):
                    total, count, _ = self.batch_error(model, values, kind)
                global_count = count.detach().clone()
                dist.all_reduce(global_count)
                (total * self.size / global_count).backward()
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), self.cfg["training"]["gradient_clip"])
                optimizer.step()
                scheduler.step()
                if step == 1 or step % 250 == 0 or step in snapshots:
                    mse, horizon = self.validation_loss(bare, valid, kind, batch)
                    dist.all_reduce(total.detach())
                    wall = elapsed + time.perf_counter() - started
                    rng = (torch.random.get_rng_state(),
                           torch.cuda.get_rng_state() if self.device == "cuda" else None)
                    gathered = [None] * self.size
                    dist.all_gather_object(gathered, rng)
                    peak = [None] * self.size
                    dist.all_gather_object(peak, torch.cuda.max_memory_allocated() if self.device == "cuda" else 0)
                    peak_bytes = [max(a, b) for a, b in zip(peak_bytes, peak)]
                    if self.rank == 0:
                        if mse < best and kind == "adapter":
                            atomic_checkpoint(folder / "adapter-best-mse.pt", bare, step)
                        best = min(mse, best)
                        if step in snapshots:
                            atomic_checkpoint(folder / f"step-{step}.pt", bare, step)
                        save_json(folder / "metrics" / f"{step:05}.json", {
                            "update": step, "gradient_norm": gradient_norm.item(), "learning_rate": optimizer.param_groups[0]["lr"],
                            "train_mse": (total.detach() / global_count).item(),
                            "validation_mse": mse, "validation_mse_by_horizon": horizon,
                            "examples": step * global_batch, "wall_seconds": wall,
                            "gpu_hours": wall * (2 if self.device == "cuda" else 0) / 3600,
                            "peak_gpu_bytes_by_rank": peak_bytes})
                        save_checkpoint(latest, {"model": bare.state_dict(), "optimizer": optimizer.state_dict(),
                                                 "scheduler": scheduler.state_dict(), "rng": gathered,
                                                 "step": step, "best": best, "wall_seconds": wall,
                                                 "peak_gpu_bytes_by_rank": peak_bytes, "metadata": metadata})
                    dist.barrier()
                if step == steps:
                    break
            epoch, skip = epoch + 1, 0
        self.write(folder / "complete.json", {"updates": steps, "global_batch": global_batch})
        return sorted(snapshots)

    @torch.inference_mode()
    def goal_diagnostics(self, checkpoint, cache):
        if self.rank == 0:
            entries = [cache[int(path.stem.split("-")[-1])] for path in self.paths["validation"]]
            teacher, target, contact, pose = (
                torch.cat([entry[key][::8] for entry in entries])
                for key in ("teacher", "scratch", "contact", "pose"))
            transform = adapter(self.spec["latent_dim"]).eval()
            transform.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
            mapped = transform(teacher)
            constant = torch.cat([cache[int(path.stem.split("-")[-1])]["scratch"]
                                  for path in self.paths["train"]]).mean(0)
            latent = torch.cdist(mapped, mapped)
            pose = pose.float()
            block = torch.cdist(pose[:, 2:4], pose[:, 2:4])
            pusher = torch.cdist(pose[:, :2], pose[:, :2])
            angle = pose[:, 4, None] - pose[:, 4]
            angle = torch.atan2(angle.sin(), angle.cos()).abs()
            off_diag = torch.ones_like(latent, dtype=torch.bool).triu(1)
            nearby = off_diag & (pusher < 10)
            retrieval = torch.cdist(mapped, target).argmin(1) == torch.arange(len(target))
            def correlation(a, b):
                if len(a) < 2 or not a.std() or not b.std():
                    return None
                return torch.corrcoef(torch.stack((a, b)))[0, 1].item()
            report = {
                "mapped_variance": mapped.var(dim=0, unbiased=False).mean().item(),
                "constant_variance": 0.,
                "constant_mse": (constant - target).square().mean().item(),
                "constant_retrieval_top1": 1 / len(target),
                "mean_pairwise_distance": latent[off_diag].mean().item(),
                "block_position_distance_correlation": correlation(latent[off_diag], block[off_diag]),
                "nearby_pusher_orientation_correlation": correlation(latent[nearby], angle[nearby]),
                "samples": len(mapped),
            }
            for name, mask in (("all", torch.ones_like(contact)), ("contact", contact), ("no-contact", ~contact)):
                report[name] = {"samples": int(mask.sum()),
                                "mse": (mapped[mask] - target[mask]).square().mean().item() if mask.any() else None,
                                "retrieval_top1": retrieval[mask].float().mean().item() if mask.any() else None}
            save_json(self.out / "scratch-goal-adapter" / "goal-diagnostics.json", report)
        dist.barrier()

    def scratch_diagnostics(self, paths):
        path = paths[self.rank]
        output = self.out / "scratch-final" / f"{path.stem}-diagnostics.json"
        if not output.exists():
            diagnose(argparse.Namespace(runtime=self.args.runtime, source=self.args.source, replay=self.replay,
                                        split=self.root / "splits.json", output=output, checkpoint=path,
                                        teacher=None, config=self.args.config, device=self.device, mode="blind",
                                        batches=2 if self.args.smoke else 32,
                                        counterfactuals=1 if self.args.smoke else 12))
            result = read(output)
            variance = max(result["latent"]["latent_variance"], 1e-15)
            result["variance_normalized_horizon_mse"] = {
                key: [value / variance if value is not None else None for value in values]
                for key, values in result["horizon_mse"].items()}
            save_json(output, result)
        dist.barrier()

    def select(self, label, candidates, bank):
        screening = bank[:10]
        def evaluate(stage, rows, options):
            return [(candidate, self.evaluate(f"{label}/{stage}/{name}", rows, path, goal, execute, head))
                    for candidate in options for name, path, goal, execute, head in [candidate]]
        def order(pair):
            metrics = pair[1]
            return (-metrics["success"], metrics["final_combined_error"]["mean"],
                    metrics["final_block_orientation_error_rad"]["mean"], pair[0][0])
        ranked = sorted(evaluate("screen", screening, candidates), key=order)
        chosen = [candidate for candidate, _ in ranked[:3]]
        chosen.extend(candidate for candidate in candidates if candidate[0].startswith("final-") and candidate not in chosen)
        return min(evaluate("validation", bank, chosen), key=order)[0]

    def run(self):
        self.write(self.out / "suite-config.json", self.cfg)
        scratch_best = self.scratch.with_name("best.pt")
        for path, expected in ((scratch_best, 250), (self.scratch, 12000)):
            assert torch.load(path, map_location="cpu", weights_only=True, mmap=True)["step"] == expected
        original_hash = sha(self.scratch)
        banks = self.load_banks()
        validation = banks["validation"]
        for tag, path in (("step-250", scratch_best), ("step-12000", self.scratch)):
            for split in ("validation", "historical"):
                self.evaluate(f"scratch-final/{tag}/{split}", banks[split], path, "self")
        self.release_models()
        self.scratch_diagnostics((scratch_best, self.scratch))
        cache = self.extract()
        adapter_folder = self.out / "scratch-goal-adapter"
        adapter_steps = self.train("adapter", adapter_folder, cache)
        candidates = [(f"step-{step}", self.scratch, "adapter", 25, adapter_folder / f"step-{step}.pt")
                      for step in adapter_steps]
        candidates.append(("best-mse", self.scratch, "adapter", 25, adapter_folder / "adapter-best-mse.pt"))
        selected = self.select("scratch-goal-adapter/selection", candidates, validation)
        adapter_best = adapter_folder / "adapter-best-control.pt"
        if self.rank == 0:
            shutil.copyfile(selected[4], adapter_best)
        dist.barrier()
        assert sha(self.scratch) == original_hash and sha(self.teacher) == read(
            self.out / "embeddings/metadata.json")["teacher"]
        self.goal_diagnostics(adapter_best, cache)
        self.evaluate("scratch-goal-adapter/historical", banks["historical"], self.scratch,
                      "adapter", head=adapter_best)
        bc_folder = self.out / "behavioral-cloning"
        bc_steps = self.train("bc", bc_folder, cache)
        del cache
        candidates = [(f"{'final' if step == bc_steps[-1] else 'step'}-{step}-execute-{execute}",
                       bc_folder / f"step-{step}.pt", "bc", execute, None)
                      for step in bc_steps for execute in (1, 5, 10, 25)]
        selected_bc = self.select("behavioral-cloning/selection", candidates, validation)
        bc_best = bc_folder / "bc-best-control.pt"
        if self.rank == 0:
            shutil.copyfile(selected_bc[1], bc_best)
        dist.barrier()
        controllers = [
            ("fast-lewm", None, "vision", 25, None),
            ("teacher", self.teacher, "teacher", 25, None),
            ("scratch-self", self.scratch, "self", 25, None),
            ("scratch-adapter", self.scratch, "adapter", 25, adapter_best),
            ("bc-12k-matched", bc_folder / f"step-{bc_steps[-1]}.pt", "bc", 25, None),
            ("bc-selected", bc_best, "bc", selected_bc[3], None),
            ("bc-selected-matched", bc_best, "bc", 25, None),
        ]
        for name in ("curriculum", "abrupt", "fixed"):
            for suffix, checkpoint in (("", "latest.pt"), ("-mse-best", "best.pt")):
                controllers.append((name + suffix, self.root / f"{name}-42" / checkpoint, "teacher-goal", 25, None))
        self.release_models()
        for name, path, goal, execute, head in controllers:
            self.evaluate(f"shared-evaluation/validation/{name}", validation, path, goal, execute, head)
            self.evaluate(f"shared-evaluation/historical/{name}", banks["historical"], path, goal, execute, head)
            self.release_models()
        for execute in (1, 5, 10, 25):
            self.evaluate(f"behavioral-cloning/intervals/{execute}", validation, bc_best, "bc", execute)
        selected_jepa = {}
        for name in ("curriculum", "abrupt", "fixed"):
            candidates = {}
            for label in (name, f"{name}-mse-best"):
                path = self.out / "shared-evaluation" / "validation" / label / "measurements.json"
                summary = read(path)["summary"]
                candidates[label] = (-summary["success"], summary["final_combined_error"]["mean"],
                                     summary["final_block_orientation_error_rad"]["mean"])
            selected_jepa[name] = min(candidates, key=candidates.__getitem__)
        protocol = {"bank": banks["final"], "configuration": self.cfg,
                    "selected_jepa": selected_jepa,
                    "controllers": [{"name": name, "checkpoint": str(path), "goal": goal,
                                     "execute": execute, "head": str(head)}
                                    for name, path, goal, execute, head in controllers]}
        locked = self.out / "final-protocol.json"
        if locked.exists() and read(locked) != protocol:
            raise ValueError("Final protocol changed after locking")
        self.write(locked, protocol)
        for name, path, goal, execute, head in controllers:
            self.evaluate(f"shared-evaluation/final/{name}", banks["final"], path, goal, execute, head)
            self.release_models()
        if self.rank == 0:
            from .fair_report import report
            report(self.out, self.root)
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "runtime", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda":
        assert torch.cuda.device_count() == 2
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from datetime import timedelta
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo", timeout=timedelta(hours=12))
    try:
        Suite(args).run()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
