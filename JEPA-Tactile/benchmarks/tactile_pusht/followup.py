"""Resumable execution of the six prespecified Push-T follow-ups."""

import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

from .env import TactilePushT
from .evaluate import make_goal, rollout
from .planning import Planner
from .source import save_json
from .train import load_model, observations
from .windows import ReplayWindows


def read(path):
    return json.loads(Path(path).read_text())


def summarize(rows):
    result = {"n": len(rows), "successes": sum(r["success"] for r in rows)}
    result["success"] = 100 * result["successes"] / len(rows)
    for key in ("final_block_position_error", "final_block_orientation_error_rad",
                "final_combined_error", "min_combined_error", "initial_combined_error",
                "episode_actions", "planning_calls", "contact_fraction", "wall_seconds"):
        values = [r[key] for r in rows]
        result[key] = {"mean": float(np.mean(values)), "median": float(np.median(values))}
    losses = sum(r["contact_losses"] for r in rows)
    result["contact_losses"] = losses
    result["recovery"] = sum(r["contacts_recovered"] for r in rows) / losses if losses else None
    latency = [x for r in rows for x in r["planning_latency_seconds"]]
    result["plan_seconds"] = float(np.mean(latency))
    result["wall_seconds_total"] = sum(r["wall_seconds"] for r in rows)
    result["failure_categories"] = {
        flag: sum(flag in row["failure_categories"] for row in rows)
        for flag in sorted({flag for row in rows for flag in row["failure_categories"]})}
    with_contact = [row for row in rows if row["time_to_first_contact"] is not None]
    result["contacted"] = len(with_contact)
    result["success_after_contact"] = sum(row["success"] for row in with_contact)
    result["median_actions_to_contact"] = (float(np.median([row["time_to_first_contact"] for row in with_contact]))
                                            if with_contact else None)
    return result


def paired(a, b):
    keys = ("episode", "start_step", "goal_row")
    assert [tuple(r[k] for k in keys) for r in a] == [tuple(r[k] for k in keys) for r in b]
    delta = np.array([int(x["success"]) - int(y["success"]) for x, y in zip(a, b)])
    boot = np.random.default_rng(42).choice(delta, size=(10000, len(delta))).mean(1)
    return {"points": float(100 * delta.mean()), "ci95": (100 * np.quantile(boot, [.025, .975])).tolist(),
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum())}


def initialize_worker(args, gpu):
    global worker
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    source = h5py.File(args.source, "r", rdcc_nbytes=128 * 1024 * 1024)
    worker = Followup(args, source, is_worker=True)


def execute_worker(execute, method, arguments):
    worker.execute = execute
    worker.record.clear()
    result = getattr(worker, method)(*arguments)
    return result, worker.record


class Followup:
    def __init__(self, args, ds, pools=(), is_worker=False):
        self.args, self.ds = args, ds
        self.root, self.out = args.root.resolve(), args.output.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = read(args.config)
        self.cfg["device"] = args.device
        self.stats = read(self.root / "replay/validation.json")["normalization"]
        self.replay = self.root / "replay"
        self.val = read(self.root / "curriculum-42/validation/bank.json")
        assert self.val == read(self.root / "abrupt-42/validation/bank.json")
        self.teacher = self.root / "teacher-joint/best.pt"
        self.students = {name: self.root / f"{name}-42/best.pt" for name in ("curriculum", "abrupt")}
        self.goal_cache = {}
        self.pools, self.is_worker = pools, is_worker
        self.execute = 25
        self.record = {}
        if args.device == "cuda" and not pools and torch.cuda.device_count() != 1:
            raise ValueError("Follow-up requires exactly one visible CUDA GPU")

    def lock_bank(self, name, rows):
        path = self.out / "banks" / f"{name}.json"
        if path.exists() and read(path) != rows:
            raise ValueError(f"Bank changed on resume: {name}")
        save_json(path, rows)
        return rows

    def item(self, episode, step):
        initial = int(self.ds["ep_offset"][episode]) + int(step)
        goal = initial + self.cfg["evaluation"]["goal_offset"] - 1
        return dict(episode=int(episode), step=int(step), initial_row=initial, goal_row=goal,
                    state=self.ds["state"][initial].tolist(), goal_state=self.ds["state"][goal].tolist())

    def fresh(self):
        split = read(self.root / "splits.json")
        exclude = set().union(*(set(v) for v in split.values() if isinstance(v, list)))
        exclude.update(x["episode"] for x in read(self.root / "baseline/source-data.json")["official_evaluation_bank"])
        offset = self.cfg["evaluation"]["goal_offset"]
        lengths = self.ds["ep_len"][:]
        rng = np.random.default_rng(76131)
        rows = []
        for ep in rng.permutation(len(lengths)):
            if ep in exclude or lengths[ep] <= offset:
                continue
            item = self.item(ep, rng.integers(lengths[ep] - offset))
            if not TactilePushT.eval_state(None, np.asarray(item["goal_state"]), np.asarray(item["state"]))[0]:
                rows.append(item)
            if len(rows) == 100:
                return self.lock_bank("fresh-final", rows)
        raise ValueError("Fewer than 100 unused eligible expert episodes")

    def contact_banks(self):
        conditions = ("contact", "recent", "no-history")
        result = {key: [] for key in conditions}
        available = read(self.root / "replay/validation.json")["episodes"]["validation"]
        base_by_episode = {item["episode"]: item for item in self.val}
        for ep in available:
            base = base_by_episode.get(ep) or self.item(ep, 0)
            ep = base["episode"]
            with h5py.File(self.replay / f"episode-{ep}.h5") as file:
                touch = file["sensory/tactile"][:, :, 2].max(1) > 0
                states = file["diagnostics/replayed_state"][:]
            target = np.asarray(base["goal_state"])
            initial = np.asarray(base["state"])
            def difficulty(x, goal):
                return np.array([np.linalg.norm(x[:2] - goal[:2]), np.linalg.norm(x[2:4] - goal[2:4]),
                                 abs(math.remainder(x[4] - goal[4], math.tau)) * 20])
            limit = len(touch) - self.cfg["evaluation"]["goal_offset"]
            candidates = {key: [] for key in conditions}
            for t in range(7, limit):
                kind = "contact" if touch[t] else ("recent" if touch[t-7:t].any() else "no-history")
                item = self.item(ep, t)
                goal = np.asarray(item["goal_state"])
                if TactilePushT.eval_state(None, goal, states[t])[0]:
                    continue
                candidates[kind].append((float(np.linalg.norm(difficulty(states[t], goal) -
                                                              difficulty(initial, target))), item))
            for kind, rows in candidates.items():
                if rows and len(result[kind]) < 50:
                    item = min(rows, key=lambda x: x[0])[1]
                    result[kind].append({**item, "initialization": kind})
        result["contact-only"] = [{**x, "initialization": "contact-only"} for x in result["contact"]]
        return {key: self.lock_bank(key, rows) for key, rows in result.items()}

    def donor(self, bank, i):
        other = bank[(i + 1) % len(bank)]
        with h5py.File(self.replay / f"episode-{other['episode']}.h5") as f:
            obs = f["sensory"]
            start = min(max(1, other["step"] - 7), len(obs["proprio"]) - 8)
            end = min(len(obs["proprio"]), start + 58)
            cmd = obs["action"][start - 1:end - 1]
            scale = self.stats["action"]
            return {"tactile": obs["tactile"][start:end], "proprio": obs["proprio"][start:end],
                    "past_action": ((cmd - scale["mean"]) / scale["scale"]).astype(np.float32)}

    @torch.inference_mode()
    def run(self, label, ckpt, bank, mode="blind", ablation=None, reduced=False):
        if not bank:
            raise ValueError(f"No eligible episodes for {label}")
        path = self.out / label
        path.mkdir(parents=True, exist_ok=True)
        manifest = {"checkpoint": str(ckpt), "teacher": str(self.teacher), "mode": mode,
                    "ablation": ablation, "execution": self.execute, "bank": bank, "reduced": reduced,
                    "config": self.cfg}
        if (path / "resolved.json").exists() and read(path / "resolved.json") != manifest:
            raise ValueError(f"Evaluation definition changed for {label}")
        save_json(path / "resolved.json", manifest)
        if (path / "measurements.json").exists():
            result = read(path / "measurements.json")
            self.record[label] = result["summary"]
            return result
        cfg = json.loads(json.dumps(self.cfg))
        settings = cfg["evaluation"]
        settings["execute"] = self.execute
        if reduced:
            settings.update(samples=12, elites=3, iterations=2)
        device = cfg["device"]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = load_model(self.args.runtime, cfg, self.stats, device, ckpt).eval()
        goal_mode = "vision" if mode == "vision" else "full"
        if goal_mode not in self.goal_cache:
            goal_model = model if mode != "blind" else load_model(
                self.args.runtime, cfg, self.stats, device, self.teacher).eval()
            cached = {}
            if goal_mode == "full":
                previous = self.root / "curriculum-42/validation/goal-latents.pt"
                if previous.exists():
                    saved = torch.load(previous, weights_only=True, map_location=device)
                    if saved["bank"] != self.val or str(self.teacher) != read(
                            self.root / "curriculum-42/resolved.json")["teacher"]:
                        raise ValueError("Stored validation goals have different provenance")
                    if saved["goal_latents"].shape != (len(self.val), self.cfg["model"]["latent_dim"]):
                        raise ValueError("Stored validation goal shape changed")
                    cached = {row["goal_row"]: z for row, z in zip(self.val, saved["goal_latents"].split(1))}
            self.goal_cache[goal_mode] = (goal_model, cached)
        goal_model, cache = self.goal_cache[goal_mode]
        rows = []
        for i, item in enumerate(bank):
            rowpath = path / f"row-{i:03}.json"
            if rowpath.exists():
                rows.append(read(rowpath))
                continue
            key = item["goal_row"]
            if key not in cache:
                cache[key] = make_goal(self.ds, item, goal_model, cfg, self.stats["action"],
                                       goal_mode, self.replay)
            planner = Planner(model.backbone, cfg["prediction"], settings, self.stats["action"],
                              cfg["seed"] + item["episode"], device)
            donor = self.donor(bank, i) if (ablation or "").startswith("shuffle") else None
            video = path / f"episode-{i:03}.mp4" if i < 2 or (
                "smoke" not in label and len({r["video_category"] for r in rows if r.get("kept_video")}) < 4) else None
            row = rollout(self.ds, model, cache[key], item, cfg, self.stats["action"], planner,
                          mode, video=video, ablation=ablation, donor=donor)
            assert row["planning_calls"] == math.ceil(row["episode_actions"] / self.execute)
            row["video_category"] = ("recovered" if row["contacts_recovered"] else
                                     "unrecovered" if row["contact_losses"] else
                                     "success" if row["success"] else "failure")
            if video and i >= 2 and any(r.get("kept_video") and r["video_category"] == row["video_category"] for r in rows):
                video.unlink()
                video = None
            row["kept_video"] = bool(video)
            row["peak_gpu_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else 0
            save_json(rowpath, row)
            rows.append(row)
            print(label, i + 1, len(bank), row["success"], flush=True)
        result = {"episodes": rows, "summary": summarize(rows), "device": device,
                  "peak_gpu_bytes": max(r["peak_gpu_bytes"] for r in rows)}
        result["gpu_hours"] = result["summary"]["wall_seconds_total"] / 3600 if device == "cuda" else 0
        save_json(path / "measurements.json", result)
        self.record[label] = result["summary"]
        if not self.is_worker:
            save_json(self.out / "progress.json", self.record)
        return result

    def checkpoint(self, name, path):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        step = state["step"]
        metrics = self.root / f"{name}-42/metrics.jsonl"
        if step > 12000:
            metrics = self.out / f"extended_blind_training/{name}/metrics.jsonl"
        row = next((json.loads(line) for line in metrics.open() if json.loads(line)["step"] == step), {})
        return {"path": str(path), "update": step,
                "exclusively_blind": step - (9000 if name == "curriculum" else 0),
                "prediction_mse": row.get("validation_blind_prediction"), "alignment": row.get("alignment"),
                "gpu_hours": row.get("gpu_hours")}

    def choose(self, choices):
        return min(choices, key=lambda pair: (-pair[1]["summary"]["success"],
                    pair[1]["summary"]["final_combined_error"]["mean"],
                    pair[1]["summary"]["final_block_orientation_error_rad"]["mean"]))[0]

    def continue_training(self, name):
        parent = self.root / f"{name}-42"
        where = self.out / "extended_blind_training" / name
        if not (where / "complete.json").exists():
            subprocess.run([sys.executable, "-u", "-m", "benchmarks.tactile_pusht.train", name,
                            "--config", str(self.args.config), "--steps", "21000",
                            "--runtime", str(self.args.runtime), "--replay", str(self.replay),
                            "--output", str(where), "--gate", str(self.root / "student-gate.json"),
                            "--teacher", str(self.teacher), "--initialize", str(parent / "latest.pt"),
                            "--continue-from", str(parent / "latest.pt")], check=True)
        return where

    @torch.inference_mode()
    def teacher_diagnostics(self):
        path = self.out / "teacher_ablations/offline.json"
        if path.exists():
            return read(path)
        device = self.cfg["device"]
        teacher = load_model(self.args.runtime, self.cfg, self.stats, device, self.teacher).eval()
        data = ReplayWindows(self.replay, "validation")
        rng = np.random.default_rng(841)
        records = []
        for _ in range(16):
            batch = torch.utils.data.default_collate([data[int(i)] for i in rng.integers(len(data), size=8)])
            batch = {k: v.to(device) for k, v in batch.items()}
            x = observations(batch, 0)
            base = teacher.encode(x)
            visual = teacher.visual(x["pixels"])
            target = teacher.encode(observations(batch)).reshape(8, 6, -1)[:, 1:]
            action = batch["actions"]
            candidates = torch.stack([action.roll(i, 0) for i in range(8)], 1)
            def costs(z):
                pred = teacher.predict(z.repeat_interleave(8, 0), candidates.flatten(0, 1))
                return (pred[:, -1].reshape(8, 8, -1) - target[:, -1, None]).square().mean(-1)
            baseline = costs(base)
            for name in ("full", "tactile", "proprio", "both", "shuffle-tactile",
                         "shuffle-proprio", "shuffle-action", "vision"):
                changed = dict(x)
                if name.startswith("shuffle"):
                    key = {"shuffle-tactile": "tactile", "shuffle-proprio": "proprio",
                           "shuffle-action": "past_action"}[name]
                    changed[key] = x[key].roll(1, 0)
                    if key == "tactile":
                        changed["tactile_valid"] = x["tactile_valid"].roll(1, 0)
                if name == "vision":
                    changed.pop("pixels")
                z = teacher.encode(changed, tactile=name not in ("tactile", "both"),
                                   proprio=name not in ("proprio", "both"))
                mse = (teacher.predict(z, action) - target).square().mean(-1)
                score = costs(z)
                for i in range(8):
                    records.append(dict(condition=name, contact=bool(x["tactile"][i, -1, :, 2].any()),
                        l2=float((z[i] - base[i]).norm()),
                        relative=float((z[i] - base[i]).norm() / base[i].norm().clamp_min(1e-8)),
                        cosine=float(torch.nn.functional.cosine_similarity(z[i], base[i], dim=0)),
                        visual_norm=float(visual[i].norm()), residual_norm=float((base[i] - visual[i]).norm()),
                        residual_ratio=float((base[i] - visual[i]).norm() / visual[i].norm().clamp_min(1e-8)),
                        prediction_mse=mse[i][batch["prefix_valid"][i]].tolist(),
                        cost_change=float((score[i] - baseline[i]).abs().mean()),
                        action_changed=bool(score[i].argmin() != baseline[i].argmin())))
        save_json(path, records)
        return records

    def parallel(self, method, tasks):
        if not self.pools:
            return [getattr(self, method)(*args) for _, args in tasks]
        futures = [
            self.pools[i % len(self.pools)].submit(execute_worker, execute, method, args)
            for i, (execute, args) in enumerate(tasks)
        ]
        results = []
        for future in futures:
            result, records = future.result()
            self.record.update(records)
            save_json(self.out / "progress.json", self.record)
            results.append(result)
        return results

    def evaluations(self, arguments):
        return self.parallel("run", [(self.execute, args) for args in arguments])

    def extended_branch(self, name, end, val):
        self.run(f"extended_blind_training/{name}/validation/12000", end, val)
        self.goal_cache.clear()
        if self.args.device == "cuda":
            torch.cuda.empty_cache()
        where = self.continue_training(name)
        candidates = []
        for step in range(13500, 21001, 1500):
            path = where / f"step-{step}.pt"
            self.run(f"extended_blind_training/{name}/screen/{step}", path, val[:15])
            if step in (15000, 18000, 21000):
                result = self.run(f"extended_blind_training/{name}/validation/{step}", path, val)
                candidates.append((path, result))
        return end, where / "step-21000.pt", self.choose(candidates)

    def execute_suite(self):
        val = self.lock_bank("validation", self.val)
        final = self.fresh()
        active = {"vision": (None, "vision"), "teacher": (self.teacher, "full")}
        active.update({name: (path, "blind") for name, path in self.students.items()})
        for name, expected in (("curriculum", 10500), ("abrupt", 9250)):
            if self.checkpoint(name, self.students[name])["update"] != expected:
                raise ValueError(f"Unexpected MSE-selected checkpoint for {name}")
        if self.args.smoke:
            for self.execute in (25, 10, 5, 1):
                for name, path in self.students.items():
                    self.run(f"smoke/{name}-{self.execute}", path, val[:1], reduced=True)
            return
        intervals = (25, 10, 5, 1)
        self.parallel("run", [
            (interval, (f"replanning/smoke/{name}-{interval}", ckpt, val[:5]))
            for interval in intervals for name, ckpt in self.students.items()
        ])
        one = sum(self.record[f"replanning/smoke/{name}-1"]["wall_seconds_total"] for name in self.students)
        save_json(self.out / "replanning/projection.json", {"interval_1_seconds_for_100_episodes": 10 * one})
        print(f"Projected interval-1 validation time: {10 * one:.1f} seconds", flush=True)
        self.parallel("run", [
            (interval, (f"replanning/{name}-{interval}", ckpt, val))
            for interval in intervals for name, ckpt in self.students.items()
        ])
        self.execute = max(intervals, key=lambda interval: (
            sum(self.record[f"replanning/{name}-{interval}"]["success"] for name in self.students), interval))
        save_json(self.out / "replanning/selected.json", {"common": self.execute, "individual": {
            name: max(intervals, key=lambda i: (self.record[f"replanning/{name}-{i}"]["success"], i))
            for name in self.students}})
        for condition, bank in {"standard": val, **self.contact_banks()}.items():
            controllers = [(name, *active[name]) for name in ("teacher", *self.students)]
            self.evaluations([
                (f"contact_initialized/{stage}{condition}/{name}", ckpt, rows, mode)
                for stage, rows in (("smoke/", bank[:3]), ("", bank))
                for name, ckpt, mode in controllers
            ])
        old_end, selected, inventory = {}, {}, {}
        for name, ckpt in self.students.items():
            end = ckpt.with_name("latest.pt")
            old_end[name] = end
            paths = [ckpt, end]
            inventory[name] = [self.checkpoint(name, path) for path in paths]
            if inventory[name][1]["update"] != 12000:
                raise ValueError("Missing final 12k checkpoint")
            screens = [(f"checkpoint_selection/screen/{name}/{info['update']}", path, val[:15])
                       for path, info in zip(paths, inventory[name])]
            full = [(f"checkpoint_selection/validation/{name}/{info['update']}", path, val)
                    for path, info in zip(paths, inventory[name])]
            self.evaluations(screens)
            candidates = list(zip(paths, self.evaluations(full)))
            selected[name] = self.choose(candidates)
            active[f"{name}-control-selected"] = (selected[name], "blind")
        save_json(self.out / "checkpoint_selection/manifest.json", {"available": inventory,
                  "selected": {k: self.checkpoint(k, v) for k, v in selected.items()},
                  "unavailable": "Original stage videos and metrics exist at earlier updates; only best.pt and latest.pt contain weights."})
        shared = {}
        for name, (ckpt, mode) in active.items():
            shared.setdefault(str(ckpt), (f"shared_bank/validation/{name}", ckpt, val, mode))
        self.evaluations(list(shared.values()))
        ablations = ("full", "tactile", "proprio", "both", "shuffle-tactile",
                     "shuffle-proprio", "vision", "shuffle-action")
        self.evaluations([(f"teacher_ablations/{name}", self.teacher, val[:10], "full", name)
                          for name in ablations])
        self.teacher_diagnostics()
        self.report()
        extensions = self.parallel("extended_branch", [
            (self.execute, (name, end, val)) for name, end in old_end.items()
        ])
        for name, (end, last, best) in zip(old_end, extensions):
            active[f"{name}-12k"] = (end, "blind")
            active[f"{name}-21k"] = (last, "blind")
            active[f"{name}-extended-selected"] = (best, "blind")
        save_json(self.out / "shared_bank/final_protocol.json",
                  {"bank": final, "execution": self.execute, "config": self.cfg,
                   "controllers": {k: [str(p), mode] for k, (p, mode) in active.items()}})
        results, aliases = {}, {}
        by_path = {}
        final_tasks = {}
        for label, (ckpt, mode) in active.items():
            if str(ckpt) not in by_path:
                by_path[str(ckpt)] = label
                final_tasks[label] = (f"shared_bank/final/{label}", ckpt, final, mode)
            else:
                aliases[label] = by_path[str(ckpt)]
        results.update(zip(final_tasks, self.evaluations(list(final_tasks.values()))))
        results.update({label: results[original] for label, original in aliases.items()})
        save_json(self.out / "shared_bank/aliases.json", aliases)
        pairs = [("teacher", "curriculum"), ("teacher", "abrupt"), ("curriculum", "abrupt"),
                 ("curriculum-12k", "abrupt-12k"), ("curriculum-21k", "abrupt-21k"),
                 ("curriculum-21k", "abrupt-12k"), ("curriculum-21k", "curriculum-12k"),
                 ("abrupt-21k", "abrupt-12k")]
        comparisons = {f"{a} minus {b}": paired(results[a]["episodes"], results[b]["episodes"]) for a,b in pairs}
        save_json(self.out / "comparison/paired.json", comparisons)
        outcomes = []
        for t, c, a in zip(*(results[name]["episodes"] for name in ("teacher", "curriculum", "abrupt"))):
            outcomes.append({"episode": t["episode"], "teacher": t["success"],
                             "curriculum": c["success"], "abrupt": a["success"]})
        save_json(self.out / "comparison/episode-outcomes.json", outcomes)
        self.report(comparisons, results)

    def report(self, comparisons=None, final=None):
        from .followup_report import render
        render(self.out, self.record, comparisons, final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("runtime", "source", "root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        pools = []
        if args.device == "cuda" and os.environ.get("PUSHT_FOLLOWUP_GPUS") == "2":
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if len(visible) != 2 or len(set(visible)) != 2 or not all(visible):
                raise ValueError("Expected two distinct Slurm-assigned CUDA devices")
            for gpu in visible:
                pools.append(stack.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                    initializer=initialize_worker, initargs=(args, gpu))))
        source = stack.enter_context(h5py.File(args.source, "r", rdcc_nbytes=128 * 1024 * 1024))
        Followup(args, source, pools).execute_suite()
