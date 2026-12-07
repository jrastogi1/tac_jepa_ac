"""Two independent frozen-controller workers over locked generalization manifests."""

import argparse
from datetime import timedelta
import hashlib
from importlib.metadata import version
import os
import shutil
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .evaluate import visual_goal_inputs
from .fair_baselines import BehavioralCloning, ChunkPolicy
from .followup import read
from .generalization_banks import build_banks
from .generalization_rollout import evaluate_episode, validate_physics
from .planning import Planner
from .source import save_json
from .teacher_cache import digest
from .train import load_model, save_checkpoint


def controllers(root, extended=False):
    if extended:
        result = {}
        for name in ("curriculum", "abrupt"):
            folder = root / "followup" / "extended_blind_training" / name
            path = folder / "step-21000.pt"
            if (folder / "complete.json").exists() and path.exists():
                complete = read(folder / "complete.json")
                if complete["updates"] != 21000 or complete["variant"] != name:
                    raise ValueError(f"Unexpected extended training metadata for {name}")
                cache = folder.parent.parent / "teacher-target-cache" / "verified.json"
                if not cache.exists():
                    raise ValueError("Missing verified continuation cache provenance")
                with (folder / "metrics.jsonl").open("rb") as stream:
                    stream.seek(max(0, (folder / "metrics.jsonl").stat().st_size - 4096))
                    last = stream.read().splitlines()[-1]
                import json
                metric = json.loads(last)
                if metric["step"] != 21000 or not metric.get("cached_teacher"):
                    raise ValueError(f"Expected completed cached training for {name}")
                result[f"{name}-21k"] = (path, "blind", 25, 21000)
        return result
    bc = root / "baseline-comparison" / "behavioral-cloning" / "step-12000.pt"
    return {
        "curriculum-12k": (root / "curriculum-42/latest.pt", "blind", 25, 12000),
        "abrupt-12k": (root / "abrupt-42/latest.pt", "blind", 25, 12000),
        "bc-12k-10": (bc, "bc", 10, 12000), "bc-12k-25": (bc, "bc", 25, 12000),
        "fast-lewm": (None, "vision", 25, None),
        "teacher": (root / "teacher-joint/best.pt", "full", 25, None),
    }


def lock(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Previously locked definition differs at {path}")
    else:
        save_json(path, payload)


class Generalization:
    def __init__(self, args):
        self.args, self.root, self.out = args, args.root.resolve(), args.output.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.rank = dist.get_rank()
        self.cfg = read(Path(__file__).with_name("config.json"))
        self.cfg["device"] = "cuda"
        if args.smoke:
            self.cfg["evaluation"].update(samples=12, elites=3, iterations=2)
        self.spec = self.cfg["model"]
        self.stats = read(self.root / "replay/validation.json")["normalization"]
        self.teacher_path = self.root / "teacher-joint/best.pt"
        self.source = h5py.File(args.source, "r", rdcc_nbytes=80 * 1024**2)
        self.goal_cache = {}
        self.models = {}
        self.fingerprints = {}

    def checkpoint_info(self, path, expected):
        fingerprint = path or self.args.runtime / "Fast-lewm_pusht_object.ckpt"
        if fingerprint not in self.fingerprints:
            update = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["step"] if path else None
            self.fingerprints[fingerprint] = {"path": str(fingerprint), "sha256": digest(fingerprint), "updates": update}
        info = self.fingerprints[fingerprint]
        if expected is not None and info["updates"] != expected:
            raise ValueError(f"Expected update {expected} at {path}, found {info['updates']}")
        return info

    def model(self, path, mode):
        if path not in self.models:
            started = time.perf_counter()
            if mode == "bc":
                model = BehavioralCloning(self.spec, self.stats, 25).cuda()
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
            else:
                model = load_model(self.args.runtime, self.cfg, self.stats, "cuda", path)
            self.models[path] = model.eval().requires_grad_(False)
            torch.cuda.synchronize()
            save_json(self.out / "model-loading" / f"{path.parent.name if path else 'fast-lewm'}-rank-{self.rank}.json",
                      {"checkpoint": str(path), "seconds": time.perf_counter() - started})
        return self.models[path]

    def banks(self):
        source_manifest = self.args.manifests / "conditions.json"
        if self.rank == 0 and not source_manifest.exists():
            build_banks(self.source, self.root, self.args.manifests.parent)
        dist.barrier()
        banks = read(source_manifest)
        if self.args.smoke:
            banks = {label: {**condition, "bank": condition["bank"][:2]} for label, condition in banks.items()}
        if self.rank == 0:
            lock(self.out / "protocol.json", {
                "manifest_sha256": digest(source_manifest), "smoke": self.args.smoke,
                "config": self.cfg, "normalization": self.stats, "stable_worldmodel": version("stable-worldmodel"),
                "pymunk": version("pymunk"), "source": str(self.args.source),
                "rng": "CEM seed = 42 + source episode",
                "object_only_success": "Block position error <20 and angular error <20 degrees",
            })
            assert version("stable-worldmodel") == "0.0.6"
        dist.barrier()
        return banks

    @torch.inference_mode()
    def encode_goals(self, conditions):
        goals = {goal["row"]: goal for condition in conditions.values() for row in condition["bank"]
                 for goal in row["goals"]}
        folder = (self.args.publish_to or self.out) / "goal-cache"
        folder.mkdir(exist_ok=True)
        teacher = self.checkpoint_info(self.teacher_path, None)
        vision = self.checkpoint_info(None, None)
        started = time.perf_counter()
        written = 0
        for index, (identifier, goal) in enumerate(sorted(goals.items())):
            if index % 2 != self.rank:
                continue
            path = folder / f"{identifier}.pt"
            if path.exists():
                continue
            if self.args.publish_to:
                raise ValueError(f"Missing locked goal embedding {path}")
            encoder = self.model(self.teacher_path, "full")
            native = self.model(None, "vision")
            image = self.source["pixels"][identifier]
            state = np.asarray(goal["state"], dtype=np.float32)
            proprio = state[[0, 1, 5, 6]]
            inputs = visual_goal_inputs(image[None], proprio[None], self.spec, "cuda")
            embedding = encoder.encode(inputs)
            visual = native.visual(inputs["pixels"])
            if written == 0:
                from .evaluate import make_goal
                reference = make_goal(self.source, {"episode": 0, "goal_row": identifier,
                                                    "goal_state": goal["state"]}, encoder, self.cfg,
                                      self.stats["action"], "full", self.root / "replay")
                torch.testing.assert_close(embedding, reference, rtol=0, atol=0)
            key = {"goal_state": goal["state"], "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                   "proprio": proprio.tolist(), "teacher_sha256": teacher["sha256"], "model": self.spec,
                   "preprocessing": "Archived goal RGB and pusher proprioception; one valid slot; missing tactile"}
            save_checkpoint(path, {"teacher": embedding.cpu(), "vision": visual.cpu(), "key": key,
                                   "vision_sha256": vision["sha256"]})
            written += 1
        save_json(self.out / "goal-cache" / f"timing-{os.environ.get('SLURM_JOB_ID', 'local')}-{self.rank}.json",
                  {"seconds": time.perf_counter() - started, "goals_written": written})
        dist.barrier()
        for identifier, goal in goals.items():
            entry = torch.load(folder / f"{identifier}.pt", weights_only=True)
            assert entry["key"]["goal_state"] == goal["state"] and entry["key"]["teacher_sha256"] == teacher["sha256"]
            assert entry["key"]["model"] == self.spec and entry["vision_sha256"] == vision["sha256"]
            self.goal_cache[identifier] = {key: entry[key].cuda() for key in ("teacher", "vision")}

    def condition(self, label, condition, name, controller, count=None):
        folder = self.out / label / name
        folder.mkdir(parents=True, exist_ok=True)
        path, mode, execute, update = controller
        checkpoint = self.checkpoint_info(path, update)
        cfg = {**self.cfg, "evaluation": {**self.cfg["evaluation"], "execute": execute}}
        bank = condition["bank"]
        manifest = {"checkpoint": checkpoint, "config": cfg, "mode": mode, "condition": condition,
                    "condition_hash": hashlib.sha256(repr(condition).encode()).hexdigest()}
        if self.rank == 0:
            lock(folder / "resolved.json", manifest)
        dist.barrier()
        assert read(folder / "resolved.json") == manifest
        result = folder / ("pilot.json" if count is not None else "measurements.json")
        existing = [result.exists() if self.rank == 0 else None]
        dist.broadcast_object_list(existing, src=0)
        if existing[0]:
            return
        started = time.perf_counter()
        model = self.model(path, mode)
        size = min(count, len(bank)) if count is not None else len(bank)
        sessions = set()
        for index in range(size * self.rank // 2, size * (self.rank + 1) // 2):
            episode_file = folder / f"row-{index:03}.json"
            row = bank[index]
            if episode_file.exists():
                saved = read(episode_file)
                assert saved["episode"] == row["episode"] and saved["initial_row"] == row["initial_row"]
                if saved.get("video"):
                    sessions.add(saved["success"])
                continue
            planner = (ChunkPolicy(model, execute, self.stats["action"]) if mode == "bc" else
                       Planner(model.backbone, cfg["prediction"], cfg["evaluation"], self.stats["action"],
                               row["seed"], "cuda"))
            embeddings = [self.goal_cache[goal["row"]]["vision" if mode == "vision" else "teacher"]
                          for goal in row["goals"]]
            video = folder / f"episode-{index:03}.mp4" if (
                index in (0, 1) or (label.startswith(("goal_switching/", "disturbances/")) and
                                    index % 10 == 0 and len(sessions) < 2)) else None
            output = evaluate_episode(self.source, model, embeddings, planner, cfg, self.stats, row,
                                      condition, "blind" if mode == "bc" else mode, video)
            if video:
                sessions.add(output["success"])
            assert 0 < output["episode_actions"] <= row["budget"]
            if not condition.get("sequence"):
                assert output["episode_actions"] == row["budget"]
            if condition.get("switch_action") and output["first_success_action"] is not None:
                assert output["first_success_action"] > condition["switch_action"]
            save_json(episode_file, {**output, "video": video is not None})
        dist.barrier()
        if self.rank == 0:
            rows = [read(folder / f"row-{index:03}.json") for index in range(size)]
            expected = [(row["episode"], row["initial_row"], row["goals"][-1]["row"]) for row in bank[:size]]
            measured = [(row["episode"], row["initial_row"], row["goal_row"]) for row in rows]
            assert measured == expected and len(set(measured)) == size
            wall = time.perf_counter() - started
            save_json(result, {"episodes": rows, "successes": sum(row["success"] for row in rows),
                               "n": size, "checkpoint": checkpoint, "manifest_hash": manifest["condition_hash"],
                               "wall_seconds_this_session": wall, "gpu_hours_this_session": 2 * wall / 3600,
                               "episode_wall_seconds_total": sum(row["wall_seconds"] for row in rows)})
            print(f"{label} {name} {result.stem}: {sum(row['success'] for row in rows)}/{size}", flush=True)
        dist.barrier()

    def parallel_extension(self, conditions):
        """Publish complete cells atomically, without touching primary workers' active cells."""
        target = self.args.publish_to.resolve()
        paths = controllers(self.root, extended=True)
        if len(paths) != 2:
            raise ValueError("Both completed and verified 21k checkpoints are required")
        # Start at the opposite end of the original job's extension order.
        # Nominal physics and nominal goal OOD are exact duplicate protocols.
        duplicate = "physics_shift/nominal"
        original = "goal_ood/nominal"
        assert conditions[duplicate] == conditions[original]
        skipped = []
        for name, spec in reversed(list(paths.items())):
            for label, condition in reversed(list(conditions.items())):
                if label == duplicate:
                    continue
                destination = target / label / name
                status = [destination.exists() if self.rank == 0 else None]
                dist.broadcast_object_list(status, src=0)
                if status[0]:
                    skipped.append(f"{label}/{name}")
                    continue
                self.condition(label, condition, name, spec)
                if self.rank == 0:
                    self.publish(self.out / label / name, destination)
                dist.barrier()
            if self.rank == 0:
                source = target / original / name
                destination = target / duplicate / name
                if (source / "measurements.json").exists() and not destination.exists():
                    staging = self.out / duplicate / name
                    staging.parent.mkdir(parents=True, exist_ok=True)
                    if not staging.exists():
                        shutil.copytree(source, staging, copy_function=os.link)
                    self.publish(staging, destination)
            dist.barrier()
        if self.rank == 0:
            save_json(self.out / "handoff.json", {"primary_cells_already_present": skipped,
                                                "published_results": str(target)})

    @staticmethod
    def publish(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        # A nonempty destination belongs to the primary allocation. Both jobs
        # retain isolated writes even if they reach a cell at the same time.
        if not destination.exists():
            try:
                source.rename(destination)
            except OSError:
                if not destination.exists():
                    raise

    def run(self):
        conditions = self.banks()
        if self.args.publish_to:
            published_protocol = read(self.args.publish_to / "protocol.json")
            assert published_protocol == read(self.out / "protocol.json")
            if not (self.args.publish_to / "physics-calibration.json").exists():
                raise ValueError("Primary physics calibration is required")
            self.encode_goals(conditions)
            self.parallel_extension(conditions)
            return
        calibration = self.out / "physics-calibration.json"
        if self.rank == 0 and not calibration.exists():
            full_manifest = read(self.args.manifests / "conditions.json")
            validate_physics(self.source, full_manifest["physics_shift/nominal"]["bank"], conditions,
                             calibration, self.args.smoke)
        dist.barrier()
        self.encode_goals(conditions)
        primary = controllers(self.root)
        provenance = self.out / "checkpoint-provenance.json"
        if self.rank == 0:
            lock(provenance, {key: self.checkpoint_info(path, expected)
                              for key, (path, _, _, expected) in primary.items()})
        dist.barrier()
        if not self.args.extended_only:
            primary_conditions = [(key, value) for key, value in conditions.items() if
                                  not (key.startswith("disturbances/") and key.endswith(("-10", "-40")))]
            secondary = [(key, value) for key, value in conditions.items() if (key, value) not in primary_conditions]
            if not self.args.smoke:
                for label, condition in primary_conditions:
                    self.condition(label, condition, "bc-12k-10", primary["bc-12k-10"], count=20)
            for label, condition in primary_conditions + secondary:
                for name, spec in primary.items():
                    if self.args.smoke and name not in ("bc-12k-10", "curriculum-12k") and label != "goal_ood/nominal":
                        continue
                    self.condition(label, condition, name, spec)
        # Availability is checked after the primary suite, without waiting on training.
        if not self.args.smoke:
            available = [list(controllers(self.root, extended=True)) if self.rank == 0 else None]
            dist.broadcast_object_list(available, src=0)
            extended = controllers(self.root, extended=True)
            for name in available[0]:
                for label, condition in conditions.items():
                    self.condition(label, condition, name, extended[name])
        if self.rank == 0:
            from .generalization_report import render
            render(self.root, self.out, conditions)
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "root", "source", "output", "manifests"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extended-only", action="store_true")
    parser.add_argument("--publish-to", type=Path)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 2
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=8), device_id=torch.device("cuda", rank))
    try:
        assert dist.get_world_size() == 2
        Generalization(args).run()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
