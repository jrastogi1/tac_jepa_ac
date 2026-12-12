"""Train abrupt LeWAM with two-GPU DDP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from queue import Queue

from scripts.final_multiseed.workflow import SEEDS, write

MODULE = "benchmarks.tactile_lewam.curriculum_dagger"
MODES = ("direct", "best_of_k", "grad")
BANKS = {"expert": ("pusht-expert-heldout", "trajectories.h5"),
         "ood": ("truly-heldout-eval", "heldout_100.h5")}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def lock(path, payload):
    if path.exists() and read(path) != payload:
        raise ValueError(f"Previously locked inputs changed in {path}")
    write(path, payload)


def preflight(root, reference, output, adapted):
    historical = root / "pusht-lewam-curriculum"
    provenance = read(reference / "provenance.json")
    replay_hash = digest(root / "replay/validation.json")
    if replay_hash != provenance["replay_manifest_sha256"]:
        raise ValueError("Replay manifest differs from the previous campaign")
    for folder, files in provenance["bank_sha256"].items():
        for name, expected in files.items():
            if digest(root / folder / name) != expected:
                raise ValueError(f"Evaluation bank changed: {folder}/{name}")
    configs = {}
    for seed in SEEDS:
        prep = historical if seed == 42 else reference / f"seed-{seed}/preparation"
        archived = read(reference / f"seed-{seed}/C/resolved.json")
        initial = prep / "checkpoints/integration/multimodal/step-2000.pt"
        teacher = prep / "checkpoints/teacher/multimodal/step-3000.pt"
        cache = prep / "teacher_cache/multimodal"
        hashes = {"initial_sha256": digest(initial), "teacher_sha256": digest(teacher)}
        cache_meta = read(cache / "provenance.json")
        ids = read(root / "replay/validation.json")["episodes"]
        expected_ids = ids["train"][:500] + ids["validation"][:100]
        if (any(hashes[key] != archived[key] for key in hashes)
                or cache_meta["teacher"] != hashes["teacher_sha256"]
                or cache_meta["replay_sha256"] != replay_hash
                or not (cache / "complete.json").exists()
                or not all((cache / f"{ep}.pt").is_file() for ep in expected_ids)):
            raise ValueError(f"Preparation or cache provenance mismatch for seed {seed}")
        if archived["masks"] != [[1., 1.]] * 6 or archived["updates"] != 15000:
            raise ValueError(f"Archived experiment configuration differs for seed {seed}")
        config = {**archived, "world_size": 2, "collection_workers": 2, "preparation": str(prep),
                  "reused_preparation": True, "allocation_gpus": 2}
        config.update(multimodal_student_adaptation_updates=3000 if adapted else 0)
        if adapted:
            config.update(updates=12000, initial=str(teacher), initial_sha256=hashes["teacher_sha256"])
        lock(output / f"seed-{seed}/resolved.json", config)
        configs[seed] = prep
    lock(output / "inputs.json", {"reference": str(reference), "provenance": provenance})
    return configs


def execute(root, reference, output, check_only, adapted):
    configs = preflight(root, reference, output, adapted)
    final_step = 12000 if adapted else 15000
    if check_only:
        return
    import fcntl
    allocation_lock = (output / ".worker.lock").open("a")
    fcntl.flock(allocation_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(gpu) != 2 or len(set(gpu)) != 2:
        raise ValueError(f"Expected two distinct allocated GPUs, got {gpu}")
    job = os.environ["SLURM_JOB_ID"]
    log_dir = output / "logs"
    log_dir.mkdir(exist_ok=True)
    historical = root / "pusht-lewam-curriculum"

    def call(seed, task, dest, label, devices, *flags, ddp=False, smoke=False):
        cmd = [sys.executable, "-u"]
        if ddp:
            cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", "--module", MODULE]
        else:
            cmd += ["-m", MODULE]
        cmd += [task, str(root), str(dest), "--abrupt", "--seed", str(seed),
                "--collection-workers", "2", "--preparation", str(configs[seed]),
                "--visual-cache", str(historical / "teacher_cache/visual"), *map(str, flags)]
        if not adapted:
            cmd += ["--integration-start"]
        if smoke:
            cmd += ["--smoke"]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)}
        print(f"{label} on {','.join(devices)}", flush=True)
        with (log_dir / f"{label}-{job}.log").open("a") as stream:
            subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def stage(seed, dest, i, smoke=False):
        name = f"{'smoke-' if smoke else ''}{seed}-stage-{i}"
        data = dest / "dataset" / ("validation" if i < 0 else f"stage-{i + 1}")
        if not (data / "cache-manifest.json").exists():
            with ThreadPoolExecutor(max_workers=2) as pool:
                workers = [pool.submit(call, seed, "collect", dest, f"{name}-worker-{j}", [gpu[j]],
                                       "--stage", i, "--worker", j, smoke=smoke) for j in range(2)]
                for worker in workers:
                    worker.result()
            call(seed, "merge", dest, f"{name}-merge", gpu[:1], "--stage", i, smoke=smoke)
        if i >= 0:
            step = (1 if smoke else (1800, 3600, 5400, 7200, 9000, final_step)[i])
            if not (dest / "checkpoints" / f"step-{step}.pt").exists():
                call(seed, "train", dest, f"{name}-train", gpu, "--stage", i, ddp=True, smoke=smoke)

    smoke = output / "smoke"
    if not (smoke / "complete.json").exists():
        stage(42, smoke, -1, smoke=True)
        stage(42, smoke, 0, smoke=True)
        call(42, "evaluate", smoke, "smoke-eval", gpu[:1], "--bank", "ood", "--mode", "best_of_k",
             "--eval-step", 1, smoke=True)
        write(smoke / "complete.json", {"passed": True, "gpus": 2})

    import torch
    evaluation = []
    for seed in SEEDS:
        dest = output / f"seed-{seed}"
        for i in range(-1, 6):
            stage(seed, dest, i)
        checkpoint = dest / f"checkpoints/step-{final_step}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if state["step"] != final_step or state["stage"] != 5:
            raise ValueError(f"Incomplete student checkpoint for seed {seed}")
        lock(dest / "training-complete.json", {"step": final_step, "checkpoint_sha256": digest(checkpoint),
                                               "optimization_seconds": state["optimization_seconds"]})
        evaluation.extend((seed, dest, bank, mode) for mode in ("grad", "best_of_k", "direct") for bank in BANKS)

    free = Queue()
    for device in gpu:
        free.put(device)

    def evaluate(cell):
        seed, dest, bank, mode = cell
        device = free.get()
        try:
            call(seed, "evaluate", dest, f"{seed}-{bank}-{mode}", [device], "--bank", bank, "--mode", mode)
        finally:
            free.put(device)

    # Start gradient cells first to keep the expensive evaluations off the tail.
    evaluation.sort(key=lambda cell: ("grad", "best_of_k", "direct").index(cell[-1]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(evaluate, evaluation))

    from .report import report
    report(root, output)
    write(output / "complete.json", {"seeds": list(SEEDS), "evaluation_cells": len(evaluation)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--adapted", action="store_true")
    args = parser.parse_args()
    execute(args.root, args.reference, args.output, args.check_only, args.adapted)
