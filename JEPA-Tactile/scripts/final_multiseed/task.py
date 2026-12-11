"""Run one training, preparation, or evaluation task of the PushT campaign."""
import argparse
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from benchmarks.tactile_lewam.data import build_cache
from benchmarks.tactile_lewam.extended_continuations import eval_on_bank
from benchmarks.tactile_lewam.flow_imitation import RUNTIME, SOURCE
from benchmarks.tactile_lewam.train import STUDENT_MASK, model_for, train
from benchmarks.tactile_pusht import bc_extend, deterministic_dagger as dagger
from benchmarks.tactile_pusht.evaluate import make_goal, visual_goal_inputs
from benchmarks.tactile_pusht.fair_baselines import BehavioralCloning, ChunkPolicy, Suite
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization import lock
from benchmarks.tactile_pusht.generalization_rollout import errors, evaluate_episode
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest
from benchmarks.tactile_pusht.train import load_model

CONFIG = Path("benchmarks/tactile_pusht/config.json")
BANKS = {
    "regular": ("pusht-expert-heldout", "trajectories.h5"),
    "ood": ("truly-heldout-eval", "heldout_100.h5"),
}
HISTORICAL = {
    "A": "lewam-curriculum-dagger-integration2k-15k/checkpoints/step-15000.pt",
    "B": "pusht-extended-training-dagger/checkpoints/deterministic-dagger/step-17000.pt",
    "D": "pusht-bc-17k/step-17000.pt",
    "E": "pusht-lewam-curriculum/checkpoints/student/curriculum/step-12000.pt",
    "F": "lewam-curriculum-dagger-12k/checkpoints/step-12000.pt",
}


def preparation(args):
    return (args.root / "pusht-lewam-curriculum" if args.seed == 42
            else args.campaign / f"seed-{args.seed}/preparation")


def checkpoint(args):
    if args.seed == 42 and args.method in HISTORICAL:
        return args.root / HISTORICAL[args.method]
    name = {
        "A": "checkpoints/step-15000.pt",
        "B": "checkpoints/deterministic-dagger/step-17000.pt",
        "C": "checkpoints/step-15000.pt",
        "D": "step-17000.pt",
        "E": "step-12000.pt",
        "F": "checkpoints/step-12000.pt",
    }
    return args.output / name[args.method]


def prepare(args):
    prep, historical = preparation(args), args.root / "pusht-lewam-curriculum"
    visual = historical / "teacher_cache/visual"
    integration = prep / "checkpoints/integration/multimodal"
    adaptation = prep / "checkpoints/teacher/multimodal"
    cache = prep / "teacher_cache/multimodal"
    args.runtime = RUNTIME
    if args.operation == "integration":
        train(args, "integration", "multimodal", integration, None, None, visual, None)
    elif args.operation == "teacher":
        train(args, "teacher", "multimodal", adaptation, integration / "step-2000.pt", None, visual, None)
    elif args.operation == "cache":
        teacher = adaptation / "step-3000.pt"
        build_cache(model_for(args, teacher).requires_grad_(False), args.root / "replay", cache, args.smoke, teacher)
    else:
        teacher = adaptation / "step-3000.pt"
        args.shared_rgb_store = historical / "rgb-store"
        train(args, "student", "curriculum", args.output, teacher, teacher, visual, cache)


def command(module, *arguments, distributed=False):
    launcher = [sys.executable, "-u"]
    if distributed:
        launcher += ["-m", "torch.distributed.run", "--standalone",
                     "--nproc_per_node", str(torch.cuda.device_count()), "--module"]
    else:
        launcher += ["-m"]
    subprocess.run([*launcher, module, *map(str, arguments)], check=True)


def curriculum(args):
    historical = args.root / "pusht-lewam-curriculum"
    flags = ["--preparation", preparation(args), "--seed", args.seed, "--collection-workers", 1,
             "--rgb-store", historical / "rgb-store", "--visual-cache", historical / "teacher_cache/visual"]
    prep = preparation(args)
    teacher = prep / "checkpoints/teacher/multimodal/step-3000.pt"
    initial = prep / "checkpoints/integration/multimodal/step-2000.pt" if args.method in "AC" else teacher
    if args.stage == -1:
        lock(args.output / "resolved.json", {
            "seed": args.seed, "teacher": str(teacher), "teacher_sha256": digest(teacher),
            "initial": str(initial), "initial_sha256": digest(initial),
            "teacher_cache": str(prep / "teacher_cache/multimodal"),
            "replay_sha256": digest(args.root / "replay/validation.json"),
            "updates": 15000 if args.method in "AC" else 12000,
            "collection_steps": [0, 1800, 3600, 5400, 7200, 9000],
            "masks": [list(mask) for mask in ([(1., 1.)] * 6 if args.method == "C" else STUDENT_MASK)],
            "episodes_per_round": 50, "rollout_actions": 50, "batch": 64, "offline_fraction": .5,
            "world_size": 4, "amp": "BF16 when supported", "learning_rates": [1e-4, 1e-5],
        })
    if args.method in "AC":
        flags += ["--integration-start"]
    if args.method == "C":
        flags += ["--abrupt"]
    common = [args.root, args.output, *flags]
    module = "benchmarks.tactile_lewam.curriculum_dagger"
    # The collector's one GPU inherits only the first slot. The historical
    # four-rank optimizer retains its rank-dependent sampling and SIGReg.
    if args.operation == "collect" and not (args.output / f"dataset/{'validation' if args.stage < 0 else f'stage-{args.stage + 1}'}/cache-manifest.json").exists():
        command(module, "collect", *common, "--stage", args.stage)
        command(module, "merge", *common, "--stage", args.stage)
    if args.operation == "curriculum":
        command(module, "train", *common, "--stage", args.stage, distributed=True)


def original_bc(args):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("nccl")
    try:
        args.config, args.device, args.source = CONFIG, "cuda", SOURCE
        args.runtime = dagger.FAST_RUNTIME
        suite = Suite(args)
        suite.cfg["seed"] = args.seed
        cache = {
            int(path.stem.split("-")[-1]): torch.load(
                args.root / "baseline-comparison/embeddings" / f"{path.stem.split('-')[-1]}.pt",
                weights_only=True, mmap=True,
            )
            for paths in suite.paths.values() for path in paths
        }
        suite.train("bc", args.output, cache)
    finally:
        torch.distributed.destroy_process_group()


@torch.inference_mode()
def deterministic_evaluation(args, bank, trajectories):
    cfg = read(CONFIG)
    cfg["device"] = "cuda"
    stats = read(args.root / "replay/validation.json")["normalization"]
    model = BehavioralCloning(cfg["model"], stats, 25).cuda().eval()
    model.load_state_dict(torch.load(checkpoint(args), map_location="cpu", weights_only=True)["model"])
    teacher = load_model(dagger.FAST_RUNTIME, cfg, stats, "cuda",
                         args.root / "teacher-joint/best.pt").eval()
    dest = args.output / "evaluations" / args.bank / "deterministic"
    rows = read(bank)
    with h5py.File(trajectories, "r") as ds:
        for row in rows[:2] if args.smoke else rows:
            result = dest / f"episode-{row['episode']:03}.json"
            if result.exists():
                continue
            if args.method == "D":
                goal = make_goal(ds, row, teacher, cfg, stats["action"], "full", args.root / "replay")
            else:
                rgb = ds["pixels"][row["goal_row"]][None]
                proprio = np.asarray(row["goal_state"], dtype=np.float32)[None, [0, 1, 5, 6]]
                goal = teacher.encode(visual_goal_inputs(rgb, proprio, cfg["model"], "cuda"))
            planner = ChunkPolicy(model, 10, stats["action"])
            item = {**row, "start": row["step"], "budget": 50, "seed": 42 + row["episode"],
                    "goals": [{"row": row["goal_row"], "state": row["goal_state"]}]}
            record = evaluate_episode(ds, model, [goal], planner, cfg, stats, item, {}, "blind")
            initial = errors(np.asarray(row["state"]), np.asarray(row["goal_state"]))
            record["initially_unsolved"] = bool(initial[1] >= 20 or initial[2] >= math.pi / 9)
            record["block_goal_progress"] = initial[1] - record["final_block_position_error"]
            save_json(result, record)


def evaluate(args):
    folder, source = BANKS[args.bank]
    bank, trajectories = args.root / folder / "bank.json", args.root / folder / source
    if args.method in "BD":
        deterministic_evaluation(args, bank, trajectories)
        name = "deterministic"
    else:
        args.runtime = RUNTIME
        model = model_for(args, checkpoint(args)).eval()
        eval_on_bank(model, bank, trajectories, args.output / "evaluations" / args.bank,
                     modes=(args.mode,), execute=5, smoke=args.smoke)
        name = f"{args.mode}-e5"
    records = args.output / "evaluations" / args.bank / name
    expected = read(bank)[:2] if args.smoke else read(bank)
    for row in expected:
        record = read(records / f"episode-{row['episode']:03}.json")
        if any(record[k] != row[k] for k in ("episode", "initial_row", "goal_row")):
            raise ValueError(f"Evaluation identity mismatch in {records}: {row}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation")
    p.add_argument("root", type=Path)
    p.add_argument("campaign", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("method")
    p.add_argument("--stage", type=int)
    p.add_argument("--bank", choices=BANKS)
    p.add_argument("--mode")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.output = args.campaign / f"seed-{args.seed}" / args.method
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.operation in ("integration", "teacher", "cache", "offline"):
        prepare(args)
    elif args.operation in ("collect", "curriculum"):
        curriculum(args)
    elif args.operation == "dagger":
        command("benchmarks.tactile_pusht.deterministic_dagger", args.root, args.output,
                "--target", 17000, "--seed", args.seed, "--train-only")
    elif args.operation == "bc-pretrain":
        original_bc(args)
    elif args.operation == "bc-continue":
        bc_extend.ROOT, bc_extend.OUT = args.root, args.output
        bc_extend.ORIGINAL = args.output
        bc_extend.train(seed=args.seed)
    elif args.operation == "evaluate":
        evaluate(args)
    elif args.operation == "checkpoint":
        path = checkpoint(args)
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        expected = 15000 if args.method in "AC" else 12000 if args.method in "EF" else 17000
        if state["step"] != expected or not state["model"]:
            raise ValueError(f"Invalid checkpoint {path}")
        save_json(args.output / "checkpoint.json", {"path": str(path), "step": expected,
                  "sha256": digest(path), "reused": args.seed == 42 and args.method in HISTORICAL})
    else:
        p.error(f"unknown operation {args.operation}")


if __name__ == "__main__":
    main()
