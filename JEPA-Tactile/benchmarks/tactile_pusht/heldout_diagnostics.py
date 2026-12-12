"""Sharded diagnostic evaluation of the registered independent Push-T bank."""
import argparse
from functools import partial
import time
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from .followup import read
from .source import save_json

FAST_RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht")
LEWAM_RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht-lewam")
BLIND = (
    "standard-bc-e10", "fastlewm-curriculum-12k-cem", "fastlewm-curriculum-12k-bc-e10",
    "fastlewm-curriculum-21k-bc-e10", "lewam-direct-e5", "lewam-best_of_k-e5", "lewam-grad-e5",
)
VISUAL = ("fastlewm-teacher", "lewam-teacher")


def bank(root, out):
    from .heldout_contact import TactilePushT, audit_bank, build_contact
    from .teacher_cache import digest

    source = root / "truly-heldout-eval/bank.json"
    rows = read(source)
    assert [row["episode"] for row in rows] == list(range(100))
    env = TactilePushT(reset_camera=False)
    try:
        contact = [build_contact(row, env) for row in rows]
    finally:
        env.close()
    audit = audit_bank(contact, LEWAM_RUNTIME / "datasets/pusht.h5")
    manifest = {"source_sha256": digest(source), "audit": audit, "rows": contact}
    save_json(out / "contact-bank.json", manifest)


def fast_controller(root, name, cfg, stats, device):
    from .evaluate import Planner, make_goal
    from .fair_baselines import BehavioralCloning, ChunkPolicy
    from .generalization_rollout import evaluate_episode
    from .train import load_model

    teacher_path = root / "teacher-joint/best.pt"
    curriculum = root / "curriculum-42/latest.pt"
    teacher = name == "fastlewm-teacher"
    bc = name.endswith("-e10")
    mode = "full" if bc or teacher else "vision"
    artifacts = []
    if bc:
        goal_model = load_model(FAST_RUNTIME, cfg, stats, device, teacher_path).eval()
        model = BehavioralCloning(cfg["model"], stats, 25)
        if name == "standard-bc-e10":
            head = root / "baseline-comparison/behavioral-cloning/step-12000.pt"
            model.load_state_dict(torch.load(head, map_location="cpu", weights_only=True)["model"])
        else:
            extended = "21k" in name
            encoder = root / "followup/extended_blind_training/curriculum/step-21000.pt" if extended else curriculum
            head = root / "frozen-jepa-policy/training" / ("curriculum-21k" if extended else "curriculum-12k") / "step-12000.pt"
            state = torch.load(encoder, map_location="cpu", weights_only=True)["model"]
            model.encoder.load_state_dict({k: state[k] for k in model.encoder.state_dict()})
            model.head.load_state_dict(torch.load(head, map_location="cpu", weights_only=True)["model"])
            artifacts.append(encoder)
        model = model.eval().to(device)
        artifacts.extend((head, teacher_path))
    else:
        checkpoint = teacher_path if teacher else curriculum
        artifacts.append(checkpoint)
        model = goal_model = load_model(FAST_RUNTIME, cfg, stats, device, checkpoint).eval()

    def run(ds, row, budget):
        seed = 42 + row["episode"]
        goal = make_goal(ds, row, goal_model, cfg, stats["action"], mode, root / "replay")
        planner = (ChunkPolicy(model, 10, stats["action"]) if bc else
                   Planner(model.backbone, cfg["prediction"], cfg["evaluation"], stats["action"], seed, device))
        item = {**row, "start": row["step"], "budget": budget, "seed": seed,
                "goals": [{"row": row["goal_row"], "state": row["goal_state"]}]}
        return evaluate_episode(ds, model, [goal], planner, cfg, stats, item, {}, "full" if teacher else "blind")

    return run, artifacts


def lewam_controller(root, name, stats, device):
    from benchmarks.tactile_lewam.model import WorldAction, load_native
    from benchmarks.tactile_lewam.rollout import episode

    teacher = name == "lewam-teacher"
    checkpoint = root / "pusht-lewam-curriculum/checkpoints" / (
        "teacher/multimodal/step-3000.pt" if teacher else "student/curriculum/step-12000.pt")
    native, cfg = load_native(LEWAM_RUNTIME)
    model = WorldAction(native, cfg, stats)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    model = model.eval().requires_grad_(False).to(device)
    mode = "best_of_k" if teacher else name.split("-")[1]

    def run(ds, row, budget):
        return episode(model, ds, row, mode, "multimodal" if teacher else "blind",
                       42 + row["episode"], execute=5, budget=budget)

    return run, [checkpoint]


def decorate(result, row, budget, baseline):
    from .generalization_rollout import errors

    trace = result["trace"]
    object_flags = [(x["object"] if isinstance(x, dict) else x[1] < 20 and x[2] < np.pi / 9) for x in trace]
    if "failure_mode" not in result:
        initial_error = errors(np.asarray(row.get("contact_start", {}).get("state", row["state"])),
                               np.asarray(row["goal_state"]))
        farther = result["final_block_position_error"] > initial_error[1] + 1
        lost = any(object_flags) and not object_flags[-1]
        no_contact = result["time_to_first_contact"] is None
        orientation = any(x[1] < 20 for x in trace) and not any(object_flags)
        predicates = ((result["success"], "success"), (lost, "lost-object-success"),
                      (farther, "block-farther-away"), (orientation, "position-without-orientation"),
                      (no_contact, "no-contact"))
        result["failure_mode"] = next((label for flag, label in predicates if flag), "incomplete-manipulation")
        result["flags"] = {"no_contact": no_contact, "farther": farther, "object_success_lost": lost,
                           "official_success_lost": result["success"] and not trace[-1][-1]}
        result["native_plan_seconds"] = result["inference_seconds"]
        result["inference_seconds"] += result["timing"]["preprocessing"] + result["timing"]["encoder"]
    result["budget"] = budget
    result["initialization_actions"] = len(row.get("contact_start", {}).get("actions", ()))
    for label, field in (("official", "first_success_action"), ("object", "first_object_success_action")):
        first = result[field]
        result[f"{label}_success_by_budget"] = {str(n): bool(first and first <= n)
                                                 for n in (25, 50, 75, 100) if n <= budget}
    if baseline is not None and budget == 100:
        old = baseline["trace"]
        new = trace[:50]
        if isinstance(old[0], dict):
            old_state, new_state = ([x["state"] for x in part] for part in (old, new))
            old_action, new_action = ([x["action"] for x in part] for part in (old, new))
            result["prefix_match"] = {"state_exact": old_state == new_state, "action_exact": old_action == new_action,
                                     "max_state_delta": float(np.max(np.abs(np.asarray(old_state) - new_state)))}
        else:
            result["prefix_match"] = {"recorded_trace_exact": old == new,
                                     "max_error_delta": float(np.max(np.abs(np.asarray(old) - new)))}
    return result


@torch.inference_mode(mode=False)
def shard(root, out, condition, name, start, end, smoke):
    from .teacher_cache import digest
    from .generalization import lock

    source = root / "truly-heldout-eval"
    if condition == "expert":
        rows = read(out / "bank.json")
        dataset = out / "trajectories.h5"
    else:
        rows = read(out / "contact-bank.json")["rows"] if condition == "contact" else read(source / "bank.json")
        dataset = source / "heldout_100.h5"
    cfg = read(Path(__file__).with_name("config.json"))
    cfg["device"] = "cuda"
    stats = read(root / "replay/validation.json")["normalization"]
    torch.manual_seed(cfg["seed"])
    constructor = lewam_controller if name.startswith("lewam") else partial(fast_controller, cfg=cfg)
    run, checkpoints = constructor(root, name, stats=stats, device=cfg["device"])
    baseline = {} if condition in ("visual", "expert") else {
        row["episode"]: row for row in read(source / "results" / name / "measurements.json")["episodes"]}
    folder = out / "evaluations" / condition / name
    budget = 10 if smoke else (100 if condition == "extended" else 50)
    lock(folder / f"resolved-{start:03}.json", {"condition": condition, "controller": name, "budget": budget,
         "checkpoints": {str(path): digest(path) for path in checkpoints}, "episodes": [start, end],
         "seed": "42 + episode", "fastlewm_evaluation": cfg["evaluation"] if not name.startswith("lewam") else None,
         "lewam_horizon": "Original offset-minus-elapsed convention with native minimum of one latent step"})
    with h5py.File(dataset, "r") as ds:
        for row in rows[start:end]:
            index = row["episode"]
            path = folder / f"episode-{index:03}.json"
            if path.exists():
                continue
            result = run(ds, row, budget)
            save_json(path, decorate(result, row, budget, baseline.get(index)))
            print(condition, name, index, round(result["wall_seconds"], 3), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("task", choices=("bank", "shard"))
    p.add_argument("--condition", choices=("visual", "extended", "contact", "expert"))
    p.add_argument("--controller", choices=BLIND + VISUAL)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.task == "bank":
        bank(a.root, a.out)
    else:
        shard(a.root, a.out, a.condition, a.controller, a.start, a.end, a.smoke)


if __name__ == "__main__":
    main()
