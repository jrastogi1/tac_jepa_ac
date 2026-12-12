"""Extended continuations for LeWAM (12k->21k), BC-Flow (17k->26k), and DAgger-Flow (17k->26k)."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import time

import h5py
import numpy as np
import torch

from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization import lock
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest
from benchmarks.tactile_pusht.train import save_checkpoint

from .data import Replay
from .flow_imitation import (
    BATCH,
    BUDGET,
    EXECUTE,
    Expert,
    Offline,
    SOURCE,
    checkpoint as flow_ckpt,
    cpu_load,
    flow,
    new_model,
)
from .rollout import episode
from .train import model_for

RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht-lewam")


def eval_on_bank(model, bank_path, h5_path, out_dir, modes=("direct",), execute=5, smoke=False):
    rows = read(bank_path)
    if smoke:
        rows = rows[:2]
    with h5py.File(h5_path, "r") as ds:
        for mode in modes:
            folder = out_dir / f"{mode}-e{execute}"
            folder.mkdir(parents=True, exist_ok=True)
            for row in rows:
                dest = folder / f"episode-{row['episode']:03}.json"
                if not dest.exists():
                    res = episode(model, ds, row, mode, "blind", 42 + row["episode"], execute=execute, smoke=smoke)
                    save_json(dest, res)


def run_lewam_21k(root: Path, out: Path, smoke: bool = False):
    ckpt_dir = out / "checkpoints/lewam-21k"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(runtime=RUNTIME, root=root, smoke=smoke)
    teacher_path = root / "pusht-lewam-curriculum/checkpoints/teacher/multimodal/step-3000.pt"
    src_latest = root / "pusht-lewam-curriculum/checkpoints/student/curriculum/latest.pt"

    model = model_for(args)
    groups = [
        {"params": list(model.sensory.parameters()), "lr": 1e-4},
        {"params": [p for p in model.native.parameters() if p.requires_grad], "lr": 1e-5},
    ]
    optim = torch.optim.AdamW(groups, weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optim, factor=1.0)

    visual_cache = root / "pusht-lewam-curriculum/teacher_cache/visual"
    teacher_cache = root / "pusht-lewam-curriculum/teacher_cache/multimodal"
    train_replay = Replay(root / "replay", model, "train", smoke)
    validation = Replay(root / "replay", model, "validation", smoke)
    for d in (train_replay, validation):
        d.set_cache("visual", visual_cache)
        d.set_cache("teacher", teacher_cache)

    latest = ckpt_dir / "latest.pt"
    resume_path = latest if latest.exists() else src_latest
    state = torch.load(resume_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    optim.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.random.set_rng_state(state["rng_cpu"])
    torch.cuda.set_rng_state(state["rng_cuda"])
    begin = int(state["step"]) + 1
    prior_wall = float(state.get("wall_seconds", 0.0)) if resume_path == latest else 0.0

    # ConstantLR maintains constant factor=1.0 indefinitely; confirm nonzero lr
    assert all(g["lr"] > 0 for g in optim.param_groups)
    save_json(ckpt_dir / "resume_meta.json", {
        "source_checkpoint": str(src_latest),
        "source_step": 12000,
        "resumed_from": str(resume_path),
        "resumed_step": begin - 1,
        "lrs": [g["lr"] for g in optim.param_groups],
        "scheduler": "ConstantLR(factor=1.0)",
    })

    target_step = begin + 1 if smoke else 21000
    boundaries = {target_step} if smoke else {15000, 18000, 21000}
    batch_size = 4 if smoke else 64
    amp = torch.cuda.is_bf16_supported()
    total_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.train()

    for step in range(begin, target_step + 1):
        torch.manual_seed(42 + step * 13)
        tick = time.perf_counter()
        # 100% blind: spatial=0.0, drop=1.0 bypasses all current-state RGB loading/encoding
        batch = train_replay.batch(batch_size, 42 + step, 0.0, 1.0, "student", True)
        assert batch["visual"] is None
        load_seconds = time.perf_counter() - tick

        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, terms, _ = model.losses(batch, None, batch["teacher"], batch["visible"], "student", "curriculum")
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optim.step()
        scheduler.step()

        if step in boundaries or step % 100 == 0:
            torch.cuda.synchronize()
            wall = prior_wall + time.perf_counter() - total_start
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                torch.manual_seed(1729)
                val = validation.batch(4 if smoke else 64, 216, 0.0, 1.0, "student", True)
                vloss, vterms, vstate = model.losses(val, None, val["teacher"], val["visible"], "student", "curriculum", mask=0.0)
                matrix = vstate.flatten(0, 1).float()
                spectrum = torch.linalg.svdvals(matrix - matrix.mean(0)).square()
                prob = spectrum / spectrum.sum().clamp_min(1e-12)
                rank = torch.exp(-(prob * prob.clamp_min(1e-12).log()).sum())
            model.train()
            loss_metrics = {k: float(v.detach()) for k, v in terms.items()}
            record = {
                "step": step,
                "total": float(loss.detach()),
                **loss_metrics,
                "validation_total": float(vloss),
                **{f"validation_{k}": float(v) for k, v in vterms.items()},
                "validation_latent_variance": float(matrix.var(0, unbiased=False).mean()),
                "effective_rank": float(rank),
                "gradient_norm": float(grad),
                "realized_vision_dropout": 1.0 - float(batch["visible"].float().mean()),
                "data_loading_seconds": load_seconds,
                "wall_seconds": wall,
                "allocated_gpu_hours": wall / 3600.0,
                "samples_per_second": (step - 12000) * batch_size / max(wall, 1e-3),
            }
            save_json(ckpt_dir / "metrics" / f"{step:05}.json", record)
            cstate = {
                "model": model.state_dict(),
                "step": step,
                "wall_seconds": wall,
                "optimizer": optim.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_cpu": torch.random.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(),
            }
            save_checkpoint(latest, cstate)
            if step in boundaries:
                save_checkpoint(ckpt_dir / f"step-{step}.pt", {"model": cstate["model"], "step": step, "wall_seconds": wall})
            print(f"lewam-21k step={step}/21000 loss={record['total']:.4f} val={record['validation_total']:.4f}", flush=True)

    if not smoke:
        # Evaluate 15k, 18k, 21k on 50-ep validation bank
        val_bank = root / "baseline-comparison/banks/validation.json"
        for s in (15000, 18000, 21000):
            m = model_for(args, ckpt_dir / f"step-{s}.pt").eval()
            eval_on_bank(m, val_bank, SOURCE, out / "evaluations/lewam-validation" / f"step-{s}",
                         modes=("direct", "best_of_k", "grad"), execute=5, smoke=False)
        # Evaluate 21k on pusht-expert-heldout
        m21 = model_for(args, ckpt_dir / "step-21000.pt").eval()
        bank = root / "pusht-expert-heldout"
        eval_on_bank(m21, bank / "bank.json", bank / "trajectories.h5", out / "evaluations/lewam-21k",
                     modes=("direct", "best_of_k", "grad"), execute=5, smoke=False)
    save_json(ckpt_dir / "complete.json", {"step": target_step, "wall_seconds": prior_wall + time.perf_counter() - total_start})


def _extra_windows(expert: Expert, count: int = 300):
    """Sample fresh (ep, step) windows from offline replay episodes for rounds 5-7."""
    existing = {(w["episode"], w["step"]) for w in expert.windows}
    rng = np.random.default_rng(1642)
    extra = []
    ids = list(expert.offline.replay.ids)
    ep_offsets = expert.data["ep_offset"][:]
    ep_lens = expert.data["ep_len"][:]
    all_states = expert.data["state"][:]
    while len(extra) < count:
        for ep in rng.permutation(ids):
            first, length = int(ep_offsets[ep]), int(ep_lens[ep])
            step = int(rng.integers(length - 24))
            if (int(ep), step) in existing:
                continue
            existing.add((int(ep), step))
            start, end = first + step, first + step + 24
            extra.append({
                "episode": int(ep),
                "step": step,
                "initial_row": start,
                "goal_row": end,
                "state": all_states[start].tolist(),
                "goal_state": all_states[end].tolist(),
            })
            if len(extra) >= count:
                break
    return extra


def _load_round_samples(folder: Path, expected_windows):
    output = []
    times = dict(interactions=0, queries=0, expert_simulator_actions=0, expert_seconds=0.0, learner_seconds=0.0)
    for i, row in enumerate(expected_windows):
        payload = cpu_load(folder / f"episode-{i:03}.pt")
        assert payload["window"] == row
        samples = payload["samples"]
        for j in range(len(samples["actions"])):
            output.append({
                **{k: v[j].numpy() for k, v in samples.items() if k != "sensors"},
                "sensors": {k: v[j].numpy() for k, v in samples["sensors"].items()},
            })
        for key in times:
            times[key] += payload[key]
    return output, times


def run_flow_extend(root: Path, out: Path, mode: str, smoke: bool = False):
    assert mode in ("bc-flow", "dagger-flow")
    src_base = root / "pusht-flow-imitation-baselines"
    ckpt_dir = out / "checkpoints" / f"{mode}-26k"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    src_latest = src_base / "checkpoints" / mode / "latest.pt"

    model = new_model(root)
    optim = torch.optim.AdamW([{"params": model.sensory.parameters(), "lr": 1e-4},
                               {"params": [p for p in model.native.parameters() if p.requires_grad], "lr": 1e-5}],
                              weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optim, factor=1.0)
    data = Offline(root, model, smoke)

    latest = ckpt_dir / "latest.pt"
    resume_path = latest if latest.exists() else src_latest
    state = cpu_load(resume_path)
    model.load_state_dict(state["model"], strict=True)
    optim.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.random.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    step = int(state["step"])
    prior_seconds = float(state.get("train_seconds", 0.0)) if resume_path == latest else 0.0

    aggregate = []
    expert = None
    extra_windows = []
    if mode == "dagger-flow":
        expert = Expert(root, data)
        # Load rounds 1-4 from pusht-flow-imitation-baselines
        if smoke:
            rdir = src_base / "dagger_data/round-1"
            windows = expert.windows[20:21]
            samples, _ = _load_round_samples(rdir, windows)
            aggregate.extend(samples)
            extra_windows = _extra_windows(expert, count=1)
        else:
            for r in range(1, 5):
                rdir = src_base / "dagger_data" / f"round-{r}"
                windows = expert.windows[20 + (r - 1) * 100:20 + r * 100]
                samples, _ = _load_round_samples(rdir, windows)
                aggregate.extend(samples)
            extra_windows = _extra_windows(expert, count=300)
        rounds = ((5, step + 1),) if smoke else ((5, 20000), (6, 23000), (7, 26000))
    else:
        rounds = ((0, step + 1),) if smoke else ((0, 26000),)

    save_steps = {21000, 26000} if mode == "bc-flow" else {20000, 23000, 26000}
    tick = time.perf_counter()
    for round_num, end in rounds:
        if mode == "dagger-flow":
            rdir = out / "dagger_data" / "dagger-flow" / f"round-{round_num}"
            rdir.mkdir(parents=True, exist_ok=True)
            rwindows = extra_windows[(round_num - 5) * 100:(round_num - 4) * 100]
            if smoke:
                rwindows = rwindows[:1]
            for i, row in enumerate(rwindows):
                ep_path = rdir / f"episode-{i:03}.pt"
                if not ep_path.exists():
                    save_checkpoint(ep_path, expert.collect_episode(model, row, 42000 + round_num * 100 + i))
                    print(f"DAgger-Flow round {round_num} collection {i + 1}", flush=True)
            samples, times = _load_round_samples(rdir, rwindows)
            save_json(rdir / "complete.json", {**times, "valid_samples": len(samples), "labeled_chunks": len(samples)})
            aggregate.extend(samples)

        if step >= end:
            continue
        model.train()
        while step < end:
            step += 1
            torch.manual_seed(42 + step * 13)
            batch = data.batch(step, aggregate, 4 if smoke else BATCH)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                loss = flow(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            scheduler.step()
            if step % 500 == 0 or step == end or step in save_steps:
                torch.cuda.synchronize()
                elapsed = prior_seconds + time.perf_counter() - tick
                cstate = flow_ckpt(model, optim, scheduler, step, elapsed)
                save_checkpoint(latest, cstate)
                if step in save_steps or step == end:
                    save_checkpoint(ckpt_dir / f"step-{step}.pt", cstate)
                print(f"{mode}-26k step={step}/26000 loss={float(loss.detach()):.4f}", flush=True)

    if not smoke:
        m = new_model(root)
        m.load_state_dict(cpu_load(ckpt_dir / "step-26000.pt")["model"], strict=True)
        m.eval()
        bank = root / "pusht-expert-heldout"
        eval_on_bank(m, bank / "bank.json", bank / "trajectories.h5", out / "evaluations" / f"{mode}-26k",
                     modes=("direct",), execute=EXECUTE, smoke=False)
    save_json(ckpt_dir / "complete.json", {"step": step, "train_seconds": prior_seconds + time.perf_counter() - tick})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--task", choices=("lewam-21k", "bc-flow-26k", "dagger-flow-26k"), required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.task == "lewam-21k":
        run_lewam_21k(args.root.resolve(), args.output.resolve(), args.smoke)
    elif args.task == "bc-flow-26k":
        run_flow_extend(args.root.resolve(), args.output.resolve(), "bc-flow", args.smoke)
    else:
        run_flow_extend(args.root.resolve(), args.output.resolve(), "dagger-flow", args.smoke)


if __name__ == "__main__":
    main()
