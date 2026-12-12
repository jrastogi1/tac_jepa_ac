"""Continue Standard BC from step 17,000 to step 26,000 and evaluate on pusht-expert-heldout."""

import argparse
import os
from pathlib import Path
import time

import h5py
import torch
from torch.utils.data import DataLoader, DistributedSampler

from .evaluate import make_goal
from .fair_baselines import BehavioralCloning, ChunkPolicy, CloningWindows
from .followup import read
from .generalization_rollout import evaluate_episode
from .source import save_json
from .train import load_model, save_checkpoint

RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    root = args.root.resolve()
    out = args.output.resolve()
    ckpt_dir = out / "checkpoints/standard-bc-26k"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = read(Path("benchmarks/tactile_pusht/config.json"))
    cfg["device"] = "cuda"
    stats = read(root / "replay/validation.json")["normalization"]

    model = BehavioralCloning(cfg["model"], stats, 25).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optim, factor=1.0)

    src_17k = root / "pusht-bc-17k/step-17000.pt"
    latest = ckpt_dir / "latest.pt"
    resume_path = latest if latest.exists() else src_17k
    state = torch.load(resume_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optim.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.random.set_rng_state(state["rng_cpu"])
    torch.cuda.set_rng_state(state["rng_cuda"])
    step = int(state["step"])
    elapsed = float(state.get("additional_seconds", 0.0)) if resume_path == latest else 0.0

    ids = read(root / "replay/validation.json")["episodes"]["train"][:(4 if args.smoke else 500)]
    cache = {ep: torch.load(root / "baseline-comparison/embeddings" / f"{ep}.pt", weights_only=True) for ep in ids}
    data = CloningWindows([root / "replay" / f"episode-{ep}.h5" for ep in ids], cache, cfg["model"], stats["action"], 25)
    batch = 4 if args.smoke else cfg["training"]["batch_size"]
    sampler = DistributedSampler(data, num_replicas=1, rank=0, seed=cfg["seed"], drop_last=True)
    loader = DataLoader(data, batch_size=batch, sampler=sampler, drop_last=True,
                        generator=torch.Generator().manual_seed(cfg["seed"]))

    target_step = step + 1 if args.smoke else 26000
    epoch, skip = divmod(step, max(1, len(loader)))
    started = time.perf_counter()
    model.train()
    cstate = None
    while step < target_step:
        sampler.set_epoch(epoch)
        for index, (inputs, goal, actions, valid) in enumerate(loader):
            if index < skip:
                continue
            inputs = {k: v.cuda() for k, v in inputs.items()}
            goal, actions, valid = goal.cuda(), actions.cuda(), valid.cuda()
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                predictions = model(inputs, goal).float()
                loss = (predictions - actions).square().masked_fill(~valid[..., None], 0).sum() / (2 * valid.sum())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
            optim.step()
            scheduler.step()
            step += 1
            if step % 500 == 0 or step == target_step:
                torch.cuda.synchronize()
                cstate = {
                    "model": model.state_dict(),
                    "optimizer": optim.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "rng_cpu": torch.random.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(),
                    "additional_seconds": elapsed + time.perf_counter() - started,
                }
                save_checkpoint(latest, cstate)
                print(f"standard-bc-26k step={step}/26000 loss={float(loss.detach()):.4f}", flush=True)
            if step >= target_step:
                break
        epoch += 1
        skip = 0

    if not args.smoke:
        save_checkpoint(ckpt_dir / "step-26000.pt", cstate)
        eval_dir = out / "evaluations/standard-bc-26k"
        eval_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        teacher = load_model(RUNTIME, cfg, stats, "cuda", root / "teacher-joint/best.pt").eval()
        bank = root / "pusht-expert-heldout"
        rows = read(bank / "bank.json")
        with h5py.File(bank / "trajectories.h5", "r") as ds:
            for row in rows:
                dest = eval_dir / f"episode-{row['episode']:03}.json"
                if dest.exists():
                    continue
                goal = make_goal(ds, row, teacher, cfg, stats["action"], "full", root / "replay")
                planner = ChunkPolicy(model, 10, stats["action"])
                item = {**row, "start": row["step"], "budget": 50, "seed": 42 + row["episode"],
                        "goals": [{"row": row["goal_row"], "state": row["goal_state"]}]}
                res = evaluate_episode(ds, model, [goal], planner, cfg, stats, item, {}, "blind")
                save_json(dest, res)
    save_json(ckpt_dir / "complete.json", {"step": step, "additional_seconds": elapsed + time.perf_counter() - started})


if __name__ == "__main__":
    main()
