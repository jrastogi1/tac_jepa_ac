"""Deterministic MSE-BC DAgger (0 -> 26k, 7 rounds) with 25-action expert replans."""

import argparse
from collections import deque
import os
from pathlib import Path
from types import SimpleNamespace
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler, default_collate

from benchmarks.tactile_lewam.rollout import native_camera, planner_for
from benchmarks.tactile_lewam.train import model_for as lewam_model_for

from .env import TactilePushT, restore, sensing
from .evaluate import SensoryHistory, visual_goal_inputs
from .fair_baselines import BehavioralCloning, ChunkPolicy, CloningWindows
from .followup import read
from .generalization_rollout import evaluate_episode
from .source import save_json
from .teacher_cache import digest
from .train import load_model, save_checkpoint

FAST_RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht")
LEWAM_RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht-lewam")
SOURCE = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/pusht_expert_train.h5")

ROUNDS = (8000, 11000, 14000, 17000, 20000, 23000, 26000)
SAVE_STEPS = {5000, 8000, 11000, 12000, 14000, 17000, 20000, 23000, 26000}
EVAL_STEPS = (12000, 17000, 26000)
BUDGET = 50
EXECUTE = 10
QUERY_INTERVAL = 5


class DeterministicExpert:
    """Qualified visual LeWAM teacher generating 25-action targets via 5x5 replans."""

    def __init__(self, root: Path, cfg: dict, stats: dict, replay_ids):
        self.expert_path = root / "pusht-lewam-curriculum/checkpoints/teacher/multimodal/step-3000.pt"
        self.expert_model = lewam_model_for(SimpleNamespace(runtime=LEWAM_RUNTIME, root=root), self.expert_path).eval().requires_grad_(False)
        self.joint_teacher = load_model(FAST_RUNTIME, cfg, stats, "cuda", root / "teacher-joint/best.pt").eval().requires_grad_(False)
        self.data = h5py.File(SOURCE, "r")
        self.cfg = cfg
        self.stats = stats

        # Build 700 distinct (ep, step) training windows from the 500 replay episodes
        rng = np.random.default_rng(642)
        seen = set()
        self.windows = []
        ep_offsets = self.data["ep_offset"][:]
        ep_lens = self.data["ep_len"][:]
        all_states = self.data["state"][:]
        # First 500 windows (1 per episode, matching DAgger-Flow ordering)
        for ep in rng.permutation(replay_ids):
            first, length = int(ep_offsets[ep]), int(ep_lens[ep])
            step = int(rng.integers(length - 24))
            seen.add((int(ep), step))
            start, end = first + step, first + step + 24
            self.windows.append({
                "episode": int(ep), "step": step, "initial_row": start, "goal_row": end,
                "state": all_states[start].tolist(), "goal_state": all_states[end].tolist(),
            })
        # Additional 220 windows (for 20 qual + 700 collection = 720 total)
        while len(self.windows) < 720:
            for ep in rng.permutation(replay_ids):
                first, length = int(ep_offsets[ep]), int(ep_lens[ep])
                step = int(rng.integers(length - 24))
                if (int(ep), step) in seen:
                    continue
                seen.add((int(ep), step))
                start, end = first + step, first + step + 24
                self.windows.append({
                    "episode": int(ep), "step": step, "initial_row": start, "goal_row": end,
                    "state": all_states[start].tolist(), "goal_state": all_states[end].tolist(),
                })
                if len(self.windows) >= 720:
                    break

    @torch.no_grad()
    def _goals(self, row):
        rgb = self.data["pixels"][row["goal_row"]]
        expert_goal = self.expert_model.visual(torch.as_tensor(rgb[None], device="cuda"))
        goal_state = np.asarray(row["goal_state"], dtype=np.float32)
        bc_goal = self.joint_teacher.encode(visual_goal_inputs(rgb[None], goal_state[None, [0, 1, 5, 6]], self.cfg["model"], "cuda"))
        return bc_goal[0].cpu(), expert_goal

    @torch.no_grad()
    def collect_episode(self, learner: BehavioralCloning, row: dict, seed: int):
        bc_goal_cpu, expert_goal = self._goals(row)
        bc_goal = bc_goal_cpu.cuda()[None]
        action_norm = self.stats["action"]
        bc_mean = np.asarray(action_norm["mean"], dtype=np.float32)
        bc_scale = np.asarray(action_norm["scale"], dtype=np.float32)
        exp_norm = {"mean": self.expert_model.cfg["action_mean"], "scale": self.expert_model.cfg["action_std"]}

        bc_hist = SensoryHistory(self.cfg["model"]["history"], self.cfg["model"]["taxels"], action_norm, "cuda")
        exp_hist = SensoryHistory(8, 32, exp_norm, "cuda")
        env = TactilePushT(reset_camera=False)
        branch = TactilePushT(reset_camera=False)
        expert_time, rollout_time = 0.0, 0.0
        rows, commands = [], []
        learner_queue = deque()
        learner.eval()

        try:
            restore(env, row["state"], row["goal_state"], self.cfg["seed"], initial_velocity=False)
            obs = sensing(env)
            bc_hist.append(obs["tactile"], obs["proprio"], None)
            exp_hist.append(obs["tactile"], obs["proprio"], None)
            expert_planner = planner_for(self.expert_model, "best_of_k", seed, 24, QUERY_INTERVAL, False)
            prev_teacher = None

            for t in range(BUDGET):
                if t % QUERY_INTERVAL == 0:
                    b0 = time.perf_counter()
                    before = env._get_obs()
                    restore(branch, row["state"], row["goal_state"], self.cfg["seed"], initial_velocity=False)
                    for act in commands:
                        branch.step(act)
                    np.testing.assert_array_equal(branch._get_obs(), before)
                    np.testing.assert_array_equal(branch.ring.values, env.ring.values)

                    branch_exp_hist = SensoryHistory(8, 32, exp_norm, "cuda")
                    branch_exp_hist.entries.extend(exp_hist.entries)
                    branch_prev_teacher = prev_teacher

                    raw_chunks = []
                    valid_flags = []
                    terminated = False
                    for offset in (0, 5, 10, 15, 20):
                        rgb = self.data["pixels"][row["initial_row"]] if (t == 0 and offset == 0) else native_camera(branch)
                        visual = self.expert_model.visual(torch.as_tensor(rgb[None], device="cuda"))
                        cur_teacher = self.expert_model.fuse(branch_exp_hist.model_inputs(), visual)[0]
                        if offset == 0:
                            main_cur_teacher = cur_teacher
                        teacher_ctx = torch.stack((branch_prev_teacher if branch_prev_teacher is not None else cur_teacher, cur_teacher), dim=1)
                        pad = torch.tensor([[t == 0 and offset == 0, False]], device="cuda")
                        exp_steps = expert_goal.new_tensor([max(1.0, (24 - t - offset) / 5.0)])
                        exp_horizon = (exp_steps / self.expert_model.cfg["H_max"]).clamp(max=1.0)
                        chunk_norm = expert_planner._best_of_k(teacher_ctx, pad, expert_goal, exp_horizon, exp_steps)[0, :QUERY_INTERVAL]
                        assert chunk_norm.shape == (QUERY_INTERVAL, 2) and torch.isfinite(chunk_norm).all()
                        raw_chunk = (chunk_norm * self.expert_model.action_std + self.expert_model.action_mean).cpu().numpy()
                        raw_chunks.append(raw_chunk)
                        for act in raw_chunk:
                            b_obs, _, b_done, _, _ = branch.step(act)
                            branch_exp_hist.append(b_obs["tactile"], b_obs["proprio"], act)
                            valid_flags.append(not terminated)
                            if b_done:
                                terminated = True
                        branch_prev_teacher = cur_teacher

                    prev_teacher = main_cur_teacher
                    np.testing.assert_array_equal(env._get_obs(), before)
                    raw_25 = np.concatenate(raw_chunks, axis=0).astype(np.float32)
                    norm_25 = (raw_25 - bc_mean) / bc_scale
                    valid_25 = np.asarray(valid_flags, dtype=bool)
                    assert valid_25.any()
                    bc_in = {k: v[0].cpu() for k, v in bc_hist.model_inputs().items()}
                    rows.append({
                        "inputs": bc_in,
                        "goal": bc_goal_cpu,
                        "actions": torch.from_numpy(norm_25),
                        "valid": torch.from_numpy(valid_25),
                    })
                    expert_time += time.perf_counter() - b0

                b0 = time.perf_counter()
                if not learner_queue:
                    pred = learner(bc_hist.model_inputs(), bc_goal)[0, :EXECUTE].cpu().numpy()
                    learner_queue.extend(pred * bc_scale + bc_mean)
                act = learner_queue.popleft()
                obs, *_ = env.step(act)
                bc_hist.append(obs["tactile"], obs["proprio"], act)
                exp_hist.append(obs["tactile"], obs["proprio"], act)
                commands.append(act)
                rollout_time += time.perf_counter() - b0
        finally:
            env.close()
            branch.close()

        return {
            "samples": rows,
            "window": row,
            "seed": seed,
            "interactions": len(commands),
            "queries": len(rows),
            "expert_simulator_actions": 25 * len(rows),
            "valid_labeled_actions": int(sum(int(r["valid"].sum()) for r in rows)),
            "expert_seconds": expert_time,
            "learner_seconds": rollout_time,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--target", type=int, choices=(17000, 26000), default=26000)
    p.add_argument("--train-only", action="store_true")
    args = p.parse_args()

    root = args.root.resolve()
    out = args.output.resolve()
    ckpt_dir = out / "checkpoints/deterministic-dagger"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = read(Path("benchmarks/tactile_pusht/config.json"))
    cfg["device"] = "cuda"
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = cfg["seed"]
    stats = read(root / "replay/validation.json")["normalization"]

    ids = read(root / "replay/validation.json")["episodes"]["train"][:(4 if args.smoke else 500)]
    cache = {ep: torch.load(root / "baseline-comparison/embeddings" / f"{ep}.pt", weights_only=True) for ep in ids}
    offline_data = CloningWindows([root / "replay" / f"episode-{ep}.h5" for ep in ids], cache, cfg["model"], stats["action"], 25)
    batch_size = 4 if args.smoke else cfg["training"]["batch_size"]

    torch.manual_seed(cfg["seed"])
    model = BehavioralCloning(cfg["model"], stats, 25).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optim, factor=1.0)

    latest = ckpt_dir / "latest.pt"
    step = 0
    prior_seconds = 0.0
    state = {}
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.random.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
        step = int(state["step"])
        prior_seconds = float(state.get("train_seconds", 0.0))

    # Stage 0: initial offline BC (0 -> 5000)
    sampler = DistributedSampler(offline_data, num_replicas=1, rank=0, seed=cfg["seed"], drop_last=True)
    loader = DataLoader(offline_data, batch_size=batch_size, sampler=sampler, drop_last=True,
                        generator=torch.Generator().manual_seed(cfg["seed"]))
    target_init = 2 if args.smoke else 5000
    epoch, skip = divmod(step, max(1, len(loader)))
    tick = time.perf_counter()
    model.train()
    while step < target_init:
        sampler.set_epoch(epoch)
        for index, (inputs, goal, actions, valid) in enumerate(loader):
            if index < skip:
                continue
            inputs = {k: v.cuda() for k, v in inputs.items()}
            goal, actions, valid = goal.cuda(), actions.cuda(), valid.cuda()
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                pred = model(inputs, goal).float()
                loss = (pred - actions).square().masked_fill(~valid[..., None], 0).sum() / (2 * valid.sum())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
            optim.step()
            scheduler.step()
            step += 1
            if step % 500 == 0 or step == target_init:
                torch.cuda.synchronize()
                cstate = {
                    "model": model.state_dict(), "optimizer": optim.state_dict(), "scheduler": scheduler.state_dict(),
                    "step": step, "rng_cpu": torch.random.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                    "train_seconds": prior_seconds + time.perf_counter() - tick,
                }
                save_checkpoint(latest, cstate)
                if step == target_init:
                    save_checkpoint(ckpt_dir / f"step-{step}.pt", cstate)
                print(f"deterministic-dagger init step={step}/{target_init} loss={float(loss.detach()):.4f}", flush=True)
            if step >= target_init:
                break
        epoch += 1
        skip = 0

    # Stages 1..7: DAgger collection & 50/50 mixed training
    prior_seconds = float(state.get("train_seconds", prior_seconds))
    tick = time.perf_counter()
    expert = DeterministicExpert(root, cfg, stats, ids)
    dagger_samples = []
    rounds = ((1, target_init + 2),) if args.smoke else tuple((i, end) for i, end in enumerate(ROUNDS, 1) if end <= args.target)
    offline_rng = np.random.default_rng(4200 + target_init + seed - 42)
    if state.get("sampler_rng") is not None:
        offline_rng.bit_generator.state = state["sampler_rng"]
    elif step > target_init:
        half = batch_size // 2
        for number, end in rounds:
            start = target_init if number == 1 else rounds[number - 2][1]
            for _ in range(max(0, min(step, end) - start)):
                offline_rng.integers(0, len(offline_data), size=half)
                offline_rng.integers(0, number * 100 * 10, size=batch_size - half)

    for round_num, end_step in rounds:
        rdir = out / "dagger_data/deterministic" / f"round-{round_num}"
        rdir.mkdir(parents=True, exist_ok=True)
        rwindows = expert.windows[20 + (round_num - 1) * 100:20 + round_num * 100]
        if args.smoke:
            rwindows = expert.windows[:1]
        times = dict(interactions=0, queries=0, expert_simulator_actions=0, valid_labeled_actions=0, expert_seconds=0.0, learner_seconds=0.0)
        for i, row in enumerate(rwindows):
            ep_path = rdir / f"episode-{i:03}.pt"
            if not ep_path.exists():
                save_checkpoint(ep_path, expert.collect_episode(model, row, 42000 + (seed - 42) * 100000 + round_num * 100 + i))
                if (i + 1) % 20 == 0 or args.smoke:
                    print(f"Deterministic DAgger round {round_num} collection {i + 1}/{len(rwindows)}", flush=True)
            payload = torch.load(ep_path, map_location="cpu", weights_only=True)
            dagger_samples.extend(payload["samples"])
            for k in times:
                times[k] += payload[k]
        save_json(rdir / "complete.json", {**times, "round_samples": len(rwindows) * 10, "cumulative_samples": len(dagger_samples)})

        if step >= end_step:
            continue
        model.train()
        half = batch_size // 2
        while step < end_step:
            step += 1
            torch.manual_seed(seed + step * 13)
            off_idx = offline_rng.integers(0, len(offline_data), size=half)
            dag_idx = offline_rng.integers(0, len(dagger_samples), size=batch_size - half)
            off_items = [offline_data[int(j)] for j in off_idx]
            dag_items = [dagger_samples[int(j)] for j in dag_idx]

            off_inputs, off_goal, off_actions, off_valid = default_collate(off_items)
            online = default_collate(dag_items)
            inputs = {k: torch.cat((v, online["inputs"][k])).cuda() for k, v in off_inputs.items()}
            goal = torch.cat((off_goal, online["goal"])).cuda()
            actions = torch.cat((off_actions, online["actions"])).cuda()
            valid = torch.cat((off_valid, online["valid"])).cuda()

            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                pred = model(inputs, goal).float()
                loss = (pred - actions).square().masked_fill(~valid[..., None], 0).sum() / (2 * valid.sum())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
            optim.step()
            scheduler.step()

            if step % 500 == 0 or step == end_step or step in SAVE_STEPS:
                torch.cuda.synchronize()
                cstate = {
                    "model": model.state_dict(), "optimizer": optim.state_dict(), "scheduler": scheduler.state_dict(),
                    "step": step, "rng_cpu": torch.random.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                    "train_seconds": prior_seconds + time.perf_counter() - tick,
                    "sampler_rng": offline_rng.bit_generator.state,
                }
                save_checkpoint(latest, cstate)
                if step in SAVE_STEPS or step == end_step:
                    save_checkpoint(ckpt_dir / f"step-{step}.pt", cstate)
                print(f"deterministic-dagger step={step}/{args.target} loss={float(loss.detach()):.4f}", flush=True)

    if not args.smoke and not args.train_only:
        bank = root / "pusht-expert-heldout"
        rows = read(bank / "bank.json")
        teacher = expert.joint_teacher
        with h5py.File(bank / "trajectories.h5", "r") as ds:
            for ev_step in (s for s in EVAL_STEPS if s <= args.target):
                ev_dir = out / "evaluations/deterministic-dagger" / f"step-{ev_step}"
                ev_dir.mkdir(parents=True, exist_ok=True)
                ev_model = BehavioralCloning(cfg["model"], stats, 25).cuda().eval()
                ev_model.load_state_dict(torch.load(ckpt_dir / f"step-{ev_step}.pt", map_location="cpu", weights_only=True)["model"])
                for row in rows:
                    dest = ev_dir / f"episode-{row['episode']:03}.json"
                    if dest.exists():
                        continue
                    g_rgb = ds["pixels"][row["goal_row"]][None]
                    g_st = np.asarray(row["goal_state"], dtype=np.float32)[None, [0, 1, 5, 6]]
                    goal = teacher.encode(visual_goal_inputs(g_rgb, g_st, cfg["model"], "cuda"))
                    planner = ChunkPolicy(ev_model, EXECUTE, stats["action"])
                    item = {**row, "start": row["step"], "budget": BUDGET, "seed": 42 + row["episode"],
                            "goals": [{"row": row["goal_row"], "state": row["goal_state"]}]}
                    res = evaluate_episode(ds, ev_model, [goal], planner, cfg, stats, item, {}, "blind")
                    save_json(dest, res)
    save_json(ckpt_dir / "complete.json", {"step": step, "train_seconds": prior_seconds + time.perf_counter() - tick})


if __name__ == "__main__":
    main()
