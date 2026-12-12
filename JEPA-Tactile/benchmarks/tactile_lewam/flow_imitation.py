"""Architecture-matched blind action flow imitation and student-driven DAgger."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import h5py
import numpy as np
import torch

from benchmarks.tactile_pusht.env import TactilePushT, restore, sensing
from benchmarks.tactile_pusht.evaluate import SensoryHistory
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization import lock
from benchmarks.tactile_pusht.heldout_report import compare
from benchmarks.tactile_pusht.expert_report import summarize
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest
from benchmarks.tactile_pusht.train import save_checkpoint

from .data import Replay
from .rollout import episode, native_camera, planner_for
from .train import model_for

BATCH = 64
EXECUTE = 5
BUDGET = 50
ROUNDS = (8000, 11000, 14000, 17000)
TRAIN_STEPS = (5000, 12000, 17000)
RUNTIME = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht-lewam")
SOURCE = (Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/pusht_expert_train.h5")


def cpu_load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fixed_normalize(sensors, model):
    sensors = dict(sensors)
    for key in ("tactile", "proprio"):
        mean = getattr(model.sensory, f"{key}_mean").detach().cpu().numpy()
        scale = getattr(model.sensory, f"{key}_scale").detach().cpu().numpy()
        sensors[key] = (sensors[key] - mean) / scale
    return sensors


def new_model(root):
    torch.manual_seed(42)
    model = model_for(SimpleNamespace(runtime=RUNTIME, root=root), random=True)
    assert (model.cfg["num_actions_pred"], model.cfg["n_flow_steps"], model.cfg["history_stride"]) == (10, 8, EXECUTE)
    # State outputs have no consumers in the action objective.
    model.native.state_out.requires_grad_(False)
    return model


def flow(model, batch):
    history = model.fuse({key: value.flatten(0, 1) for key, value in batch["sensors"].items()},
                         mask=.12, normalized=True)[0].reshape(len(batch["actions"]), 2, -1)
    native = model.native
    action = batch["actions"]
    tau = native._sample_flow_time(len(action), native.flow_alpha_act, action.device)
    noise = torch.randn_like(action)
    mixed = torch.lerp(noise, action, tau[:, None, None].to(action.dtype))
    blank = history.new_zeros((len(action), native.n_clean_actions, native.action_raw_dim))
    pred, _ = native.forward_mot(history, batch["history_pad"], blank, mixed, None, tau, None,
                                 batch["goal"], batch["horizon"])
    return native._masked_mse(pred, action - noise, batch["valid_actions"])


class Offline:
    def __init__(self, root, model, smoke=False):
        self.replay = Replay(root / "replay", model, "train", smoke)
        cache = root / "pusht-lewam-curriculum/teacher_cache/visual"
        self.replay.set_cache("visual", cache)
        self.model = model
        self.frames = {}
        for ep, (sensor, action) in self.replay.frames.items():
            n = len(action)
            starts = np.arange(n)
            history = np.column_stack((np.where(starts < 5, starts, starts - 5), starts))
            indices = starts[:, None] + np.arange(10)
            padded = np.pad(action, ((0, 9), (0, 0)))
            self.frames[ep] = (fixed_normalize(sensor, model), padded[indices], indices < n, history)
        self.cache_manifest = cache / "provenance.json"

    def sample(self, rng, n):
        choices = rng.integers(len(self.replay.examples), size=n)
        rng.random(n)  # Preserve the original replay sampler's modality-dropout RNG position.
        rows = []
        for index in choices:
            ep, t = self.replay.examples[index]
            sensors, actions, valid, history = self.frames[ep]
            end = len(actions)
            h = min(int(rng.integers(1, 11)), max(1, (end - t) // 5))
            goal = t + min(5 * h, end - t)
            rows.append({"sensors": {k: v[history[t]] for k, v in sensors.items()},
                         "history_pad": np.array([t < 5, False]), "actions": actions[t],
                         "valid_actions": valid[t], "goal": self.replay.banks["visual"][ep][goal],
                         "horizon": np.float32(h / 10)})
        return rows

    def batch(self, step, aggregate=(), batch_size=BATCH):
        rng = np.random.default_rng(42 + step)
        count = batch_size // 2 if aggregate else batch_size
        rows = self.sample(rng, count)
        if aggregate:
            rows += [aggregate[i] for i in rng.integers(len(aggregate), size=batch_size - count)]
        def tensor(values):
            return torch.as_tensor(np.stack(values), device="cuda")
        return {**{key: tensor([r[key] for r in rows]) for key in rows[0] if key != "sensors"},
                "sensors": {key: tensor([r["sensors"][key] for r in rows]) for key in rows[0]["sensors"]}}


def checkpoint(model, optimizer, scheduler, step, seconds):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "step": step, "train_seconds": seconds,
            "cpu_rng": torch.random.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}


def session(root, out, name, stop, smoke=False):
    folder = out / "checkpoints" / name
    folder.mkdir(parents=True, exist_ok=True)
    model = new_model(root)
    optim = torch.optim.AdamW([{"params": model.sensory.parameters(), "lr": 1e-4},
                               {"params": [p for p in model.native.parameters() if p.requires_grad], "lr": 1e-5}],
                              weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optim, factor=1.)
    latest = folder / "latest.pt"
    initial = latest if latest.exists() else (
        out / "checkpoints/bc-flow/step-5000.pt" if name == "dagger-flow" else None)
    step, seconds = 0, 0.
    if initial:
        state = cpu_load(initial)
        model.load_state_dict(state["model"], strict=True)
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.random.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        step, seconds = state["step"], state["train_seconds"]
    complete = folder / f"complete-{stop}.json"
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if step >= stop:
        if not complete.exists():
            save_json(complete, {"updates": step, "training_seconds": seconds, "trainable_parameters": trainable})
        return
    data = Offline(root, model, smoke)
    if smoke:
        verify(root, model, data, out)
    expert = None
    if name == "dagger-flow":
        qualification = out / "configs/expert-qualification.json"
        if qualification.exists() and not read(qualification)["accepted"]:
            return
        expert = Expert(root, data)
        if not qualification.exists():
            try:
                result = expert.qualify()
                if result["accepted"]:
                    probe = expert.collect_episode(model, expert.windows[0], 42000)
                    result["branch_probe"] = {"queries": probe["queries"], "learner_interactions": probe["interactions"],
                                              "learner_state_unchanged_by_queries": True}
            except Exception as exc:
                result = {"accepted": False, "reason": f"{type(exc).__name__}: {exc}"}
            save_json(qualification, result)
            print("DAgger expert qualification", result["accepted"], flush=True)
            if not result["accepted"]:
                return
    aggregate = []
    blocks = ROUNDS if expert else (stop,)
    for round_number, end in enumerate(blocks, 1):
        if expert:
            aggregate.extend(expert.collect(model, out, round_number))
        if step >= end:
            continue
        model.train()
        tick = time.perf_counter()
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            scheduler.step()
            if step % 100 == 0 or step == end or step in TRAIN_STEPS:
                torch.cuda.synchronize()
                state = checkpoint(model, optim, scheduler, step, seconds + time.perf_counter() - tick)
                if step in TRAIN_STEPS or step == end:
                    save_checkpoint(folder / f"step-{step}.pt", state)
                save_checkpoint(latest, state)
                if step % 500 == 0 or step == end:
                    print(name, step, float(loss.detach()), flush=True)
        seconds += time.perf_counter() - tick
    save_json(complete, {"updates": step, "training_seconds": seconds, "trainable_parameters": trainable})


def verify(root, model, data, out):
    check_size = 32
    batch = data.batch(1, batch_size=check_size)
    raw = data.replay.batch(check_size, 43, drop=1., teacher=False)
    for key in ("actions", "valid_actions", "history_pad", "goal", "horizon"):
        torch.testing.assert_close(batch[key], raw[key], rtol=0, atol=0)
    model.eval()
    seed = 74
    norm = {k: v.flatten(0, 1) for k, v in batch["sensors"].items()}
    original = {k: v[:, :2].flatten(0, 1) for k, v in raw["sensors"].items()}
    torch.testing.assert_close(model.fuse(norm, normalized=True)[0], model.fuse(original)[0])
    torch.manual_seed(seed)
    history = model.fuse(norm, mask=.12, normalized=True)[0].reshape(check_size, 2, -1)
    target = history.new_zeros((check_size, 1, model.cfg["z_dim"]))
    native, _ = model.native.loss(history, batch["history_pad"], batch["actions"], batch["valid_actions"],
                                 target, raw["valid_state"], batch["goal"], batch["horizon"])
    torch.manual_seed(seed)
    with patch.object(model.native.encoder, "forward", side_effect=AssertionError("current-state vision")):
        optimized = flow(model, batch)
        torch.testing.assert_close(native, optimized, rtol=0, atol=0)
        probe = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for i in range(4):
            probe.zero_grad(set_to_none=True)
            flow(model, data.batch(i+2, batch_size=check_size)).backward()
            if i < 3:
                probe.step()
        for name, module in (("tactile", model.sensory.tactile_encoder), ("proprio", model.sensory.proprio_encoder),
                             ("action", model.native.action_out)):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()), name
        with patch.object(model.native, "predict_states", side_effect=AssertionError("dynamics planning")):
            actions = model.native.predict_actions(history.detach(), batch["history_pad"], batch["goal"], batch["horizon"])
            assert actions.shape == (check_size, 10, 2) and torch.isfinite(actions).all()
    teacher = model_for(SimpleNamespace(runtime=RUNTIME, root=root),
                        root / "pusht-lewam-curriculum/checkpoints/teacher/multimodal/step-3000.pt")
    for key, value in model.native.encoder.state_dict().items():
        torch.testing.assert_close(value, teacher.native.encoder.state_dict()[key], rtol=0, atol=0)
    assert not torch.equal(model.native.action_out[-1].weight, teacher.native.action_out[-1].weight)
    save_json(out / "configs/smoke.json", {"native_flow_loss_exact": True, "causal_cache_equivalent": True,
              "frozen_goal_encoder_exact": True, "sensory_and_action_gradients": True})


class Expert:
    """Use the qualified visual teacher as a goal-conditioned labeling oracle."""

    def __init__(self, root, offline, checkpoint=None):
        self.path = checkpoint or root / "pusht-lewam-curriculum/checkpoints/teacher/multimodal/step-3000.pt"
        self.model = model_for(SimpleNamespace(runtime=RUNTIME, root=root), self.path).eval().requires_grad_(False)
        self.offline = offline
        self.data = h5py.File(SOURCE, "r")
        rng = np.random.default_rng(642)
        self.windows = []
        for ep in rng.permutation(offline.replay.ids):
            first, length = (int(self.data[name][ep]) for name in ("ep_offset", "ep_len"))
            step = int(rng.integers(length - 24))
            start, end = first + step, first + step + 24
            self.windows.append({"episode": int(ep), "step": step, "initial_row": start,
                                 "goal_row": end, "state": self.data["state"][start].tolist(),
                                 "goal_state": self.data["state"][end].tolist()})

    def qualify(self):
        results = []
        for row in self.windows[:20]:
            outcome = episode(self.model, self.data, row, "best_of_k", "multimodal",
                              42 + row["episode"], execute=EXECUTE, budget=BUDGET)
            assert all(np.isfinite(step["action"]).all() for step in outcome["trace"])
            results.append({"episode": row["episode"], "official": outcome["success"],
                            "object_only": outcome["object_only_success"]})
        rate = float(np.mean([row["official"] for row in results]))
        return {"accepted": rate >= .70, "official_success": rate, "minimum": .70, "training_windows": results,
                "checkpoint": str(self.path), "sha256": digest(self.path),
                "expert": "existing qualified visual LeWAM best-of-K, two five-action replans in relabeling branch"}

    @torch.no_grad()
    def collect_episode(self, learner, row, seed, *, curriculum=None, environment_seed=42):
        action_norm = {"mean": learner.cfg["action_mean"], "scale": learner.cfg["action_std"]}
        history = SensoryHistory(8, 32, action_norm, "cuda")
        env = TactilePushT(reset_camera=False)
        branch = TactilePushT(reset_camera=False)
        expert_time, rollout_time = 0., 0.
        rows, commands, decision_frames = [], [], []
        collection_rng = torch.Generator(device="cuda").manual_seed(seed + 1) if curriculum is not None else None
        contacts, successes = [], []
        try:
            restore(env, row["state"], row["goal_state"], environment_seed, initial_velocity=False)
            obs = sensing(env)
            history.append(obs["tactile"], obs["proprio"], None)
            fixed_goal = self.offline.replay.banks["visual"][row["episode"]][row["step"] + 24]
            goal = torch.as_tensor(fixed_goal, device="cuda")[None]
            generator = torch.Generator(device="cuda").manual_seed(seed)
            expert_planner = planner_for(self.model, "best_of_k", seed, 24, EXECUTE, False)
            prior_sensor = prior_policy = prior_teacher = None
            learner.eval()
            for t in range(0, BUDGET, EXECUTE):
                begin = time.perf_counter()
                current = history.model_inputs()
                rgb = None
                if curriculum is not None:
                    rgb = self.data["pixels"][row["initial_row"]] if t == 0 else native_camera(env)
                policy_visual = None
                if curriculum is not None:
                    spatial, dropout = curriculum
                    if dropout < 1 and torch.rand((), device="cuda", generator=collection_rng).item() >= dropout:
                        policy_visual = learner.visual(torch.as_tensor(rgb[None], device="cuda"), spatial, collection_rng)
                current_policy = learner.fuse(current, policy_visual)[0]
                pad = torch.tensor([[t == 0, False]], device="cuda")
                steps = goal.new_tensor([max(1., (24 - t) / 5)])
                horizon = (steps / learner.cfg["H_max"]).clamp(max=1)
                policy_context = torch.stack((current_policy if prior_policy is None else prior_policy, current_policy), dim=1)
                plan = learner.native.predict_actions(policy_context, pad, goal, horizon, generator=generator)
                actions = (plan[0, :EXECUTE] * learner.action_std + learner.action_mean).cpu().numpy()
                rollout_time += time.perf_counter() - begin

                begin = time.perf_counter()
                before = env._get_obs()
                restore(branch, row["state"], row["goal_state"], environment_seed, initial_velocity=False)
                for action in commands:
                    branch.step(action)
                np.testing.assert_array_equal(branch._get_obs(), before)
                np.testing.assert_array_equal(branch.ring.values, env.ring.values)
                if rgb is None:
                    rgb = self.data["pixels"][row["initial_row"]] if t == 0 else native_camera(branch)
                visual = self.model.visual(torch.as_tensor(rgb[None], device="cuda"))
                current_teacher = self.model.fuse(current, visual)[0]
                teacher_context = torch.stack((current_teacher if prior_teacher is None else prior_teacher,
                                                current_teacher), dim=1)
                branch_history = SensoryHistory(8, 32, action_norm, "cuda")
                branch_history.entries.extend(history.entries)
                expert_pad = pad
                chunks = []
                for offset in (0, EXECUTE):
                    if offset:
                        branch_visual = self.model.visual(torch.as_tensor(native_camera(branch)[None], device="cuda"))
                        branch_current = self.model.fuse(branch_history.model_inputs(), branch_visual)[0]
                        teacher_context = torch.stack((current_teacher, branch_current), dim=1)
                        expert_pad = torch.zeros_like(pad)
                    expert_steps = goal.new_tensor([max(1., (24 - t - offset) / 5)])
                    expert_horizon = (expert_steps / self.model.cfg["H_max"]).clamp(max=1)
                    chunk = expert_planner._best_of_k(teacher_context, expert_pad, goal, expert_horizon, expert_steps)[0, :EXECUTE]
                    assert chunk.shape == (EXECUTE, 2) and torch.isfinite(chunk).all()
                    chunks.append(chunk)
                    for action in (chunk * learner.action_std + learner.action_mean).cpu().numpy():
                        observation, *_ = branch.step(action)
                        branch_history.append(observation["tactile"], observation["proprio"], action)
                target = torch.cat(chunks)
                assert np.isfinite(branch._get_obs()).all()
                np.testing.assert_array_equal(env._get_obs(), before)
                sensors = {key: torch.stack((value if prior_sensor is None else prior_sensor[key], value), dim=1)[0].cpu().numpy()
                           for key, value in current.items()}
                row_data = {"sensors": fixed_normalize(sensors, learner), "actions": target.cpu().numpy(),
                            "valid_actions": np.ones(10, bool), "history_pad": pad.cpu().numpy()[0],
                            "goal": fixed_goal, "horizon": np.float32(horizon.item())}
                if curriculum is not None:
                    decision_frames.append((current, current_teacher[0].cpu(), visual[0].cpu(), rgb.copy()))
                rows.append(row_data)
                prior_sensor, prior_policy, prior_teacher = current, current_policy, current_teacher
                expert_time += time.perf_counter() - begin

                begin = time.perf_counter()
                for action in actions:
                    obs, _, success, *_ = env.step(action)
                    if curriculum is not None:
                        contacts.append(bool(obs["tactile"][:, 2].any()))
                        successes.append(bool(success))
                    history.append(obs["tactile"], obs["proprio"], action)
                    commands.append(action)
                rollout_time += time.perf_counter() - begin
            if curriculum is not None:
                begin = time.perf_counter()
                current = history.model_inputs()
                rgb = native_camera(env)
                visual = self.model.visual(torch.as_tensor(rgb[None], device="cuda"))
                latent = self.model.fuse(current, visual)[0][0].cpu()
                decision_frames.append((current, latent, visual[0].cpu(), rgb.copy()))
                cache_seconds = time.perf_counter() - begin
        finally:
            env.close()
            branch.close()
        def stack(items):
            return torch.from_numpy(np.stack(items))
        result = {
            "samples": {**{k: stack([r[k] for r in rows]) for k in rows[0] if k != "sensors"},
                        "sensors": {k: stack([r["sensors"][k] for r in rows]) for k in rows[0]["sensors"]}},
            "window": row, "seed": seed, "learner_actions": stack(commands),
            "interactions": len(commands), "queries": len(rows), "expert_simulator_actions": 10 * len(rows),
            "expert_seconds": expert_time, "learner_seconds": rollout_time,
        }
        if curriculum is not None:
            result.update(
                decision_sensors={k: torch.cat([x[0][k].cpu() for x in decision_frames]) for k in decision_frames[0][0]},
                teacher=torch.stack([x[1] for x in decision_frames]),
                visual=torch.stack([x[2] for x in decision_frames]),
                rgb=stack([x[3] for x in decision_frames]),
                contacts=contacts, successes=successes, terminal_cache_seconds=cache_seconds,
            )
        return result

    def collect(self, model, out, number):
        folder = out / "dagger_data" / f"round-{number}"
        folder.mkdir(parents=True, exist_ok=True)
        windows = self.windows[20 + (number - 1) * 100:20 + number * 100]
        assert len(windows) == 100
        output = []
        times = dict(interactions=0, queries=0, expert_simulator_actions=0, expert_seconds=0., learner_seconds=0.)
        for i, row in enumerate(windows):
            path = folder / f"episode-{i:03}.pt"
            if not path.exists():
                save_checkpoint(path, self.collect_episode(model, row, 42000 + number * 100 + i))
                print("DAgger", number, "collection", i + 1, flush=True)
            payload = cpu_load(path)
            assert payload["window"] == row
            samples = payload["samples"]
            for j in range(len(samples["actions"])):
                output.append({**{key: value[j].numpy() for key, value in samples.items() if key != "sensors"},
                               "sensors": {key: value[j].numpy() for key, value in samples["sensors"].items()}})
            for key in times:
                times[key] += payload[key]
        save_json(folder / "complete.json", {**times, "valid_samples": len(output), "labeled_chunks": len(output)})
        return output


def evaluate(root, out, name, step, smoke=False):
    checkpoint_path = out / "checkpoints" / name / f"step-{step}.pt"
    if not checkpoint_path.exists():
        return
    model = new_model(root)
    model.load_state_dict(cpu_load(checkpoint_path)["model"], strict=True)
    model.eval()
    bank = root / "pusht-expert-heldout"
    rows = read(bank / "bank.json")
    folder = out / "evaluations" / name / f"step-{step}"
    lock(folder / "resolved.json", {"checkpoint": digest(checkpoint_path), "bank": digest(bank / "bank.json"),
         "actions": BUDGET, "execution_interval": EXECUTE, "chunk": 10, "flow_steps": 8, "seed": "42 + episode"})
    with h5py.File(bank / "trajectories.h5", "r") as ds:
        for row in rows[:1] if smoke else rows:
            path = folder / f"episode-{row['episode']:03}.json"
            if not path.exists():
                result = episode(model, ds, row, "direct", "blind", 42 + row["episode"], execute=EXECUTE)
                save_json(path, result)


def report(root, out):
    bank = root / "pusht-expert-heldout"
    windows = read(bank / "bank.json")
    existing = {"BC-MSE (12k)": "standard-bc-e10", "LeWAM direct (12k)": "lewam-direct-e5",
                "LeWAM best-of-K (12k)": "lewam-best_of_k-e5", "LeWAM gradient (12k)": "lewam-grad-e5"}
    results = {}
    for name, tag in existing.items():
        results[name] = [read(bank / "evaluations/expert" / tag / f"episode-{i:03}.json") for i in range(100)]
    meta = {}
    rounds = [read(path) for path in sorted((out / "dagger_data").glob("round-*/complete.json"))]
    for name in ("bc-flow", "dagger-flow"):
        for step in (12000, 17000):
            folder = out / "evaluations" / name / f"step-{step}"
            paths = sorted(folder.glob("episode-*.json"))
            if not paths:
                continue
            assert len(paths) == 100
            label = f"{name} ({step//1000}k)"
            results[label] = [read(path) for path in paths]
            state = cpu_load(out / "checkpoints" / name / f"step-{step}.pt")
            stage_rounds = rounds[:3 if step == 12000 else 4] if name == "dagger-flow" else []
            meta[label] = {"updates": step, "training_seconds": state["train_seconds"],
                           "training_gpu_hours": state["train_seconds"] / 3600,
                           "trainable_parameters": read(out / "checkpoints" / name / "complete-17000.json")["trainable_parameters"],
                           "extra_expert_queries": sum(item["queries"] for item in stage_rounds),
                           "additional_environment_interactions": sum(item["interactions"] for item in stage_rounds)}
    summaries = {}
    for name, rows in results.items():
        assert [(r["episode"], r["goal_row"]) for r in rows] == [(w["episode"], w["goal_row"]) for w in windows]
        summaries[name] = {**summarize(rows, windows), **meta.get(name, {})}
    paired = {}
    for step in (12, 17):
        bc, dagger = f"bc-flow ({step}k)", f"dagger-flow ({step}k)"
        pairs = [(bc, "BC-MSE (12k)"), (dagger, bc)]
        pairs += [(old, new) for old in list(existing)[1:] for new in (bc, dagger)]
        for left, right in pairs:
            if left in results and right in results:
                paired[f"{left} minus {right}"] = {field: compare(results[left], results[right], field)
                    for field in ("success", "object_only_success")}
    qualification = read(out / "configs/expert-qualification.json")
    save_json(out / "statistics.json", {"summaries": summaries, "paired": paired,
              "expert_qualification": qualification, "dagger_rounds": rounds})
    lines = ["# Architecture-matched blind flow imitation", "",
             "The primary imitation comparison uses 17k updates. The archived BC-MSE and curriculum LeWAM references "
             "each have 12k updates. The 12k rows provide the update-matched curriculum comparison. DAgger shares the "
             "first 5k offline updates with BC-Flow and receives additional expert supervision.", "",
             "| Controller | Updates | Official | Object-only | Initially unsolved official / object | GPU-hours | Latency | Additional expert queries |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in summaries.items():
        hours = f"{s['training_gpu_hours']:.3f}" if name in meta else "—"
        lines.append(f"| {name} | {s.get('updates', 12000):,} | {s['success']:.0%} | {s['object_only_success']:.0%} | "
                     f"{s['initially_unsolved_success']:.1%} / {s['initially_unsolved_object_success']:.1%} | {hours} | "
                     f"{1000*s['planning_latency_seconds']:.1f} ms | {s.get('extra_expert_queries', 0):,} |")
    if not qualification["accepted"]:
        lines += ["", "**DAgger blocked at expert qualification.** "
                  f"Gate output is in [expert qualification](configs/expert-qualification.json)."]
    lines += ["", "## Paired comparisons", "", "Intervals use 5,000 paired episode bootstrap resamples.", "",
              "| Contrast | Official difference [95% CI] | Object-only difference [95% CI] |", "|---|---:|---:|"]
    for name, measures in paired.items():
        columns = [f"{x['difference']*100:+.1f} [{x['ci'][0]*100:+.1f}, {x['ci'][1]*100:+.1f}] pp"
                   for x in measures.values()]
        lines.append(f"| {name} | " + " | ".join(columns) + " |")
    lines += ["", "## Research questions", ""]
    def answer(left, right):
        row = paired.get(f"{left} minus {right}", {}).get("success")
        if row is None:
            return "Comparison unavailable."
        d, (low, high) = row["difference"], row["ci"]
        conclusion = ("supports an advantage" if low > 0 else
                      "supports a disadvantage" if high < 0 else "includes zero")
        return f"{left} versus {right} was {d*100:+.1f} pp. The 95% interval {conclusion}."
    lines += [f"1. Does BC-Flow improve on BC-MSE? {answer('bc-flow (17k)', 'BC-MSE (12k)')} "
              f"At equal updates, {answer('bc-flow (12k)', 'BC-MSE (12k)')}",
              f"2. Does DAgger improve flow imitation? {answer('dagger-flow (17k)', 'bc-flow (17k)')}",
              "3. Does curriculum LeWAM outperform update-matched flow imitation? " +
              " ".join(answer(old, f"{new} (12k)") for old in list(existing)[1:] for new in ("bc-flow", "dagger-flow")),
              "4. Does the advantage persist when matching the action architecture? The 12k direct-policy contrasts "
              "control for the action architecture and inference procedure. Best-of-K and gradient also use dynamics at inference.", "",
              "[Metrics, training compute and collection accounting](statistics.json)", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("task", choices=("smoke", "train", "evaluate", "report"))
    parser.add_argument("--name", choices=("bc-flow", "dagger-flow"), default="bc-flow")
    parser.add_argument("--step", type=int, default=17000)
    args = parser.parse_args()
    root, out = args.root, args.out
    if args.task == "smoke":
        session(root, out, "bc-flow", 2, smoke=True)
        evaluate(root, out, "bc-flow", 2, smoke=True)
    elif args.task == "train":
        lock(out / "configs/run.json", {"seed": 42, "batch": BATCH, "chunk": 10, "execute": EXECUTE,
             "flow_steps": 8, "offline_updates": 5000, "total_updates": 17000, "round_endpoints": list(ROUNDS),
             "offline_online_ratio": [1, 1], "current_state_vision": False, "training_split": "original 500",
             "goal_cache": str(root / "pusht-lewam-curriculum/teacher_cache/visual"),
             "loss": "native masked flow velocity regression", "expert": "qualified visual LeWAM best-of-K (gated)"})
        session(root, out, args.name, args.step)
    elif args.task == "evaluate":
        evaluate(root, out, args.name, args.step)
    else:
        report(root, out)


if __name__ == "__main__":
    main()
