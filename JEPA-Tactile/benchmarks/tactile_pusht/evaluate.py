"""Paired closed-loop MPC with explicit online sensory inputs."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from .env import TactilePushT, restore, sensing
from .planning import Planner
from .source import official_bank, save_json
from .train import load_model


class SensoryHistory:
    def __init__(self, length, taxels, normalization, device):
        self.length = length
        self.taxels = taxels
        self.mean = np.asarray(normalization["mean"], dtype=np.float32)
        self.scale = np.asarray(normalization["scale"], dtype=np.float32)
        self.device = device
        self.clear()

    def clear(self):
        self.entries = deque(maxlen=self.length)

    def append(self, tactile, proprio, command):
        incoming = np.zeros(2, np.float32) if command is None else (command - self.mean) / self.scale
        self.entries.append((tactile, proprio, incoming, command is not None))

    def model_inputs(self, pixels=None):
        start = self.length - len(self.entries)
        tactile = np.zeros((self.length, self.taxels, 3), dtype=np.float32)
        proprio = np.zeros((self.length, 4), dtype=np.float32)
        actions = np.zeros((self.length, 2), dtype=np.float32)
        valid = np.zeros(self.length, dtype=bool)
        sensed = np.zeros_like(valid)
        for j, entry in enumerate(self.entries, start):
            tactile[j], proprio[j], actions[j], sensed[j] = entry
            valid[j] = True
        arrays = {"tactile": tactile, "proprio": proprio, "past_action": actions,
                  "valid": valid, "tactile_valid": sensed}
        if pixels is not None:
            arrays["pixels"] = pixels
        return {k: torch.as_tensor(v, device=self.device)[None] for k, v in arrays.items()}


def evaluation_bank(ds, protocol, settings, count, seed, replay, split):
    if protocol == "official":
        return official_bank(ds, count=count, seed=seed, offset=settings["goal_offset"])
    rng = np.random.default_rng(seed)
    usable = set(json.loads((replay / "validation.json").read_text())["episodes"][protocol])
    bank = []
    for episode in split[protocol]:
        if episode not in usable:
            continue
        first = int(ds["ep_offset"][episode])
        length = int(ds["ep_len"][episode])
        offset = settings["goal_offset"]
        if length <= offset:
            continue
        choices = np.arange(length - offset)
        if settings.get("contact_initialized"):
            episode_file = replay / f"episode-{episode}.h5"
            if not episode_file.exists():
                continue
            with h5py.File(episode_file, "r") as file:
                contact = file["sensory/tactile"][:length - offset, :, 2].max(1) > 0
            choices = choices[contact]
        if not len(choices):
            continue
        start = int(rng.choice(choices))
        goal_row = first + start + offset - 1
        bank.append({"episode": int(episode), "step": start, "initial_row": first + start,
                     "goal_row": goal_row, "state": ds["state"][first + start].tolist(),
                     "goal_state": ds["state"][goal_row].tolist()})
        if len(bank) == count:
            return bank
    raise ValueError(f"Only {len(bank)} eligible {protocol} bank episodes, expected {count}")


def visual_goal_inputs(images, proprio, spec, device):
    count = len(images)
    shape = (count, spec["history"])
    valid = torch.zeros(shape, dtype=torch.bool, device=device)
    valid[:, -1] = True
    positions = torch.zeros((*shape, 4), device=device)
    positions[:, -1] = torch.as_tensor(proprio, device=device)
    return {
        "pixels": torch.as_tensor(images, device=device),
        "proprio": positions,
        "tactile": torch.zeros((*shape, spec["taxels"], 3), device=device),
        "past_action": torch.zeros((*shape, 2), device=device),
        "valid": valid,
        "tactile_valid": torch.zeros_like(valid),
    }


def make_goal(ds, item, model, config, normalization, mode, replay):
    spec = config["model"]
    device = config["device"]
    if mode == "vision":
        image = torch.as_tensor(ds["pixels"][item["goal_row"]], device=device)[None]
        return model.visual(image)
    history = SensoryHistory(spec["history"], spec["taxels"], normalization, device)
    file = replay / f"episode-{item['episode']}.h5"
    if mode == "full":
        goal = np.asarray(item["goal_state"], dtype=np.float32)
        return model.encode(visual_goal_inputs(
            ds["pixels"][item["goal_row"]][None], goal[None, [0, 1, 5, 6]], spec, device))
    with h5py.File(file, "r") as stored:
        sensory = stored["sensory"]
        goal_step = item["goal_row"] - int(sensory["source_row"][0])
        for t in range(max(0, goal_step - spec["history"] + 1), goal_step + 1):
            history.append(sensory["tactile"][t], sensory["proprio"][t],
                           sensory["action"][t - 1] if t else None)
    return model.encode(history.model_inputs())


@torch.inference_mode()
def rollout(ds, model, goal, item, config, normalization, planner, mode, video=None, ablation=None, donor=None):
    spec = config["model"]
    budget = config["evaluation"]["budget"]
    blind = mode in ("blind", "proprio", "tactile") or ablation == "vision"
    history = SensoryHistory(spec["history"], spec["taxels"], normalization, config["device"])
    env = TactilePushT(num_taxels=spec["taxels"], reset_camera=not blind)
    before = time.perf_counter()
    try:
        if config["evaluation"].get("contact_initialized") or item.get("initialization"):
            row = int(ds["ep_offset"][item["episode"]])
            restore(env, ds["state"][row], item["goal_state"], config["seed"])
            observation = sensing(env)
            history.append(observation["tactile"], observation["proprio"], None)
            for action in ds["action"][row:item["initial_row"]]:
                observation, _, _, _, _ = env.step(action)
                history.append(observation["tactile"], observation["proprio"], action)
            if item.get("initialization", "contact") in ("contact", "contact-only") and not observation["tactile"][:, 2].any():
                raise ValueError("Contact-initialized replay failed to restore contact")
            if item.get("initialization") == "contact-only":
                tactile, proprio, incoming, valid = history.entries[-1]
                history.entries = deque([(tactile, proprio, np.zeros_like(incoming), valid)],
                                        maxlen=spec["history"])
            image = None if blind else env.render()
        else:
            restore(env, item["state"], item["goal_state"], config["seed"], initial_velocity=False)
            observation = sensing(env)
            image = None if blind else ds["pixels"][item["initial_row"]]
            history.append(observation["tactile"], observation["proprio"], None)
        generator = torch.Generator(device=config["device"]).manual_seed(config["seed"] + item["episode"])
        initial_state = env._get_obs()
        initial_contact = bool(observation["tactile"][:, 2].any())
        first_plan = len(planner.latencies)
        remaining = deque()
        trace = []
        contact = []
        first_success = None
        images = []
        for t in range(budget):
            if not remaining:
                inputs = history.model_inputs(image)
                if donor is not None:
                    key = {"shuffle-tactile": "tactile", "shuffle-proprio": "proprio",
                           "shuffle-action": "past_action"}[ablation]
                    start = min(t, len(donor[key]) - spec["history"])
                    inputs[key] = torch.as_tensor(donor[key][start:start + spec["history"]],
                                                  device=config["device"])[None]
                latent = model.encode(inputs, visual_only=mode == "vision",
                                      tactile=mode != "proprio" and ablation not in ("tactile", "both"),
                                      proprio=mode != "tactile" and ablation not in ("proprio", "both"),
                                      spatial=config["evaluation"].get("spatial_mask", 0.),
                                      drop=config["evaluation"].get("visual_dropout", 0.),
                                      generator=generator)
                remaining.extend(planner.plan(latent, goal))
            action = remaining.popleft()
            if action.shape != (2,):
                raise ValueError("Expected one raw two-dimensional action")
            observation, reward, done, _, _ = env.step(action)
            image = None if blind else env.render()
            history.append(observation["tactile"], observation["proprio"], action)
            if video:
                images.append(env.render() if blind else image)
            active = bool(observation["tactile"][:, 2].any())
            contact.append(active)
            trace.append([env._get_obs().tolist(), float(reward), bool(done)])
            if done and first_success is None:
                first_success = t + 1
        final = env._get_obs()
        target = env.goal_state
        angle = np.arctan2(np.sin(final[4] - target[4]), np.cos(final[4] - target[4]))
        contact = np.asarray(contact, dtype=bool)
        losses = np.flatnonzero(contact[:-1] & ~contact[1:])
        recovered = sum(contact[index + 1:].any() for index in losses)
        states = np.asarray([initial_state, *[row[0] for row in trace]])
        combined = np.linalg.norm(states[:, :4] - target[:4], axis=1)
        first_touch = 0 if initial_contact else next((i + 1 for i, touch in enumerate(contact) if touch), None)
        contact_losses = len(losses) + int(initial_contact and not contact[0])
        recovered += int(initial_contact and not contact[0] and contact.any())
        angles = np.abs(np.arctan2(np.sin(states[:, 4] - target[4]), np.cos(states[:, 4] - target[4])))
        block_errors = np.linalg.norm(states[:, 2:4] - target[2:4], axis=1)
        pusher_errors = np.linalg.norm(states[:, :2] - target[:2], axis=1)
        flags = []
        if first_success is None:
            if first_touch is None:
                flags.append("no_contact")
            elif np.linalg.norm(final[2:4] - initial_state[2:4]) < 5:
                flags.append("limited_block_motion")
            if block_errors[-1] > block_errors[0]:
                flags.append("block_moved_away")
            if contact_losses > recovered:
                flags.append("unrecovered_contact_loss")
            if np.any((combined < 20) & (angles >= np.pi / 9)):
                flags.append("position_without_orientation")
            if np.any((block_errors < 20) & (angles < np.pi / 9) & (combined >= 20)):
                flags.append("block_goal_without_pusher")
            if not np.any(combined < 20) and not np.any(angles < np.pi / 9):
                flags.append("neither_position_nor_orientation")
        if video:
            imageio.mimwrite(video, images, fps=10)
        return {
            "episode": item["episode"], "start_step": item["step"], "goal_row": item["goal_row"],
            "success": first_success is not None, "first_success_action": first_success,
            "episode_actions": budget, "wall_seconds": time.perf_counter() - before,
            "goal_state": target.tolist(), "final_state": final.tolist(),
            "final_task_distance": float(env.eval_state(target, final)[1]),
            "final_block_position_error": float(np.linalg.norm(final[2:4] - target[2:4])),
            "final_block_orientation_error_rad": float(abs(angle)),
            "contact_loss_frequency": len(losses) / budget,
            "contact_recovery_rate": recovered / contact_losses if contact_losses else None,
            "initial_state": initial_state.tolist(), "initial_contact": initial_contact,
            "initial_combined_error": float(combined[0]), "final_combined_error": float(combined[-1]),
            "min_combined_error": float(combined.min()), "time_to_first_contact": first_touch,
            "initial_block_position_error": float(block_errors[0]),
            "initial_block_orientation_error_rad": float(angles[0]),
            "initial_pusher_position_error": float(pusher_errors[0]),
            "failure_categories": flags,
            "contact_fraction": float(contact.mean()), "contact_losses": contact_losses,
            "contacts_recovered": int(recovered), "contact_trace": contact.tolist(),
            "planning_calls": len(planner.latencies) - first_plan,
            "planning_latency_seconds": planner.latencies[first_plan:],
            "trace": trace,
        }
    finally:
        env.close()


@torch.inference_mode()
def evaluate(args):
    cfg = json.loads(args.config.read_text())
    cfg["device"] = args.device or cfg["device"]
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.execute is not None:
        cfg["evaluation"]["execute"] = args.execute
    cfg["evaluation"]["spatial_mask"] = getattr(args, "spatial_mask", 0.)
    cfg["evaluation"]["visual_dropout"] = getattr(args, "visual_dropout", 0.)
    if args.smoke:
        cfg["evaluation"].update(samples=12, elites=3, iterations=2)
    if args.contact_initialized:
        if args.protocol == "official":
            raise ValueError("Contact-initialized evaluation requires a held-out replay split")
        cfg["evaluation"]["contact_initialized"] = True
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    stats = json.loads((args.replay / "validation.json").read_text())["normalization"]
    split = json.loads(args.split.read_text()) if args.split else {}
    n = args.episodes or cfg["evaluation"][f"{'test' if args.protocol == 'test' else 'validation'}_episodes"]
    model = load_model(args.runtime, cfg, stats, cfg["device"], args.checkpoint).eval()
    teacher = load_model(args.runtime, cfg, stats, cfg["device"], args.teacher).eval() if args.teacher else model
    if args.mode not in ("vision", "full") and args.goal != "self" and not args.teacher and not getattr(args, "goals", None):
        raise ValueError("Blind cross-modal evaluation requires a frozen teacher goal encoder")
    planner = Planner(model.backbone, cfg["prediction"], cfg["evaluation"], stats["action"],
                      cfg["seed"], cfg["device"])
    outcomes = []
    video_outcomes = set()
    with h5py.File(args.source, "r") as ds:
        bank = evaluation_bank(ds, args.protocol, cfg["evaluation"], n, cfg["seed"], args.replay, split)
        save_json(output / "bank.json", bank)
        goal_mode = "vision" if args.mode == "vision" else ("self" if args.goal == "self" else "full")
        if getattr(args, "goals", None):
            stored = torch.load(args.goals, weights_only=True, map_location=cfg["device"])
            if stored["bank"] != bank or tuple(stored["goal_latents"].shape) != (len(bank), cfg["model"]["latent_dim"]):
                raise ValueError("Stored goal latents must match the exact evaluation bank")
            goals = list(stored["goal_latents"].split(1))
            goal_mode = "stored"
        else:
            goals = [make_goal(ds, item, teacher, cfg, stats["action"], goal_mode, args.replay)
                     for item in bank]
            torch.save({"bank": bank, "goal_latents": torch.cat(goals).cpu()}, output / "goal-latents.pt")
        for i, (item, goal) in enumerate(zip(bank, goals)):
            capturing = args.videos > 0 and (i < args.videos or len(video_outcomes) < 2)
            temp_video = output / "recording.mp4" if capturing else None
            outcome = rollout(ds, model, goal, item, cfg, stats["action"], planner, args.mode,
                              video=temp_video)
            if temp_video:
                success = outcome["success"]
                if i < args.videos or success not in video_outcomes:
                    temp_video.replace(output / f"episode-{i}-{'success' if success else 'failure'}.mp4")
                    video_outcomes.add(success)
                else:
                    temp_video.unlink()
            print(f"episode {i + 1}/{n} success={outcome['success']}", flush=True)
            outcomes.append(outcome)
    result = {
        "mode": args.mode, "protocol": args.protocol, "goal_mode": goal_mode,
        "success_rate_percent": 100 * sum(row["success"] for row in outcomes) / n,
        "planning_latency_seconds": planner.latencies, "episodes": outcomes,
        "model_evaluations": len(planner.latencies) * cfg["evaluation"]["iterations"],
    }
    if getattr(args, "stage_metrics", None):
        result.update(args.stage_metrics)
    save_json(output / "resolved.json", cfg)
    save_json(output / "measurements.json", result)
    print(f"Success: {result['success_rate_percent']:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("vision", "full", "masked", "blind", "proprio", "tactile"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    for name in ("runtime", "source", "replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("checkpoint", "teacher", "split", "goals"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--protocol", choices=("official", "validation", "test"), default="validation")
    parser.add_argument("--goal", choices=("teacher", "self"), default="teacher")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--execute", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--videos", type=int, default=2)
    parser.add_argument("--spatial-mask", type=float, default=0.)
    parser.add_argument("--visual-dropout", type=float, default=0.)
    parser.add_argument("--contact-initialized", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    evaluate(parser.parse_args())
