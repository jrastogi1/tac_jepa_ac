"""Stock Allegro rollouts and native RSL-RL PPO over a fixed sensory representation."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import numpy as np
import torch

from .masking import BLIND, FULL, masks
from .model import SENSORY, policy_features
from .parallel import EvaluationFeatures, update_policy
from .offline import atomic, deadline, log, read, restore_rng, rng_state, write_pt
from scripts.active_tactile_stage1.model import degrees, rotation


def algorithm(device, envs, steps):
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict
    dummy = TensorDict({"policy": torch.zeros((envs, 183), device=device)}, batch_size=[envs])
    policy = ActorCritic(dummy, {"policy": ["policy"], "critic": ["policy"]}, 16,
                         actor_hidden_dims=[256, 256], critic_hidden_dims=[256, 256],
                         noise_std_type="log")
    alg = PPO(policy, num_learning_epochs=5, num_mini_batches=4, clip_param=.2, gamma=.99,
              lam=.95, value_loss_coef=1., entropy_coef=.005, learning_rate=.0005,
              max_grad_norm=1., schedule="adaptive", desired_kl=.016, device=device)
    alg.init_storage("rl", envs, steps, dummy, (16,))
    return alg


def save_episode(path, row):
    arrays = {key: np.stack(value) for key, value in row.items()}
    n = len(arrays["action"])
    arrays.update(valid=np.ones(n, bool), tick=np.arange(n, dtype=np.int16))
    if "rgb" in arrays:
        arrays["rgb"][1:] = arrays["rgb"][1:] - arrays["rgb"][:-1]
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return path.stat().st_size


class Simulation:
    def __init__(self, n, seed):
        from isaaclab.utils.math import quat_apply_inverse
        from scripts.active_tactile_stage1.collect import EYES, FOCUS, unscale
        from scripts.active_tactile_stage1.raster import Render
        from scripts.tactile_gawm.sim import Contact, multiply, quat_conj, sim
        from tensordict import TensorDict

        self.env, self.vec = sim(n, seed, True, 600)
        self.env.excursion_limit = .1
        self.env.tolerance = math.radians(5)
        self.env.required = 30
        assert (self.env.cfg.sim.dt, self.env.cfg.decimation, self.env.max_episode_length,
                self.env.cfg.act_moving_average, self.env.cfg.action_space) == (1/120, 4, 600, 1., 16)
        assert self.env.cfg.is_finite_horizon
        self.renderer = Render(self.env, EYES, FOCUS)
        self.sensor = Contact(self.env, {"F6"}, corrected_centroid=True)
        palms = [i for i, name in enumerate(self.env.hand.body_names) if "palm" in name.lower()]
        self.palm = palms[0] if len(palms) == 1 else 0
        self.multiply, self.conj, self.unscale = multiply, quat_conj, unscale
        self.quat_apply_inverse, self.tensor_dict = quat_apply_inverse, TensorDict
        self.n = n
        self.device = self.env.device

    def start(self, seed, schedule, encoder, *, bank=None, target=None, replay=0, intervention=None,
              evaluation_features=None):
        env = self.env
        env.evaluation = bank
        self.vec.seed(seed)
        self.vec.reset()
        env.scene.write_data_to_sim()
        env.sim.forward()
        self.seed, self.schedule = seed, schedule
        self.encoder, self.target = encoder, target
        self.feature_encoder = evaluation_features or encoder.features
        self.intervention = intervention
        self.reference = torch.zeros((self.n, 256), device=self.device)
        self.hidden = encoder.initial(self.n)
        self.target_ref = self.reference[:replay].clone()
        self.target_hidden = encoder.initial(replay)
        self.previous = torch.zeros((self.n, 16), device=self.device)
        self.origin = env.calibrated.clone()
        self.previous_q = self.origin.clone()
        self.first = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self.replay = replay
        self.episode_ids = np.full(self.n, -1)
        self.visual = [None] * self.n
        self.boxes = [None] * self.n
        self.blind = np.zeros(self.n, bool)
        self.rows = [defaultdict(list) for _ in range(replay)]
        self.tick = 0
        self.render_seconds = 0.
        self.online_seconds = 0.

    @torch.no_grad()
    def observe(self, *, video=False, diagnose=False):
        env = self.env
        start = time.monotonic()
        reset = self.first
        tick, reset_cpu = torch.stack((env.episode_length_buf, reset.long())).cpu().numpy()
        tick = tick.clip(0, 599)
        reset_cpu = reset_cpu.astype(bool)
        for lane in np.flatnonzero(reset_cpu):
            self.episode_ids[lane] = self.tick * self.n + lane
            key = np.random.SeedSequence([self.seed, int(self.episode_ids[lane])])
            self.visual[lane], self.boxes[lane], self.blind[lane] = masks(self.schedule, key, 600)
        visible = np.stack([self.visual[i][t] for i,t in enumerate(tick)])
        box = np.stack([self.boxes[i][t] for i,t in enumerate(tick)])
        active_rgb = bool(visible.any())
        save_rgb = self.replay > 0 and self.schedule[0] < 1
        rgb = None
        training_rgb = None
        needed = visible.any(-1)
        if save_rgb or (self.target is not None and self.replay):
            needed[:self.replay] = True
        if video:
            needed[0] = True
        if needed.any():
            selected = np.flatnonzero(needed)
            if len(selected) == self.n:
                rgb = self.renderer.sample()
                training_rgb = rgb[:self.replay]
            else:
                lanes = torch.as_tensor(selected, device=self.device)
                images = self.renderer.sample(lanes)
                training_rgb = images[:self.replay]
                if active_rgb:
                    rgb = images.new_zeros((self.n, *images.shape[1:])).index_copy_(0, lanes, images)
                elif video:
                    rgb = images
            self.render_seconds += time.monotonic() - start
        f6 = self.sensor.sample()["F6"].clone()
        f6.masked_fill_(reset[:, None], 0)
        if self.intervention == "mean":
            f6 = self.encoder.f6_mean.expand_as(f6)
        elif self.intervention == "zero":
            f6.zero_()
        elif self.intervention == "hold":
            if self.tick == 0:
                self.held_tactile = f6.clone()
            update = reset | ((env.episode_length_buf % 16) == 0)
            self.held_tactile[update] = f6[update]
            f6 = self.held_tactile
        actual_previous = self.unscale(env.cur_targets, env.hand_dof_lower_limits, env.hand_dof_upper_limits)
        self.previous = torch.where(reset[:, None], actual_previous, self.previous)
        permitted = dict(f6=f6, joint_pos=env.hand_dof_pos.clone(),
                         joint_vel=env.hand_dof_vel.clone(), previous=self.previous)
        x = tuple(permitted[key] for key in SENSORY)
        box_gpu = torch.as_tensor(box, device=self.device)
        availability = torch.as_tensor(visible, device=self.device)
        f = self.feature_encoder(*x, rgb if active_rgb else None, availability, box_gpu)
        latent, self.reference, self.hidden = self.encoder.step(f, reset, self.reference, self.hidden)
        request = self.multiply(env.goal_rot, self.conj(env.calibrated))
        goal = rotation(request)[..., :2].transpose(-1, -2).flatten(-2)
        remaining = (1 - env.episode_length_buf.float() / 600).clamp(0, 1)
        obs = policy_features(self.encoder, latent, *x[1:], goal, remaining)
        self.online_seconds += time.monotonic() - start

        # Labels and the frozen target are evaluated downstream of the actor input.
        self.origin = torch.where(reset[:, None], env.calibrated, self.origin)
        q = env.object_rot.clone()
        self.previous_q = torch.where(reset[:, None], q, self.previous_q)
        raw = {}
        if self.replay or diagnose:
            palm_q = env.hand.data.body_link_quat_w[:, self.palm]
            palm_pos = env.hand.data.body_link_pos_w[:, self.palm] - env.scene.env_origins
            raw = dict(**permitted, goal=request, world=q, initial=self.origin,
                       accum=self.multiply(q, self.conj(self.origin)),
                       increment=self.multiply(q, self.conj(self.previous_q)),
                       geometric=self.multiply(self.conj(palm_q), q),
                       position=self.quat_apply_inverse(palm_q, env.object_pos - palm_pos),
                       angular=env.object_angvel.clone(), linear=env.object_linvel.clone())
        self.previous_q = q
        cached = None
        target_error = None
        if self.target is not None and self.replay:
            sl = slice(self.replay)
            target_f = self.target.features(*(value[sl] for value in x), training_rgb,
                            torch.ones((self.replay, 2), dtype=torch.bool, device=self.device))
            cached, self.target_ref, self.target_hidden = self.target.step(
                target_f, reset[sl], self.target_ref, self.target_hidden)
            prediction = self.target.predictions(cached, reset[sl])["accum"]
            target_error = degrees(prediction, rotation(raw["accum"][sl]))
        if self.replay:
            raw_replay = {key: value[:self.replay] for key, value in raw.items()}
            raw_replay["f6"] = raw_replay["f6"].half()
            raw_replay.update(reset=reset[:self.replay], boxes=box_gpu[:self.replay],
                              visible=availability[:self.replay])
            if cached is not None:
                raw_replay["target"] = cached.half()
                raw_replay["teacher_accum_error"] = target_error
            if save_rgb:
                raw_replay["rgb"] = training_rgb
            by_dtype = defaultdict(list)
            for key, value in raw_replay.items():
                by_dtype[value.dtype].append((key, value))
            self.record = {}
            for group in by_dtype.values():
                sizes = [value[0].numel() for _, value in group]
                packed = torch.cat([value.reshape(self.replay, size)
                                    for (_, value), size in zip(group, sizes)], 1).cpu().numpy()
                for (key, value), data in zip(group, np.split(packed, np.cumsum(sizes[:-1]), axis=1)):
                    self.record[key] = data.reshape(value.shape)
        self.pixel_counts = (visible.sum() * 128**2 -
            (((box[..., 3] - box[..., 1]).astype(np.int32) *
              (box[..., 2] - box[..., 0]).astype(np.int32)) * visible).sum())
        self.new_episodes = int(reset_cpu.sum())
        self.new_blind = int((reset_cpu & self.blind).sum())
        self.diagnostic = (raw, latent, reset)
        return self.tensor_dict({"policy": obs}, batch_size=[self.n]), rgb

    @torch.no_grad()
    def advance(self, sampled):
        # The native environment applies saturation and computes the stock action penalty.
        executed = sampled.clamp(-1, 1)
        _, reward, done, extras = self.vec.step(sampled)
        if "time_outs" in extras:
            raise RuntimeError("Stock finite-horizon PPO unexpectedly reported external truncation")
        first = done.bool()
        self.previous = executed
        self.first = first
        self.tick += 1
        completed = []
        if self.replay:
            self.record.update(action=executed[:self.replay].cpu().numpy(),
                               terminal=first[:self.replay].cpu().numpy(),
                               reward=reward[:self.replay].cpu().numpy(),
                               drop=self.env.reset_terminated[:self.replay].cpu().numpy())
            for i, episode in enumerate(self.rows):
                for key, values in self.record.items():
                    episode[key].append(values[i])
                if self.record["terminal"][i]:
                    completed.append((int(self.episode_ids[i]), bool(self.blind[i]), episode))
                    self.rows[i] = defaultdict(list)
        return reward, done, extras, completed


def likelihood_test(alg):
    storage = alg.storage
    view = storage.observations.flatten(0, 1)
    actions = storage.actions.flatten(0, 1)
    old = storage.actions_log_prob.flatten()
    with torch.no_grad():
        for i in range(0, len(actions), 1024):
            x = view[i:i+1024]
            alg.policy._update_distribution(alg.policy.get_actor_obs(x))
            new = alg.policy.get_actions_log_prob(actions[i:i+1024])
            torch.testing.assert_close(new, old[i:i+1024], atol=2e-5, rtol=2e-6)


def ppo(sim, model, alg, target, schedule, output, block, seed, updates, steps, replay):
    # Rollout, verification and PPO minibatches use different batch shapes.
    # Disable reduced-precision FP32 matrix products for consistent likelihoods.
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return run_ppo(sim, model, alg, target, schedule, output, block, seed, updates, steps, replay)
    finally:
        torch.set_float32_matmul_precision(precision)


def run_ppo(sim, model, alg, target, schedule, output, block, seed, updates, steps, replay):
    output.mkdir(parents=True, exist_ok=True)
    replay_dir = output / "replay"
    replay_dir.mkdir(exist_ok=True)
    path = output / "policy.pt"
    model.eval().requires_grad_(False)
    done_updates, manifest, session, discarded = 0, [], 0, 0
    if path.exists():
        state = torch.load(path, map_location=sim.device, weights_only=False)
        alg.policy.load_state_dict(state["policy"])
        alg.optimizer.load_state_dict(state["optimizer"])
        alg.learning_rate = state["lr"]
        restore_rng(state["rng"])
        done_updates, manifest = state["updates"], state["replay"]
        session = state["session"] + 1
        discarded = state["discarded"] + (state["partial"] if done_updates < updates else 0)
    if done_updates == updates:
        return manifest
    sim.start(seed + session, schedule, model.encoder, target=target, replay=replay)
    elapsed = time.monotonic()
    pixels = episodes = blind = 0
    waiting = []

    def finish_writes():
        for meta, future in waiting:
            meta["bytes"] = future.result()
            manifest.append(meta)
        waiting.clear()

    def checkpoint(update):
        finish_writes()
        partial = int(sim.env.episode_length_buf.sum().item())
        write_pt(path, dict(policy=alg.policy.state_dict(), optimizer=alg.optimizer.state_dict(),
                            lr=alg.learning_rate, updates=update, transitions=update*steps*sim.n,
                            session=session, replay=manifest, discarded=discarded, partial=partial,
                            rng=rng_state(), block=block, model_version=str(output / "model.pt"),
                            schedule=schedule))
        atomic(output / "replay.json", manifest)

    with ThreadPoolExecutor(max_workers=2) as writers:
        for update in range(done_updates + 1, updates + 1):
            if deadline():
                checkpoint(update - 1)
                raise SystemExit(75)
            with torch.no_grad():
                if update == done_updates + 1:
                    obs, _ = sim.observe()
                for _ in range(steps):
                    sampled = alg.act(obs)
                    pixels += sim.pixel_counts
                    episodes += sim.new_episodes
                    blind += sim.new_blind
                    reward, dones, extras, finished = sim.advance(sampled)
                    for episode, is_blind, row in finished:
                        filename = replay_dir / f"{session:03}-{episode:010}.npz"
                        future = writers.submit(save_episode, filename, row)
                        meta = dict(path=str(filename), episode=episode, frames=len(row["action"]),
                                    reset_seed=seed+session, blind=is_blind, cached=schedule[0] == 1,
                                    block=block, actor_update=update, actor_session=session,
                                    encoder=str(output / "model.pt"), target_id="frozen.pt" if target else None)
                        waiting.append((meta, future))
                    if len(waiting) >= 32:
                        finish_writes()
                    obs, _ = sim.observe()
                    alg.process_env_step(obs, reward, dones, extras)
                alg.compute_returns(obs)
                if update == done_updates + 1:
                    likelihood_test(alg)
            losses = update_policy(alg)
            transitions = update * steps * sim.n
            log(output / "ppo.jsonl", dict(update=update, transitions=transitions, seconds=time.monotonic()-elapsed,
                visible_fraction=pixels/((update-done_updates)*steps*sim.n*2*128**2),
                blind_episode_fraction=blind/max(1,episodes), render_host_seconds=sim.render_seconds,
                inference_host_seconds=sim.online_seconds, peak_vram=torch.cuda.max_memory_allocated(), **losses))
            if update % 4 == 0 or update == updates:
                checkpoint(update)
    return manifest


def confidence(values):
    a = np.asarray(values, dtype=float)
    n = len(a)
    p = a.mean()
    den = 1+1.96**2/n
    midpoint = (p+1.96**2/(2*n))/den
    radius = 1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/den
    return dict(rate=float(p), ci95=[float(max(0, midpoint-radius)), float(min(1, midpoint+radius))])


def summarize(rows):
    def group(part):
        return dict(n=len(part), success=confidence([r["terminal"] for r in part]),
                    retention=confidence([not r["drop"] for r in part]),
                    strict=confidence([r["strict"] for r in part]),
                    excursion=confidence([r["excursion"] for r in part]),
                    verified=confidence([r["verified"] for r in part]),
                    mean_error=float(np.mean([r["final_error"] for r in part])),
                    median_error=float(np.median([r["final_error"] for r in part])))
    categories = sorted({r["kind"] for r in rows})
    result = dict(all=group(rows), groups={k: group([r for r in rows if r["kind"] == k]) for k in categories})
    angles = sorted({r["angle"] for r in rows if r["kind"] == "world_y"})
    if angles:
        result["world_y"] = {str(a): group([r for r in rows if r["kind"] == "world_y" and r["angle"] == a]) for a in angles}
        scores = {a: v["success"]["rate"] for a, v in result["world_y"].items()}
        result["worst_world_y"] = min(scores, key=scores.get)
        result["mean_world_y"] = float(np.mean(list(scores.values())))
    return result


def evaluation_bank(seed, repeats, include_world=False, world_repeats=128):
    from scripts.tactile_gawm.sim import goal_bank
    rng = np.random.default_rng(seed)
    bank = []
    for kind in ("mixed", "half-turn", "haar", "hold", "small"):
        # The existing small bank has a holding stratum. Holding is evaluated separately here.
        axis, angle = goal_bank(rng, repeats, kind)
        if kind == "small":
            angle = rng.uniform(1, 15, repeats)
        bank.extend(dict(axis=a.tolist(), angle=float(d), kind=kind) for a, d in zip(axis, angle))
    if include_world:
        bank.extend(dict(axis=[0., 1., 0.], angle=float(a), kind="world_y")
                    for a in range(-175, 181, 5) for _ in range(world_repeats))
    return bank


@torch.no_grad()
def evaluate(sim, model, policy, schedule, bank, seed, path, *, intervention=None, video=False, shard=None):
    path.mkdir(parents=True, exist_ok=True)
    model.eval()
    policy.eval()
    extractor = EvaluationFeatures(model.encoder)
    result = []
    for first in range(0, len(bank), sim.n):
        if shard is not None and first // sim.n % 2 != shard:
            continue
        progress = path / f"batch-{first:05}.json"
        if progress.exists():
            result.extend(read(progress))
            continue
        if deadline():
            raise SystemExit(75)
        group = bank[first:first+sim.n]
        padded = group + [group[-1]] * (sim.n - len(group))
        axis = torch.tensor([r["axis"] for r in padded], device=sim.device)
        angle = torch.tensor([r["angle"] for r in padded], device=sim.device).deg2rad()
        sim.start(seed+first, schedule, model.encoder, bank=(axis, angle), intervention=intervention,
                  evaluation_features=extractor)
        frames = []
        diagnostic = defaultdict(list)
        trace = []
        n = len(group)
        active = torch.arange(sim.n, device=sim.device) < n

        def capture(error, award, saturation, tracking):
            env = sim.env
            disp = (env.object_pos - env.start_pos).norm(dim=-1)
            frames.append(torch.stack((error, env.object_angvel.norm(dim=-1), disp,
                                       award, env.reset_terminated, active), 1)[:n])

        sim.env.capture = capture
        for t in range(600):
            obs, rgb = sim.observe(video=video and first == 0, diagnose=t <= 32 or t in (64,128,256,512,599))
            if t <= 32 or t in (64,128,256,512,599):
                raw, z, reset = sim.diagnostic
                predicted = model.encoder.predictions(z, reset)
                error = degrees(predicted["accum"], rotation(raw["accum"]))
                diagnostic[str(t)] = torch.where(active, error, torch.nan)[:n].cpu().tolist()
            if video and first == 0 and t % 3 == 0:
                trace.append(torch.cat((rgb[0,0], rgb[0,1]), 1).cpu().numpy())
            action = policy.act_inference(obs)
            _, done, _, _ = sim.advance(action)
            active &= ~done.bool()
            if not bool(active.any()):
                break
        sim.env.capture = None
        data = torch.stack(frames).cpu().numpy()
        parts = []
        for i, spec in enumerate(group):
            history = data[:, i][data[:, i,5].astype(bool)]
            err, speed, excursion, award, drop, _ = history.T
            err = np.rad2deg(err)
            hit = (err <= 5.00001) & ~drop.astype(bool)
            first_hit = np.flatnonzero(hit)
            strict = len(hit) >= 3 and bool(np.convolve(hit, np.ones(3), "valid").max() >= 3)
            parts.append(dict(**spec, reset_seed=seed+first, lane=i, ticks=len(err), terminal=bool(len(err)==600 and hit[-1]),
                              drop=bool(drop[-1]), verified=bool(award.any()), strict=strict,
                              excursion=bool((excursion >= .1).any()), final_error=float(err[-1]),
                              minimum_error=float(err.min()), final_speed=float(speed[-1]),
                              progress=float(err[0]-err[-1]), retained_after_reach=bool(len(first_hit) and not drop[-1]),
                              first_reach=int(first_hit[0]+1) if len(first_hit) else None,
                              accumulated_error={t: values[i] for t, values in diagnostic.items() if np.isfinite(values[i])}))
        atomic(progress, parts)
        if trace:
            from PIL import Image
            images = [Image.fromarray(frame) for frame in trace]
            images[0].save(path / "trajectory.gif", save_all=True, append_images=images[1:],
                           duration=100, loop=0)
        result.extend(parts)
    summary = summarize(result)
    name = "summary.json" if shard is None else f"summary-shard-{shard}.json"
    atomic(path / name, summary)
    return summary
