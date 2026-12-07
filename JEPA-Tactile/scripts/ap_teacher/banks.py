"""Balanced historical caches and disjoint, synchronized live evaluation banks."""
import hashlib
import time

import numpy as np
import torch

from scripts.active_perception_jepa.teacher import DATA, DIVERSE, fit_hue_map, load, read
from scripts.progressive_masking_lewm.offline import atomic, write_pt
from .runtime import COHORTS, GROUPS, Observation, SENSOR_FIELDS, Tracker, group_error, labels

BATCH = 8
AUDIT_SEED = 915420000
OFFLINE_SEED = 915430000
LIVE_SEED = 915440000


def normals():
    rows = np.random.default_rng(477812).choice(read(DATA/"train-split.json"), 36, replace=False)
    return fit_hue_map(list(rows))[0]


def historical(split, count):
    historical_rows = read(DATA/f"{split}-split.json")
    diverse = read(DIVERSE)[split]
    pools = ([r for r in historical_rows if r["group"] == "broad" and r["angle"] < 120],
             [r for r in historical_rows if r["group"] == "explore"],
             [r for r in historical_rows if r["group"] == "broad" and r["angle"] >= 120],
             diverse)
    rng = np.random.default_rng(948372 if split == "train" else 948377)
    selections = []
    for index, pool in enumerate(pools):
        grouped = {}
        for row in rng.permutation(pool):
            grouped.setdefault(row["reset_seed"], []).append(row)
        # Round robin reset batches, avoiding concentration on the diverse set.
        chosen = [rows[0] for rows in grouped.values()]
        remaining = [r for rest in grouped.values() for r in rest[1:]]
        chosen.extend(rng.permutation(remaining))
        if len(chosen) < count:
            raise ValueError(f"{split} {COHORTS[index]} only has {len(chosen)} episodes")
        selections.extend((index, row) for row in chosen[:count])
    return selections


def palm_pose(sim):
    env = sim.env
    return (env.hand.data.body_link_quat_w[:, sim.palm].clone(),
            (env.hand.data.body_link_pos_w[:, sim.palm] - env.scene.env_origins).clone())


def append(store, key, value):
    store.setdefault(key, []).append(value)


def flush(store):
    return {key: torch.cat(value) for key, value in store.items()}


def replay(items, tracker, palm=None):
    device = tracker.solver.device
    length = [len(item["world"]) for item in items]
    for tick in range(max(length)):
        indices = [min(n-1, tick) for n in length]
        data = list(zip(items, indices))
        data += [data[-1]] * (tracker.solver.batch - len(items))
        active = np.arange(tracker.solver.batch) < len(items)
        active[:len(items)] &= tick < np.array(length)
        frame = {key: torch.as_tensor(np.stack([row[key][i] for row, i in data]), device=device)
                 for key in ("rgb", "f6", "joint_pos", "joint_vel", "previous", "world", "accum",
                             "increment", "position")}
        if palm is None:
            frame.update({key: torch.as_tensor(np.stack([row[key][i] for row, i in data]), device=device)
                          for key in ("palm_q", "palm_p")})
        else:
            frame.update(zip(("palm_q", "palm_p"), palm))
        started = time.perf_counter()
        estimate = tracker.measure(Observation(*(frame[k] for k in SENSOR_FIELDS)), active)
        yield tick, active, estimate, labels(frame), (time.perf_counter()-started)*1000


@torch.inference_mode()
def cache(root, split, sim, normal_map, executor):
    count = 40 if split == "train" else 32
    selected = historical(split, count)
    palm = palm_pose(sim)
    files = []
    for offset in range(0, len(selected), BATCH):
        path = root/f"{split}-{offset:03}.pt"
        files.append(path)
        if path.exists():
            continue
        batch = selected[offset:offset+BATCH]
        items = [{k: v[:120] for k,v in load(row["path"]).items()} for _, row in batch]
        tracker = Tracker(sim.env.device, normal_map, BATCH, executor=executor)
        store = {}
        for tick, active, estimate, truth, _ in replay(items, tracker, palm):
            for key, val in estimate.items():
                if key != "physical":
                    append(store, key, val[active].cpu())
            for key, val in truth.items():
                append(store, f"true_{key}", val[active].cpu())
            lanes = np.flatnonzero(active)
            append(store, "episode", torch.from_numpy(lanes+offset))
            append(store, "tick", torch.full((len(lanes),), tick))
        tracker.close()
        data = flush(store)
        data["cohort"] = torch.tensor([c for c,_ in selected])[data["episode"]]
        data["seed"] = torch.tensor([r["reset_seed"] for _,r in selected])[data["episode"]]
        write_pt(path, data)
        print(f"{split} cache {offset+len(batch)}/{len(selected)}", flush=True)
    return files


def load_cache(files, device="cuda"):
    store = {}
    for path in files:
        for key, val in torch.load(path, weights_only=True).items():
            append(store, key, val)
    return {key: val.to(device) for key, val in flush(store).items()}


def checksum(item):
    return hashlib.sha256(np.ascontiguousarray(item).tobytes()).hexdigest()


def score_frame(estimate, truth, active, tick, teacher=None, outputs=None):
    geometry = group_error(2, estimate["geom"], truth["geom"])
    position = group_error(5, estimate["pos"], truth["pos"])
    acc = group_error(3, estimate["acc"], truth["acc"])
    inc = group_error(4, estimate["inc"], truth["inc"])
    errors = torch.stack((geometry, position, geometry, acc, inc, position), -1)
    residual_pass = estimate["quality"][:, 5].bool()
    base_accept = residual_pass[:,None].expand(-1,6)
    if teacher is None:
        return errors[active].cpu(), base_accept[active].cpu(), None, None, None, None
    if outputs is None:
        outputs = teacher.targets_from_estimate(estimate, tick == 0)
    start = 0 if tick == 0 else 2
    e = errors.clone()
    accepted = torch.zeros_like(base_accept)
    probability = torch.zeros_like(e)
    for i in range(start, 6):
        target = ("geom","pos","geom","acc","inc","pos")[i]
        output = outputs[GROUPS[i]]
        e[:,i] = group_error(i, output["physical"], truth[target])
        accepted[:,i] = output["accepted"]
        probability[:,i] = output["confidence"]
    from .runtime import modes
    geom, pos, accumulated, incremental = estimate["physical"]
    candidates = modes(teacher.position(estimate["feature"], pos), estimate["quality"])
    refined_position = candidates[:,teacher.bundle["position_mode"]]
    pre = errors.clone()
    pre[:,5] = group_error(5, refined_position, truth["pos"])
    initial_position = candidates[:,teacher.bundle["reset_position_mode"]]
    pre[:,1] = group_error(1, initial_position, truth["pos"])
    return (errors[active].cpu(), base_accept[active].cpu(), e[active].cpu(),
            accepted[active].cpu(), probability[active].cpu(), pre[active].cpu())


def store_scores(store, estimate, truth, active, tick, latency, teacher, outputs=None):
    keys = ("original_error", "original_accept", "error", "accept", "probability", "before_embedding")
    for key, val in zip(keys, score_frame(estimate, truth, active, tick, teacher, outputs)):
        if val is not None:
            append(store, key, val)
    append(store, "tick", torch.full((active.sum(),), tick))
    append(store, "lane", torch.from_numpy(np.flatnonzero(active)))
    append(store, "tracker_ms", torch.tensor([latency]))
    append(store, "residual", estimate["quality"][active, 0].cpu())
    append(store, "missing", estimate["quality"][active, 2].bool().cpu())
    append(store, "orientation", estimate["q"][active].cpu())


def sequence_paths(folder, cohort, group):
    return [folder/f"{cohort}-{group:02}-{lane}.npz" for lane in range(BATCH)]


@torch.inference_mode()
def live_bank(root, stage, shard, sim, normal_map, executor, teacher=None):
    from scripts.active_tactile_stage1.stage1_paths import TEACHER
    from scripts.progressive_masking_lewm.online import save_episode
    from scripts.rotation_supervised_lewm.collect import observations
    from scripts.tactile_gawm.sim import FrozenTeacher, goal_bank, reset_scene

    seed_base, repeats = {"audit": (AUDIT_SEED, 2), "offline": (OFFLINE_SEED, 4),
                          "live": (LIVE_SEED, 4)}[stage]
    env, vec = sim.env, sim.vec
    motor = FrozenTeacher(TEACHER, require_original=False).cuda().eval()
    assert motor.metadata["completed"] == 20250
    folder = root/stage
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(cohort, group) for cohort in range(4) for group in range(repeats)]
    for cohort, group in jobs[shard::3 if stage != "audit" else 1]:
        stem = f"{cohort}-{group:02}"
        marker = folder/f"{stem}.json"
        if marker.exists():
            continue
        seed = seed_base + 100*cohort + group
        axes, angles = goal_bank(np.random.default_rng(seed), BATCH, "large" if cohort == 2 else "mixed")
        policy_rng = torch.Generator(device=env.device).manual_seed(seed)
        origin, _ = reset_scene(env, vec, axes, angles, seed)
        env.scene.write_data_to_sim()
        env.sim.forward()
        previous = sim.unscale(env.cur_targets, env.hand_dof_lower_limits, env.hand_dof_upper_limits)
        hold = previous.clone()
        explore = previous.clone()
        noise = torch.zeros_like(previous)
        previous_q = origin
        active = torch.ones(BATCH, dtype=torch.bool, device=env.device)
        records = [{} for _ in range(BATCH)]
        store = {}
        tracker = (teacher.tracker(BATCH, executor) if teacher is not None else Tracker(env.device, normal_map, BATCH, executor=executor)) if stage != "offline" else None
        for tick in range(600):
            frame = observations(sim, previous, origin, previous_q, tick)
            frame.update(zip(("palm_q","palm_p"), palm_pose(sim)))
            keep = active.cpu().numpy()
            if tracker is not None:
                started = time.perf_counter()
                estimate = tracker.measure(Observation(*(frame[k] for k in SENSOR_FIELDS)), keep)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-started)*1000
                outputs = teacher.targets_from_estimate(estimate, tick == 0) if teacher else None
                torch.cuda.synchronize()
                latency = (time.perf_counter()-started)*1000
                store_scores(store, estimate, labels(frame), keep, tick, elapsed, teacher, outputs)
                append(store, "end_to_end_ms", torch.tensor([latency]))
            expert = motor(vec.get_observations()["policy"]).float()
            sample = torch.randn(previous.shape, generator=policy_rng, device=env.device)
            noise = .85*noise + .527*sample
            explore = (.98*explore + .02*hold + .055*sample).clamp(-1,1)
            if cohort == 1:
                action = explore
            elif cohort == 3:
                action = expert + .16*noise if (tick//16)%2 == 0 else explore
            else:
                action = expert
            action = action.clamp(-1,1)
            previous_q = frame["world"]
            _, _, done, _ = vec.step(action)
            frame.update(action=action, terminal=done.bool(), drop=env.reset_terminated.clone())
            lanes = np.flatnonzero(keep)
            for key, values in frame.items():
                values = values.detach().cpu().numpy()
                for lane in lanes:
                    append(records[lane], key, values[lane].copy())
            active &= ~done.bool()
            previous = action
            if not active.any():
                break
        if tracker is not None:
            tracker.close()
        paths = sequence_paths(folder, cohort, group)
        digests = [{key: checksum(np.stack(row[key])) for key in (*SENSOR_FIELDS, "action")} for row in records]
        for path, row in zip(paths, records):
            save_episode(path, row)
        replay_items = [load(path) for path in paths]
        for item, hashes in zip(replay_items, digests):
            if any(checksum(item[key]) != value for key, value in hashes.items()):
                raise RuntimeError(f"Recorded sensor/action replay mismatch in {stage} {stem}")
        if stage == "offline" or (stage == "audit" and group == 0):
            tracker = teacher.tracker(BATCH, executor) if teacher else Tracker(env.device, normal_map, BATCH, executor=executor)
            rerun = {}
            inputs = replay_items if stage == "offline" else [
                {k: v[:120] for k, v in item.items()} for item in replay_items]
            for tick, keep, estimate, truth, elapsed in replay(inputs, tracker):
                store_scores(rerun, estimate, truth, keep, tick, elapsed, teacher)
            tracker.close()
            if stage == "offline":
                store = rerun
            else:
                prefix = torch.cat(store["tick"]) < 120
                torch.testing.assert_close(torch.cat(store["orientation"])[prefix],
                                           torch.cat(rerun["orientation"]), atol=2e-6, rtol=2e-6)
        write_pt(folder/f"{stem}.pt", flush(store))
        jumps = [int((np.linalg.norm(x["f6"].astype(np.float32).reshape(len(x["f6"]),-1),axis=1) > 0).sum()) for x in replay_items]
        atomic(marker, dict(cohort=COHORTS[cohort], seed=seed, angles=angles.tolist(),
                            paths=[str(p) for p in paths], lengths=[len(x["rgb"]) for x in replay_items],
                            drops=[bool(x["drop"].any()) for x in replay_items], contacts=jumps,
                            replay_hashes=digests, replay_verified=True,
                            prediction_replay_verified=stage=="audit" and group==0))
        print(f"{stage} shard={shard} cohort={COHORTS[cohort]} group={group}, {sum(len(x['rgb']) for x in replay_items)} rows", flush=True)
    atomic(folder/f"shard-{shard}-complete.json", {"stage": stage, "shard": shard})
