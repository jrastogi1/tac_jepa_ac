"""Episode-streamed world-model fitting and held-out diagnostics."""
from concurrent.futures import ThreadPoolExecutor
import collections
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

STAGE1 = Path(__file__).resolve().parents[1] / "active_tactile_stage1"
sys.path.insert(0, str(STAGE1))
from scripts.active_tactile_stage1.data import load
from scripts.active_tactile_stage1.model import PHYSICAL, degrees, matrix, objective, rotation
from scripts.active_tactile_stage1.stage1_paths import ROOT, TEACHER, atomic, read, sha
from scripts.active_tactile_stage1.train import stats, write_pt

from .masking import BLIND, FULL, masks
from .model import CONTEXT, SENSORY
from .parallel import EvaluationFeatures, training_encoder

DATA = ROOT / "dataset"
FIELDS = (*SENSORY, *PHYSICAL, "action", "reset", "valid")
DEVICE = "cuda:0"
# The existing LeWM training objective uses this coefficient.
SIGREG = .2


def log(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    random.setstate(state["python"])


def deadline():
    end = int(os.environ.get("SLURM_JOB_END_TIME") or 0)
    return bool(end and time.time() + 240 >= end)


def preflight(out):
    original = read(DATA / "validation.json")
    manifest = read(DATA / "complete.json")
    split = {k: read(DATA / f"{k}-split.json") for k in ("train", "validation", "test")}
    ids = [r["episode"] for rows in split.values() for r in rows]
    seeds = [{r["reset_seed"] for r in rows} for rows in split.values()]
    assert len(ids) == len(set(ids)) == original["episodes"] == len(manifest["shards"])
    assert set(ids) == {r["episode"] for r in manifest["shards"]}
    assert all(not left & right for i, left in enumerate(seeds) for right in seeds[i+1:])
    assert original["verified"] and sum(r["frames"] for r in manifest["shards"]) == original["transitions"]
    assert all(Path(r["path"]).stat().st_size == r["bytes"] for r in manifest["shards"])
    environment = read(DATA / "environment.json")
    assert sha(TEACHER) == environment["teacher_sha256"]
    assert read(Path("runs/tactile-gawm/G0/teacher_qualification.json"))["qualified"]
    assert (environment["physics_hz"], environment["decision_hz"], environment["episode_decisions"]) == (120,30,600)
    assert environment["renderer"] == "synchronized USD mesh raster"
    assert np.allclose(environment["asset"]["collision"][0]["measured_local_side_m"], .072, atol=.0001)
    norm = read(DATA / "stats.json")
    for key, width in dict(rgb=3, f6=576, joint_pos=16, joint_vel=16, previous=16,
                           position=3, angular=3, linear=3).items():
        assert len(norm[key]["mean"]) == len(norm[key]["std"]) == width
        assert np.isfinite(norm[key]["mean"]).all() and np.isfinite(norm[key]["std"]).all()
        assert (np.asarray(norm[key]["std"]) > 0).all()
    atomic(out / "environment.json", environment)
    atomic(out / "dataset.json", dict(validation=original, stats=norm, split_hashes={
        k: sha(DATA / f"{k}-split.json") for k in split}, manifest=sha(DATA / "complete.json")))
    return norm, split


def read_episode(row, schedule, seed):
    if row.get("cached"):
        with np.load(row["path"]) as source:
            data = {key: source[key] for key in source.files}
    else:
        data = load(row["path"])
    n = len(data["valid"])
    if n != row["frames"] or not data["reset"][0] or data["reset"][1:].any():
        raise ValueError(f"Invalid episode boundary in {row['path']}")
    if not np.array_equal(data["action"][:-1], data["previous"][1:]):
        raise ValueError(f"Previous-command alignment failed in {row['path']}")
    data["visible"], data["box"], _ = masks(schedule, seed, n)
    if "rgb" not in data and data["visible"].any():
        raise ValueError("Unmasked replay needs stored RGB")
    return data


def batch(episodes, offsets, length, rgb, device):
    keys = (*FIELDS, "visible", "box", *(("rgb",) if rgb else ()))
    values = {}
    for key in keys:
        first = episodes[0][key]
        result = np.zeros((len(episodes), length, *first.shape[1:]), dtype=first.dtype)
        if key in ("accum", "increment", "geometric"):
            result[..., 0] = 1
        for i, (episode, start) in enumerate(zip(episodes, offsets)):
            section = episode[key][start:start + length]
            result[i, :len(section)] = section
        values[key] = torch.as_tensor(result, device=device)
    return values


def features(encoder, b, full=False, blind=False, extractor=None):
    rgb = None if blind else b.get("rgb")
    visible = b["valid"][..., None].expand_as(b["visible"]) if full else b["visible"]
    return (extractor or encoder.features)(*(b[key] for key in SENSORY), rgb, visible, None if full else b["box"])


def train(model, optimizer, sources, output, updates, *, schedule=FULL, target=None, lanes=16,
          chunk=64, seed=10131, adaptive=False, validation=(), overfit=False):
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    rows = [None] * lanes
    offsets = [0] * lanes
    hidden = model.encoder.initial(lanes)
    target_hidden = hidden.clone()
    zc = hidden.new_zeros(lanes, CONTEXT, 128)
    ac = hidden.new_zeros(lanes, CONTEXT, 16)
    vc = torch.zeros((lanes, CONTEXT), device=device, dtype=torch.bool)
    queued = [None] * lanes
    start, best = 0, float("inf")
    if latest.exists():
        saved = torch.load(latest, weights_only=False, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best = saved["update"], saved["best"]
        rng.bit_generator.state = saved["sampler"]
        restore_rng(saved["rng"])
        rows, offsets, queued = saved["rows"], saved["offsets"], saved["queued"]
        hidden, target_hidden, zc, ac, vc = saved["carry"]

    def save(update):
        write_pt(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), update=update,
                              best=best, sampler=rng.bit_generator.state, rng=rng_state(), rows=rows,
                              offsets=offsets, queued=queued, carry=(hidden, target_hidden, zc, ac, vc)))

    weights = np.asarray([weight for weight, records in sources if records], dtype=float)
    pools = [records for _, records in sources if records]
    weights /= weights.sum()
    counts = collections.Counter()
    seconds = time.monotonic()
    model.requires_grad_(True).train()
    encode = training_encoder(model.encoder)
    if target is not None:
        target.requires_grad_(False).eval()
    encode_target = training_encoder(target) if target is not None else None

    def choose():
        pool = int(rng.choice(len(pools), p=weights))
        counts[str(pool)] += 1
        records = pools[pool]
        return records[int(rng.integers(len(records)))], int(rng.integers(2**62))

    with ThreadPoolExecutor(max_workers=3) as loader:
        def submit(row):
            return loader.submit(read_episode, row[0], schedule, row[1])

        current = [submit(item) if item else None for item in rows]
        prefetched = [submit(item) if item else None for item in queued]
        episodes = [f.result() if f else None for f in current]
        for step in range(start + 1, updates + 1):
            if deadline():
                save(step - 1)
                raise SystemExit(75)
            for i in range(lanes):
                if episodes[i] is None or offsets[i] >= len(episodes[i]["valid"]):
                    if not overfit or rows[i] is None:
                        if prefetched[i] is None:
                            queued[i] = choose()
                            prefetched[i] = submit(queued[i])
                        rows[i], episodes[i] = queued[i], prefetched[i].result()
                    queued[i], prefetched[i] = None, None
                    offsets[i] = 0
                    hidden[:, i] = 0
                    target_hidden[:, i] = 0
                    vc[i] = False
                if not overfit and prefetched[i] is None and offsets[i] + 2 * chunk >= len(episodes[i]["valid"]):
                    queued[i] = choose()
                    prefetched[i] = submit(queued[i])
            # Final blind replay is cached uniformly. Earlier replay uses raw RGB.
            use_rgb = schedule != BLIND and schedule[0] < 1
            roll_target = target is not None and any("target" not in ep for ep in episodes)
            if roll_target and not all("rgb" in ep for ep in episodes):
                raise ValueError("Mixed cached/raw targets must retain RGB until the blind phase")
            b = batch(episodes, offsets, chunk, use_rgb or roll_target, device)
            ref = batch(episodes, [0] * lanes, 1, use_rgb or roll_target, device)
            z, new_hidden = encode(b, ref, hidden.transpose(0, 1).contiguous(), blind=not use_rgb)
            new_hidden = new_hidden.transpose(0, 1).contiguous()
            align = None
            if target is not None:
                with torch.no_grad():
                    if roll_target:
                        align, target_hidden = encode_target(
                            b, ref, target_hidden.transpose(0, 1).contiguous(), full=True)
                        target_hidden = target_hidden.transpose(0, 1).contiguous()
                    else:
                        cache = np.zeros((lanes, chunk, 128), np.float16)
                        for i, (ep, offset) in enumerate(zip(episodes, offsets)):
                            piece = ep["target"][offset:offset + chunk]
                            cache[i, :len(piece)] = piece
                        align = torch.as_tensor(cache, device=device).float()
            all_z = torch.cat((zc, z), 1)
            all_a = torch.cat((ac, b["action"]), 1)
            all_v = torch.cat((vc, b["valid"]), 1)
            prediction = model.predict(all_z, all_a, all_v)[:, CONTEXT - 1:-1]
            keep = b["valid"] & ~b["reset"] & all_v[:, CONTEXT - 1:-1]
            losses = model.losses(z, z if align is None else align, prediction, b, keep, align)
            total = losses["physical"] + losses["dynamics"] + SIGREG * losses["sigreg"]
            if align is not None:
                total = total + losses["alignment"]
            if adaptive:
                lr = 1e-4
            else:
                warmup = min(500, max(1, updates // 10))
                ratio = min(1., step / warmup)
                decay = (1 + math.cos(math.pi * max(0, step - warmup) / max(1, updates - warmup))) / 2
                lr = ratio * (3e-5 + 2.7e-4 * decay)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            measured = step == 1 or step % 100 == 0 or step == updates
            gradient = {}
            if measured:
                for key in ("physical", "dynamics", "alignment", "sigreg"):
                    if key in losses:
                        g, = torch.autograd.grad(losses[key], z, retain_graph=True)
                        gradient[key] = float(g.detach().norm())
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            hidden = new_hidden.detach()
            zc, ac, vc = all_z[:, -CONTEXT:].detach(), all_a[:, -CONTEXT:], all_v[:, -CONTEXT:]
            offsets = [i + chunk for i in offsets]
            if measured:
                elapsed = time.monotonic() - seconds
                log(output / "loss.jsonl", dict(update=step, seconds=elapsed, lr=lr, total=float(total.detach()),
                    grad_norm=float(grad_norm), latent_gradient=gradient, replay_draws=dict(counts),
                    peak_vram=torch.cuda.max_memory_allocated(),
                    peak_vram_per_gpu=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())], **{k: float(v.detach()) for k, v in losses.items()}))
            if validation and (step % 1000 == 0 or step == updates):
                result = evaluate(model, validation, device)
                atomic(output / f"validation-{step:05d}.json", result)
                score = result["physical"]["accum"]["mean"]
                if score < best:
                    best = score
                    write_pt(output / "best.pt", dict(model=model.state_dict(), update=step, score=score))
                model.train()
            if step % 100 == 0 or step == updates:
                save(step)
    atomic(output / "complete.json", dict(updates=updates))


@torch.inference_mode()
def evaluate(model, rows, device, schedule=FULL, target=None, multi=False):
    model.eval()
    extractor = EvaluationFeatures(model.encoder)
    target_extractor = EvaluationFeatures(target) if target is not None else None
    values = collections.defaultdict(list)
    by_time = collections.defaultdict(list)
    motion = collections.defaultdict(list)
    latent = []
    variation = []
    motion_horizon = collections.defaultdict(list)
    horizon = collections.defaultdict(list)
    rng = np.random.default_rng(187777)
    for item in rows:
        if deadline():
            raise SystemExit(75)
        episode = read_episode(item, schedule, int(rng.integers(2**62)))
        n = len(episode["valid"])
        hidden = model.encoder.initial(1)
        reference = None
        history = []
        for start in range(0, n, 32):
            b = batch([episode], [start], min(32, n - start), "rgb" in episode, device)
            f = features(model.encoder, b, blind=schedule[0] == 1, extractor=extractor)
            if reference is None:
                reference = f[:, 0]
            z, hidden = model.encoder.sequence(f, reference, hidden)
            history.append(z)
            _, metric = objective(model.encoder, z, b, want_metrics=True, exact_reset=True)
            for k, m in metric.items():
                errors = m.flatten().cpu().numpy()
                if k == "accum" and start == 0:
                    errors[0] = 0.
                values[k].extend(errors[1:] if k == "increment" and start == 0 else errors)
                if k == "accum":
                    horizon["identity_accum"].extend(degrees(torch.eye(3, device=device),
                                                               rotation(b[k])).flatten().cpu().tolist())
                if k == "accum":
                    for i, error in enumerate(errors, start):
                        if i <= 32 or i in (64, 128, 256, 512):
                            by_time[str(i)].append(error)
                        if i == n - 1:
                            by_time["final"].append(error)
            magnitude = degrees(torch.eye(3, device=device), rotation(b["increment"])).flatten().cpu().numpy()
            for i, (actual, estimated) in enumerate(zip(magnitude, metric["increment"].flatten().cpu().numpy()), start):
                if i:
                    key = str(np.searchsorted([.25, 1., 3., 10.], actual))
                    motion[key].append((float(actual), float(estimated)))
        z = torch.cat(history, 1)
        if "teacher_accum_error" in episode and target is not None:
            values["teacher_accum"].extend(episode["teacher_accum_error"])
        latent.append(z[0, ::8].cpu())
        if n < 2:
            continue
        variation.append(float((z[:, 1:] - z[:, :-1]).norm(dim=-1).mean()))
        actual_pose = rotation(torch.as_tensor(episode["accum"], device=device))
        predicted_increment = matrix(model.encoder.heads["increment"](z[0]))
        predicted_relative = predicted_increment[1:]
        for hop in range(1, min(16, n-1)+1):
            if hop > 1:
                predicted_relative = predicted_increment[hop:] @ predicted_relative[:-1]
            if hop in (4, 8, 16):
                actual_relative = actual_pose[hop:] @ actual_pose[:-hop].transpose(-1, -2)
                error = degrees(predicted_relative, actual_relative)
                persistence = degrees(torch.eye(3, device=device), actual_relative)
                motion_horizon[str(hop)].extend(zip(error.cpu().tolist(), persistence.cpu().tolist()))
        a = torch.as_tensor(episode["action"], device=device)[None]
        v = torch.ones_like(a[..., 0], dtype=torch.bool)
        if "target" in episode and target is not None:
            label = torch.as_tensor(episode["target"], device=device)[None].float()
        elif target is not None:
            sections = []
            th = target.initial(1)
            tref = None
            for start in range(0, n, 32):
                tb = batch([episode], [start], min(32, n - start), True, device)
                tf = features(target, tb, True, extractor=target_extractor)
                if tref is None:
                    tref = tf[:, 0]
                tz, th = target.sequence(tf, tref, th)
                sections.append(tz)
            label = torch.cat(sections, 1)
        else:
            label = z
        if target is not None:
            values["alignment"].append(float((z-label).square().mean()))
        for key, estimate in dict(true=model.predict(z, a, v), persistence=z,
                                  shuffled=model.predict(z, a.roll(n//2, 1), v),
                                  zero=model.predict(z, torch.zeros_like(a), v),
                                  episode_mean=label.mean(1, keepdim=True).expand_as(z)).items():
            horizon[key].append(float((estimate[:, :-1] - label[:, 1:]).square().mean()))
        if multi:
            starts = range(CONTEXT - 1, n - 32, 32)
            if starts:
                idx = torch.tensor(list(starts), device=device)
                context = idx[:, None] + torch.arange(1 - CONTEXT, 1, device=device)
                future = idx[:, None] + torch.arange(32, device=device)
                predicted = model.rollout(z[0, context], a[0, context[:, :-1]], v[0, context], a[0, future])
                for h in (1, 4, 8, 16, 32):
                    horizon[f"open_{h}"].append(float((predicted[:, h-1] - label[0, idx+h]).square().mean()))
                    estimate = model.encoder.predictions(predicted[:, h-1])["accum"]
                    horizon[f"open_accum_{h}"].extend(degrees(estimate, actual_pose[idx+h]).cpu().tolist())
    z = torch.cat(latent).float()
    covariance = (z - z.mean(0)).T @ (z - z.mean(0)) / max(len(z)-1, 1)
    eigen = torch.linalg.eigvalsh(covariance).clamp_min(0)
    p = eigen / eigen.sum().clamp_min(1e-12)
    return dict(physical={k: stats(v) if k in ("accum", "increment", "geometric", "alignment", "teacher_accum")
                          else dict(rmse=float(np.sqrt(np.mean(v)))) for k, v in values.items()},
                accumulated_by_decision={k: stats(v) for k, v in by_time.items()},
                incremental_by_motion={k: dict(n=len(v), zero_mean=float(np.mean(v, 0)[0]),
                                                predicted_mean=float(np.mean(v, 0)[1])) for k, v in motion.items()},
                relative_motion={k: dict(predicted=stats([p for p, _ in v]),
                                           persistence=stats([p for _, p in v])) for k, v in motion_horizon.items()},
                dynamics={k: stats(v) for k, v in horizon.items()},
                latent=dict(temporal_variation=float(np.mean(variation)) if variation else 0., effective_rank=float(torch.exp(-torch.special.xlogy(p, p).sum())),
                            std=covariance.diag().sqrt().tolist(), covariance=covariance.tolist(),
                            norm=float(z.norm(dim=-1).mean()),
                            cosine=float(torch.nn.functional.cosine_similarity(z, z.roll(1, 0)).mean())))
