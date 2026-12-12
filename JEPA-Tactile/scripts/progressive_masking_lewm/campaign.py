"""Resumable single-GPU PM-LeWM campaign."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from .masking import BLIND, FULL, SCHEDULE
from .model import SENSORY, WorldModel, policy_features
from .parallel import EvaluationFeatures, gpu_pair
from .offline import (DATA, DEVICE, SIGREG, atomic, batch, deadline, evaluate as state_eval,
                      features, log, preflight, read, read_episode, train, write_pt)

SEED = 504367001
DEV_SEED = 505876001
LOCKED_SEED = 608492001
BLOCK_TRANSITIONS = 1_048_576


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, fused=True)


def make_model(stats):
    model = WorldModel(stats).to(DEVICE)
    model.encoder.optimize_training()
    return model


def setup(args):
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    random.seed(SEED)
    count = torch.cuda.device_count()
    expected = int(os.environ.get("PM_LEWM_GPU_COUNT", "1"))
    if count != expected or any("A4000" not in torch.cuda.get_device_name(i) for i in range(count)):
        raise RuntimeError(f"PM-LeWM requires {expected} assigned RTX A4000 GPUs")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic(args.output / "execution-topology.json", {
        "job": os.environ.get("SLURM_JOB_ID"), "gpus": count,
        "devices": [torch.cuda.get_device_name(i) for i in range(count)],
        "training": "encoder episode lanes and PPO minibatches" if count == 2 else "single device",
        "validation": "batched feature extraction on both GPUs" if count == 2 else "single device",
    })
    if not (args.output / "resolved.json").exists():
        free = shutil.disk_usage(args.output).free
        minimum = (1 if args.smoke else 12) * 1024**3
        if free < minimum:
            raise RuntimeError(f"Run volume has {free} bytes free, requires {minimum}")
    resolved = dict(smoke=args.smoke, seed=SEED, dev_seed=DEV_SEED, locked_seed=LOCKED_SEED,
                    environments=args.envs, rollout=args.steps, replay_lanes=args.replay,
                    offline_updates=25_000, pilot_updates=1_000, batch_lanes=16, chunk=64,
                    block_transitions=BLOCK_TRANSITIONS, block_adaptation_updates=1_000,
                    bc_updates=5_000, sigreg=SIGREG, gravity_task="stock precision Allegro",
                    mask_schedule=SCHEDULE, world_y_repeats=500,
                    gpu=torch.cuda.get_device_name(0), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                    source={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(Path(__file__).parent.glob("*.py"))})
    resolved = json.loads(json.dumps(resolved))
    registered = args.output / "resolved.json"
    if registered.exists():
        existing = read(registered)
        current, prior = resolved.copy(), existing.copy()
        current.pop("source")
        prior.pop("source")
        if current != prior:
            raise RuntimeError("Resolved configuration differs from the registered run")
        if existing["source"] != resolved["source"]:
            log(args.output / "source-revisions.jsonl", resolved["source"])
    else:
        atomic(registered, resolved)


def parallel(root):
    return (root / "evaluation-job-id").exists()


def wait_for(root, path, *, worker=False):
    while not path.exists():
        if (root / "complete.json").exists():
            return False
        error = root / "evaluation-error.json"
        if not worker and error.exists():
            raise RuntimeError(f"Parallel evaluation failed. See {error}")
        if deadline():
            raise SystemExit(75)
        time.sleep(15)
    return True


def offline(args):
    setup(args)
    norm, splits = preflight(args.output)
    from .verify import verify
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.backends.cudnn.flags(allow_tf32=False):
            verify(args.output / "numerical.json", "cuda")
    finally:
        torch.set_float32_matmul_precision(precision)
    if args.stage == "offline-pilot":
        offline_pilot(args, norm, splits)
        return
    world = make_model(norm)
    production = args.output / "pretraining"
    train(world, optimizer(world), [(1, splits["train"])], production, 25_000,
          validation=splits["validation"][:32])
    world.load_state_dict(torch.load(production / "best.pt", weights_only=True)["model"])
    if parallel(args.output) and not (production / "test-diagnostics.json").exists():
        atomic(production / "parallel-test.json", {"checkpoint": str(production / "best.pt")})
    for key in ("validation", "test"):
        destination = production / f"{key}-diagnostics.json"
        if not destination.exists():
            if key == "test" and parallel(args.output):
                wait_for(args.output, destination)
            else:
                atomic(destination, state_eval(world, splits[key], DEVICE, multi=True))
    atomic(args.output / "offline-complete.json", {"checkpoint": str(production / "best.pt"), "smoke": False})


def offline_pilot(args, norm, splits):
    world = make_model(norm)
    steps = 2 if args.smoke else 100
    pilot_out = args.output / "pilot" / "overfit"
    train(world, optimizer(world), [(1, splits["train"][:2])], pilot_out, steps,
          lanes=2, chunk=16 if args.smoke else 64, overfit=True)
    world = make_model(norm)
    trial = args.output / "pilot" / "full"
    train(world, optimizer(world), [(1, splits["train"])], trial, 2 if args.smoke else 1000,
          lanes=2 if args.smoke else 16, validation=splits["validation"][:2 if args.smoke else 16])
    atomic(args.output / "offline-pilot-complete.json", {"checkpoint": str(trial / "best.pt"), "smoke": args.smoke})


def clone_actor(world, alg, records, path, smoke):
    if path.exists():
        alg.policy.load_state_dict(torch.load(path, weights_only=True))
        return
    world.eval().requires_grad_(False)
    samples, commands = [], []
    extractor = EvaluationFeatures(world.encoder)
    perm = np.random.default_rng(1113).permutation(len(records))
    with torch.no_grad():
        count = 2 if smoke else 256
        for i in perm[:count]:
            row = records[i]
            episode = read_episode(row, FULL, 0)
            hidden = world.encoder.initial(1)
            reference = None
            from scripts.active_tactile_stage1.model import rotation
            for start in range(0, row["frames"], 64):
                b = batch([episode], [start], min(64, row["frames"]-start), True, DEVICE)
                f = features(world.encoder, b, extractor=extractor)
                if reference is None:
                    reference = f[:, 0]
                z, hidden = world.encoder.sequence(f, reference, hidden)
                goal = torch.as_tensor(episode["goal"][start:start+64], device=DEVICE)
                goal = rotation(goal)[..., :2].transpose(-1, -2).flatten(-2)
                remaining = 1-torch.arange(start, start+len(goal), device=DEVICE)/600
                vector = policy_features(world.encoder, z[0], *(b[k][0] for k in SENSORY[1:]), goal, remaining)
                samples.append(vector)
                commands.append(b["action"][0])
    x, y = torch.cat(samples), torch.cat(commands).float()
    opt = torch.optim.AdamW(alg.policy.actor.parameters(), lr=3e-4, fused=True)
    actor = torch.nn.DataParallel(alg.policy.actor, device_ids=[0, 1]) if gpu_pair(alg.policy) else alg.policy.actor
    for step in range(2 if smoke else 5_000):
        idx = torch.randint(len(x), (512,), device=DEVICE)
        diff = actor(x[idx]) - y[idx]
        loss = diff.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            log(path.with_suffix(".jsonl"), {"update": step + 1, "mse": float(loss.detach())})
    with torch.no_grad():
        alg.policy.log_std.copy_(diff.detach().square().mean(0).sqrt().clamp(.05, .35).log())
    write_pt(path, alg.policy.state_dict())


def resume_policy(alg, path):
    saved = torch.load(path, map_location=DEVICE, weights_only=False)
    alg.policy.load_state_dict(saved["policy"])
    alg.optimizer.load_state_dict(saved["optimizer"])
    alg.learning_rate = saved["lr"]
    restore_rng(saved["rng"])


def production_sources(splits, recent, older, block):
    if block >= 18:
        return [(0.7, [r for r in recent if r["blind"] and r["cached"]]),
                (0.3, [r for r in older if r["blind"] and r["cached"]])]
    if block <= 5:
        return [(.5, recent), (.2, older), (.3, splits["train"])]
    return [(.60, recent), (.25, older), (.15, splits["train"])]


def diagnostics(world, rows, directory, schedule, target, limit=12):
    path = directory / "state-dynamics.json"
    if not path.exists():
        atomic(path, state_eval(world, rows[:limit], DEVICE, schedule=schedule, target=target, multi=True))
    if target is not None and schedule[0] < 1 and not (directory / "target-diagnostics.json").exists():
        reference = copy.deepcopy(world)
        reference.encoder.load_state_dict(target.state_dict())
        atomic(directory / "target-diagnostics.json", state_eval(reference, rows[:limit], DEVICE, multi=False))
    return read(path)


def gate(args, world, directory, evaluation, measurements, splits):
    offline = read(args.output / "pretraining" / "test-diagnostics.json")
    acc = offline["physical"]["accum"]
    end = offline["accumulated_by_decision"]["final"]
    exploratory = state_eval(world, [r for r in splits["test"] if r["group"] == "explore"], DEVICE)
    dyn = measurements["dynamics"]
    current = measurements["physical"]["accum"]["mean"]
    criteria = dict(mixed=evaluation["groups"]["mixed"]["success"]["rate"] >= .8,
                    half_turn=evaluation["groups"]["half-turn"]["success"]["rate"] >= .7,
                    retained=evaluation["all"]["retention"]["rate"] >= .9,
                    haar=evaluation["groups"]["haar"]["success"]["rate"] >= .7,
                    orientation=current < dyn["identity_accum"]["mean"],
                    action_dependence=dyn["true"]["mean"] < min(dyn["shuffled"]["mean"], dyn["persistence"]["mean"]),
                    numerical=read(args.output / "numerical.json")["passed"])
    record = dict(qualified=all(criteria.values()), criteria=criteria,
                  original_stage1=dict(median_le_3=acc["median"] <= 3, within_5_ge_80pct=acc["within"]["5"] >= .8,
                  p90_le_10=acc["p90"] <= 10, final_median_le_5=end["median"] <= 5,
                  exploratory_median_le_5=exploratory["physical"]["accum"]["median"] <= 5),
                  full_vision=evaluation, state=measurements)
    atomic(args.output / "qualification.json", record)
    return record["qualified"]


def evaluate_block(sim, world, alg, target, schedule, dev, bdir, block):
    from .online import evaluate
    if (bdir / "development.json").exists():
        return
    diagnostics(world, read(bdir / "replay.json"), bdir, schedule, target)
    results = {}
    for key, condition in (("full", FULL), ("scheduled", schedule), ("blind", BLIND)):
        if condition in (FULL, BLIND) and key == "scheduled":
            results[key] = results["full"] if condition == FULL else None
            continue
        results[key] = evaluate(sim, world, alg.policy, condition, dev, DEV_SEED,
                                bdir / f"dev-{key}", video=block in (1, 5, 11, 17, 25))
    if results["scheduled"] is None:
        results["scheduled"] = results["blind"]
    atomic(bdir / "development.json", results)


def online(args):
    from .online import Simulation, algorithm, evaluate, evaluation_bank, ppo
    setup(args)
    norm = read(DATA / "stats.json")
    splits = {k: read(DATA / f"{k}-split.json") for k in ("train", "validation", "test")}
    pilot_only = args.stage == "online-pilot"
    source = "offline-pilot-complete.json" if pilot_only else "offline-complete.json"
    offline_checkpoint = read(args.output / source)["checkpoint"]
    world = make_model(norm)
    world.load_state_dict(torch.load(offline_checkpoint, weights_only=True)["model"])
    sim = Simulation(args.envs, SEED)
    dev = evaluation_bank(DEV_SEED, 2 if args.smoke else 64)
    locked = evaluation_bank(LOCKED_SEED, 64, include_world=True, world_repeats=500)
    atomic(args.output / "development-bank.json", dict(seed=DEV_SEED, bank=dev))
    atomic(args.output / "locked-bank.json", dict(seed=LOCKED_SEED, bank=locked))
    if pilot_only:
        pilot(args, world, sim, splits)
        atomic(args.output / "online-pilot-complete.json", {"verified": True})
        if args.smoke:
            atomic(args.output / "complete.json", {"state": "smoke complete"})
        return
    world.load_state_dict(torch.load(offline_checkpoint, weights_only=True)["model"])
    target_path = args.output / "frozen.pt"
    if target_path.exists():
        frozen_manifest = args.output / "frozen.json"
        if frozen_manifest.exists():
            with target_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != read(frozen_manifest)["sha256"]:
                raise RuntimeError("The frozen target no longer matches its registered digest")
        target = copy.deepcopy(world.encoder).requires_grad_(False).eval()
        target.load_state_dict(torch.load(target_path, weights_only=True))
    else:
        target = None
    alg = algorithm(sim.device, sim.n, args.steps)
    updates, remainder = divmod(BLOCK_TRANSITIONS, args.steps*sim.n)
    if remainder:
        raise ValueError("The selected rollout geometry must divide the block budget")
    completed = []
    for block, schedule in enumerate(SCHEDULE, 1):
        bdir = args.output / f"block-{block:02}"
        bdir.mkdir(exist_ok=True)
        marker = bdir / "complete.json"
        checkpoint = bdir / "model.pt"
        if marker.exists():
            completed.append(read(bdir / "replay.json"))
            world.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
            resume_policy(alg, bdir / "policy.pt")
            if block == 5 and not read(args.output / "qualification.json")["qualified"]:
                return
            continue
        if block > 5 and (target is None or not read(args.output / "qualification.json")["qualified"]):
            raise RuntimeError("Production masking requires a qualified full-vision model and frozen target")
        if not checkpoint.exists():
            last = completed[-1] if completed else []
            older = [r for collection in completed[:-1] for r in collection]
            if block <= 17:
                older = [r for r in older if not r["cached"]]
            sources = production_sources(splits, last, older, block)
            learning = optimizer(world)
            if block > 1:
                previous = args.output / f"block-{block-1:02}" / "model.pt"
                learning.load_state_dict(torch.load(previous, weights_only=True)["optimizer"])
            train(world, learning, sources, bdir / "adaptation", 1000, schedule=schedule,
                  target=target if block > 5 else None, adaptive=True, seed=SEED+block)
            write_pt(checkpoint, {"model": world.state_dict(), "optimizer": learning.state_dict(),
                                  "block": block, "world_updates": 25000+1000*block})
        world.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
        if block == 1:
            clone_actor(world, alg, [r for r in splits["train"] if r["group"] != "explore"],
                        args.output / "initial-actor.pt", False)
        rows = ppo(sim, world, alg, target if block > 5 else None, schedule, bdir, block,
                   SEED+block*10000, updates, args.steps, args.replay)
        if parallel(args.output):
            atomic(bdir / "evaluation-request.json", {"block": block})
            if block != 5:
                atomic(marker, {"block": block, "transitions": block*BLOCK_TRANSITIONS})
                completed.append(rows)
                continue
            wait_for(args.output, bdir / "development.json")
        else:
            evaluate_block(sim, world, alg, target if block > 5 else None, schedule, dev, bdir, block)
        results = read(bdir / "development.json")
        measurements = read(bdir / "state-dynamics.json")
        if block == 5:
            if not gate(args, world, bdir, results["full"], measurements, splits):
                atomic(marker, {"block": block, "qualification": "failed", "transitions": block*BLOCK_TRANSITIONS})
                atomic(args.output / "complete.json", {"state": "stopped at full-vision qualification"})
                from .report import report
                report(args.output)
                return
            write_pt(target_path, world.encoder.state_dict())
            target = copy.deepcopy(world.encoder).requires_grad_(False).eval()
            with target_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            atomic(args.output / "frozen.json", dict(source=str(checkpoint), block=5, sha256=digest))
        atomic(marker, {"block": block, "transitions": block*BLOCK_TRANSITIONS})
        completed.append(rows)
    if parallel(args.output):
        for block in range(1, 26):
            wait_for(args.output, args.output / f"block-{block:02}" / "development.json")
    selection(args, world, sim, alg, dev, locked)


def pilot(args, world, sim, splits):
    from .online import algorithm, ppo
    root = args.output / "pilot" / "online"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "complete.json").exists():
        return
    alg = algorithm(sim.device, sim.n, args.steps)
    clean = root / "clean"
    clean.mkdir(exist_ok=True)
    write_pt(clean / "model.pt", world.state_dict())
    rows = ppo(sim, world, alg, None, FULL, clean, 0, SEED+333, 1 if args.smoke else 6,
               args.steps, args.replay)
    frozen = copy.deepcopy(world.encoder).requires_grad_(False).eval()
    frozen_state = {k: v.clone() for k,v in frozen.state_dict().items()}
    policy_state = {k: v.clone() for k,v in alg.policy.state_dict().items()}
    masked = root / "masked"
    masked.mkdir(exist_ok=True)
    schedule = (.5, .4, .5, 8)
    train(world, optimizer(world), [(1, rows or splits["train"])], masked / "adaptation",
          2 if args.smoke else 8, schedule=schedule, target=frozen, lanes=2, chunk=16)
    for key, value in alg.policy.state_dict().items():
        torch.testing.assert_close(value, policy_state[key], rtol=0, atol=0)
    write_pt(masked / "model.pt", world.state_dict())
    online_state = {k: v.clone() for k, v in world.state_dict().items()}
    ppo(sim, world, alg, frozen, schedule, masked, 0, SEED+444, 1 if args.smoke else 2,
        args.steps, args.replay)
    for key, value in frozen.state_dict().items():
        torch.testing.assert_close(value, frozen_state[key], rtol=0, atol=0)
    for key, value in world.state_dict().items():
        torch.testing.assert_close(value, online_state[key], rtol=0, atol=0)
    atomic(root / "complete.json", dict(clean_episodes=len(rows), ppo_frozen=True, target_frozen=True,
                                        world_update_policy_frozen=True, likelihood_reproduced=True))


def selection(args, world, sim, alg, dev, locked):
    from .online import evaluate
    from .report import report
    candidates = []
    for block in range(18, 26):
        path = args.output / f"block-{block:02}"
        blind = read(path / "development.json")["blind"]["all"]
        candidates.append((blind["success"]["rate"], blind["retention"]["rate"], -blind["median_error"], block))
    winner = max(candidates)[-1]
    checkpoint = args.output / f"block-{winner:02}"
    atomic(args.output / "selection.json", dict(block=winner, checkpoint=str(checkpoint), criteria=candidates))
    world.load_state_dict(torch.load(checkpoint / "model.pt", weights_only=True)["model"])
    resume_policy(alg, checkpoint / "policy.pt")
    if parallel(args.output):
        from .online import summarize
        atomic(args.output / "locked-parallel.json", {"checkpoint": str(checkpoint)})
        evaluate(sim, world, alg.policy, BLIND, locked, LOCKED_SEED, args.output / "locked", video=True, shard=0)
        wait_for(args.output, args.output / "locked-worker-complete.json")
        rows = [r for p in sorted((args.output / "locked").glob("batch-*.json")) for r in read(p)]
        if len(rows) != len(locked):
            raise RuntimeError("Parallel locked evaluation is incomplete")
        atomic(args.output / "locked" / "summary.json", summarize(rows))
    else:
        evaluate(sim, world, alg.policy, BLIND, locked, LOCKED_SEED, args.output / "locked", video=True)
    analysis_bank = locked[:320]
    for intervention in ("zero", "mean", "hold"):
        evaluate(sim, world, alg.policy, BLIND, analysis_bank, LOCKED_SEED,
                 args.output / f"tactile-{intervention}", intervention=intervention)
    evaluate(sim, world, alg.policy, BLIND, analysis_bank, LOCKED_SEED, args.output / "tactile-intact")
    export(world, alg.policy, args.output)
    report(args.output)
    atomic(args.output / "complete.json", {"state": "complete", "selected_block": winner})


def evaluation_worker(args, *, offline_only=False):
    from .online import Simulation, algorithm, evaluate
    root = args.output
    config = read(root / "resolved.json")
    for key, attr in (("environments", "envs"), ("rollout", "steps"), ("replay_lanes", "replay"), ("smoke", "smoke")):
        setattr(args, attr, config[key])
    setup(args)
    world = make_model(read(DATA / "stats.json"))
    if offline_only:
        stage = root / "pretraining"
        request = stage / "parallel-test.json"
        destination = stage / "test-diagnostics.json"
        while not destination.exists() and not (root / "complete.json").exists():
            if request.exists():
                world.load_state_dict(torch.load(read(request)["checkpoint"], weights_only=True)["model"])
                rows = read(DATA / "test-split.json")
                atomic(destination, state_eval(world, rows, DEVICE, multi=True))
                break
            if deadline():
                raise SystemExit(75)
            time.sleep(15)
        return
    if (root / "complete.json").exists():
        return
    sim = Simulation(args.envs, SEED)
    alg = algorithm(sim.device, sim.n, args.steps)
    dev = read(root / "development-bank.json")["bank"]
    target = None
    for block, schedule in enumerate(SCHEDULE, 1):
        bdir = root / f"block-{block:02}"
        while not (bdir / "development.json").exists() and not (root / "complete.json").exists():
            if (bdir / "evaluation-request.json").exists():
                if block > 5 and target is None:
                    target = copy.deepcopy(world.encoder).requires_grad_(False).eval()
                    target.load_state_dict(torch.load(root / "frozen.pt", weights_only=True))
                world.load_state_dict(torch.load(bdir / "model.pt", weights_only=True)["model"])
                resume_policy(alg, bdir / "policy.pt")
                evaluate_block(sim, world, alg, target, schedule, dev, bdir, block)
            elif deadline():
                raise SystemExit(75)
            else:
                time.sleep(15)
        if (root / "complete.json").exists():
            return
    if not wait_for(root, root / "locked-parallel.json", worker=True):
        return
    checkpoint = Path(read(root / "locked-parallel.json")["checkpoint"])
    world.load_state_dict(torch.load(checkpoint / "model.pt", weights_only=True)["model"])
    resume_policy(alg, checkpoint / "policy.pt")
    bank = read(root / "locked-bank.json")["bank"]
    evaluate(sim, world, alg.policy, BLIND, bank, LOCKED_SEED, root / "locked", shard=1)
    atomic(root / "locked-worker-complete.json", {"shard": 1})


def export(world, policy, output):
    from .verify import BlindRuntime, example
    runtime = BlindRuntime(copy.deepcopy(world.encoder).cpu().eval(), copy.deepcopy(policy.actor).cpu().eval())
    inputs = example("cpu")
    with torch.no_grad():
        expected = runtime(*inputs)
        traced = torch.jit.trace(runtime, inputs)
        for actual, required in zip(traced(*inputs), expected):
            torch.testing.assert_close(actual, required)
    destination = output / "blind-policy.torchscript"
    traced.save(str(destination.with_suffix(".pending")))
    destination.with_suffix(".pending").replace(destination)
    write_pt(output / "diagnostic-heads.pt", {"predictor": world.predictor.state_dict(),
              "physical": world.encoder.heads.state_dict(), "stats": read(DATA / "stats.json")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("offline-pilot", "online-pilot", "offline", "online", "report", "worker-offline", "worker-online"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--replay", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 0 < args.replay <= args.envs:
        parser.error("replay lanes must be positive and at most the environment count")
    if args.stage.startswith("offline"):
        offline(args)
    elif args.stage == "worker-offline":
        evaluation_worker(args, offline_only=True)
    elif args.stage.startswith("online") or args.stage == "worker-online":
        from scripts.tactile_gawm.sim import launch
        def run(options):
            try:
                if args.stage == "worker-online":
                    evaluation_worker(options)
                else:
                    online(options)
            except SystemExit as error:
                if error.code == 75:
                    os._exit(75)
                raise
        launch(run, args)
    else:
        from .report import report
        report(args.output)


if __name__ == "__main__":
    main()
