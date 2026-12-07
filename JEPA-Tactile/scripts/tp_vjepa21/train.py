"""Run the real-data smoke gate or resume the primary TP-VJEPA 2.1 run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .dataset import SensoryBank, digest, publish, read, verify
from .diagnostics import diagnostics
from .loss import objective
from .masking import masks
from .model import JEPA, MOMENTUM

CONFIG = Path(__file__).with_name("config.json")


def schedules(step, config):
    if step >= config["updates"] and "cooldown" in config:
        cooldown = config["cooldown"]
        progress = min(1., (step - config["updates"]) / max(cooldown["updates"] - 1, 1))
        remaining = (1 + math.cos(math.pi * progress)) / 2
        return cooldown["final_lr"] + (config["peak_lr"] - cooldown["final_lr"]) * remaining, config["context_weight"]
    lr_fraction = min(1., step / config["warmup"])
    lr = config["initial_lr"] + lr_fraction * (config["peak_lr"] - config["initial_lr"])
    context = (step - config["context_start"]) / (config["context_full"] - config["context_start"])
    return lr, config["context_weight"] * min(max(context, 0.), 1.)


def build(out, device):
    articulation = read(out / "articulation.json")
    statistics = read(out / "cache" / "normalization.json")
    model = JEPA(articulation["joints"], statistics["mean"], statistics["std"]).to(device)
    return model, articulation


def optimizer_for(model, config):
    regular, exempt = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (exempt if "bias" in name or parameter.ndim == 1 else regular).append(parameter)
    return torch.optim.AdamW([dict(params=regular), dict(params=exempt, weight_decay=0.)],
                             lr=config["initial_lr"], weight_decay=config["weight_decay"],
                             fused=next(model.parameters()).is_cuda)


def resume(path, model, optimizer, config, data_hash):
    state = torch.load(path, map_location="cpu", weights_only=True)
    verify(state["config"] == config and state["data_hash"] == data_hash, "Checkpoint recipe or data changed")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.random.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["update"]


def checkpoint(path, model, optimizer, config, articulation, data_hash, update):
    pending = path.with_suffix(".pending")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                    articulation=articulation, data_hash=data_hash, update=update,
                    torch_rng=torch.random.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
                    next_sampling_index=update, next_mask_index=update,
                    schedule=dict(zip(("lr", "context_weight"), schedules(update, config)))),
               pending)
    pending.replace(path)


def log_line(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def precision(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def loss_on_batch(model, inputs, seed, index, weight, device):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    sensory = torch.from_numpy(inputs)
    if device.type == "cuda":
        sensory = sensory.pin_memory()
    sensory = sensory.to(device, non_blocking=device.type == "cuda")
    mask = masks(rng, len(sensory), sensory.shape[1], device)
    with precision(device):
        target, valid, outputs = model(sensory, mask)
        return objective(target, valid, outputs, mask, weight)


@torch.no_grad()
def validate(model, bank, config, step, device, n=8):
    model.eval()
    metrics = {}
    lr, context = schedules(step, config)
    for index in range(n):
        x = bank.sample(config["seed"] + 13, index, config["microbatch"])
        total, breakdown = loss_on_batch(model, x, config["seed"] + 17, index, context, device)
        for key, value in dict(total=total, **breakdown).items():
            metrics[key] = metrics.get(key, 0.) + value.item() / n
    model.train()
    return dict(step=step, lr=lr, context_weight=context, **metrics)


def update(model, optimizer, inputs, config, step, device):
    lr, context = schedules(step, config)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    metrics = {}
    microbatch = config["microbatch"]
    count = len(inputs) // microbatch
    for index in range(count):
        data = inputs[index * microbatch:(index + 1) * microbatch]
        loss, breakdown = loss_on_batch(model, data, config["seed"] + 31, step * count + index, context, device)
        (loss / count).backward()
        for key, value in dict(total=loss.detach(), **breakdown).items():
            metrics[key] = metrics.get(key, 0.) + value / count
    gradient = {}
    for name, module in (("encoder", model.online), ("predictor", model.predictor)):
        norms = torch.stack([parameter.grad.detach().norm() for parameter in module.parameters()
                             if parameter.grad is not None])
        gradient[name] = float(norms.norm())
    numerical = torch.stack([metrics["total"], *[value for value in metrics.values()]])
    verify(torch.isfinite(numerical).all().item() and all(np.isfinite(v) and v > 0 for v in gradient.values()),
           f"Invalid training step {step}: gradient norms {gradient}, loss {metrics['total']}")
    optimizer.step()
    model.update_target()
    return dict(lr=lr, context_weight=context, gradient=gradient, **{k: v.item() for k, v in metrics.items()})


@torch.no_grad()
def ema_gap(model):
    delta = sum((a - b).square().sum() for a, b in zip(model.online.parameters(), model.target.parameters()))
    scale = sum(a.square().sum() for a in model.online.parameters())
    return (delta / scale).sqrt().item()


def main(args):
    out = args.output
    model_run = out / "training"
    model_run.mkdir(exist_ok=True)
    config = read(CONFIG)
    verify(config["batch"] % config["microbatch"] == 0 and config["ema"] == MOMENTUM, "Invalid recipe")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(config["seed"])
    data_path = out / "dataset.json"
    data_hash = digest(data_path)
    info = read(data_path)
    for name, field in (("index", "sensory_index_sha256"), ("normalization", "normalization_sha256")):
        verify(digest(out / "cache" / f"{name}.json") == info[field], f"Cache metadata changed: {name}")
    cooling = args.phase == "cooldown"
    recipe = config
    if cooling:
        cooldown = read(Path(__file__).with_name("cooldown.json"))
        recipe = dict(config, cooldown=cooldown, clip=cooldown["clip"], microbatch=cooldown["microbatch"])
    train = SensoryBank(out / "cache", "train", recipe["clip"])
    valid = SensoryBank(out / "cache", "validation", recipe["clip"])
    model, articulation = build(out, device)
    optimizer = optimizer_for(model, config)
    production = args.phase != "smoke"
    filename = lambda n: model_run / f"step-{n:05}.pt"
    if production:
        proof = read(model_run / "smoke-pass.json")
        verify(proof["updates"] == 100 and proof["checkpoint_sha256"] == digest(filename(100)),
               "Smoke checkpoint has no passing verification")
        candidates = sorted(p for p in model_run.glob("step-*.pt") if int(p.stem.split("-")[1]) <= config["updates"])
        previous = candidates[-1]
        if cooling:
            verify(read(out / "cooldown-decision.json")["run"], "Cooldown gate has not passed")
            verify(previous == filename(config["updates"]), "Primary checkpoint is missing")
        start = resume(previous, model, optimizer, config, data_hash)
    else:
        verify(not (model_run / "smoke-pass.json").exists(), "Smoke gate already published")
        start = 0
        verify(all(torch.equal(left, right) for left, right in zip(model.online.parameters(), model.target.parameters())),
               "Target initialization differs")
        counts = dict(tactile=sum(p.numel() for p in model.online.tactile.parameters()),
                      proprio=sum(p.numel() for p in model.online.proprio.parameters()),
                      encoder=sum(p.numel() for p in model.online.parameters()),
                      predictor=sum(p.numel() for p in model.predictor.parameters()),
                      trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      total=sum(p.numel() for p in model.parameters()))
        publish(model_run / "run.json", dict(config=config, parameters=counts,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                precision="bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32",
                job=os.environ.get("SLURM_JOB_ID"), sequence=config["clip"] // 2 * 20,
                sensory_manifest_sha256=data_hash))
        checkpoint(filename(0), model, optimizer, config, articulation, data_hash, 0)
        publish(model_run / "validation-00000.json", validate(model, valid, config, 0, device))
        publish(model_run / "diagnostic-00000.json",
                diagnostics(model, valid.sample(config["seed"] + 19, 0, 8), device, config["seed"] + 41))
    end = config["updates"] if production else 100
    if cooling:
        end += recipe["cooldown"]["updates"]
    elapsed = time.perf_counter()
    train_log = model_run / ("cooldown.jsonl" if cooling else "train.jsonl" if production else "smoke.jsonl")
    if not production and train_log.exists():
        train_log.rename(model_run / f"smoke-attempt-{int(time.time())}.jsonl")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(train.sample, recipe["seed"], start, recipe["batch"])
        for step in range(start, end):
            if not production and step == 99:
                # Capture before the optimizer so a reloaded run can reproduce
                # the same update, including optimizer moments and EMA state.
                restart = model_run / "smoke-restart.pt"
                checkpoint(restart, model, optimizer, config, articulation, data_hash, step)
                restored, _ = build(out, device)
                restored_optimizer = optimizer_for(restored, config)
                recovered = resume(restart, restored, restored_optimizer, config, data_hash)
                verify(recovered == step, "Unexpected resumed update")
                for name, value in model.state_dict().items():
                    verify(torch.equal(value, restored.state_dict()[name]), f"Restoration changed {name}")
                original_state = optimizer.state_dict()
                restored_state = restored_optimizer.state_dict()
                verify(original_state["param_groups"] == restored_state["param_groups"], "AdamW groups changed")
                verify(original_state["state"].keys() == restored_state["state"].keys(), "AdamW state keys changed")
                for key, moments in original_state["state"].items():
                    for name, value in moments.items():
                        verify(torch.equal(value, restored_state["state"][key][name]), f"AdamW tensor changed: {name}")
            inputs = future.result()
            if step + 1 < end:
                future = executor.submit(train.sample, recipe["seed"], step + 1, recipe["batch"])
            before_target = None
            if step == 0:
                before_target = [p.detach().clone() for p in model.target.parameters()]
            metrics = update(model, optimizer, inputs, recipe, step, device)
            update_count = step + 1
            if before_target is not None:
                verify(all(p.grad is None for p in model.target.parameters()), "EMA target received gradients")
                for old, target, online in zip(before_target, model.target.parameters(), model.online.parameters()):
                    torch.testing.assert_close(target, torch.lerp(old, online.detach(), 1 - MOMENTUM), rtol=0, atol=0)
                verify(ema_gap(model) > 0, "EMA did not separate from the online encoder")
            if not production and update_count == 100:
                replay = update(restored, restored_optimizer, inputs, config, recovered, device)
                np.testing.assert_allclose(replay["total"], metrics["total"], rtol=1e-5, atol=1e-6)
                restored_state = restored.state_dict()
                replay_drift = max((parameter - restored_state[name]).abs().max().item()
                                   for name, parameter in model.state_dict().items())
                # Fused BF16 attention backward accumulates in a kernel-dependent
                # order. CPU protocol tests independently require exact replay.
                replay_tolerance = 1e-5 if device.type == "cuda" else 0.
                verify(replay_drift <= replay_tolerance,
                       f"Resumed update drift {replay_drift:.3g} exceeds {replay_tolerance:.3g}")
                metrics["resume_replay_max_parameter_difference"] = replay_drift
                metrics["resume_replay_parameter_tolerance"] = replay_tolerance
                del restored, restored_optimizer
            if update_count % 25 == 0 or update_count == 1:
                metrics["ema_relative_gap"] = ema_gap(model)
            now = time.perf_counter()
            metrics.update(step=update_count, clips_per_second=config["batch"] / max(now - elapsed, 1e-9),
                           gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
            log_line(train_log, metrics)
            if update_count % 10 == 0 or update_count == 1:
                print(f"{args.phase} update {update_count}/{end} L1={metrics['total']:.5f} "
                      f"clips/s={metrics['clips_per_second']:.1f}", flush=True)
            if update_count % config["validation_interval"] == 0 or update_count == end:
                publish(model_run / f"validation-{update_count:05}.json", validate(model, valid, recipe, update_count, device))
            if (not cooling and update_count % config["checkpoint_interval"] == 0) or update_count == end:
                checkpoint(filename(update_count), model, optimizer, recipe, articulation, data_hash, update_count)
            if update_count in config["diagnostic_steps"] or cooling and update_count == end:
                publish(model_run / f"diagnostic-{update_count:05}.json",
                        diagnostics(model, valid.sample(config["seed"] + 19, 0, 8), device, config["seed"] + 41))
            elapsed = time.perf_counter()
    if production:
        for variant in ("online", "target"):
            torch.save(dict(weights=getattr(model, variant).state_dict(), articulation=articulation,
                            update=end, config=recipe),
                       model_run / (f"{variant}-encoder-cooldown.pt" if cooling else f"{variant}-encoder.pt"))
        marker = "cooldown-complete.json" if cooling else "complete.json"
        publish(model_run / marker, dict(updates=end, checkpoint_sha256=digest(filename(end))))
    else:
        publish(model_run / "smoke-pass.json", dict(updates=end, checkpoint_sha256=digest(filename(end)),
                resume_replay=True, online_and_predictor_gradient=True, target_gradient_absent=True,
                ema_update_exact=True, metrics=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "production"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
