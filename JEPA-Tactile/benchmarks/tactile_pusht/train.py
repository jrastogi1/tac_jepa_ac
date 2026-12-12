"""Train the multimodal teacher and matched blind Fast-LeWM variants."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .model import MultimodalJEPA
from .source import load_backbone, save_json
from .windows import ReplayWindows

VARIANTS = ("adapt", "joint", "scratch", "blind-self", "abrupt", "fixed",
            "curriculum", "proprio", "tactile")
DISTILLED = {"abrupt", "fixed", "curriculum", "proprio", "tactile"}


def schedule(config, variant, step, steps):
    stages = config["curriculum"]
    if variant in ("adapt", "joint"):
        return 0, 0., 0.
    if variant == "fixed":
        # Match the expected number of visible input patches over the curriculum.
        visible = sum(s["fraction"] * (1 - s["drop"]) * (1 - s["spatial"]) for s in stages)
        return 0, 0., 1 - visible
    if variant != "curriculum":
        return 0, 0., 1.
    bound = 0
    for i, stage in enumerate(stages):
        bound += stage["fraction"]
        if (step - 1) / steps < bound or i == len(stages) - 1:
            return i, stage["spatial"], stage["drop"]
    raise ValueError("Empty curriculum")


def observations(batch, time_index=None):
    keys = ("tactile", "tactile_valid", "proprio", "past_action", "valid", "pixels")
    if time_index is not None:
        return {key: batch[key][:, time_index] for key in keys if key in batch}
    return {key: batch[key].flatten(0, 1) for key in keys if key in batch}


def compute(model, teacher, batch, variant, spatial, drop, generator, sigreg, config, loss_group=None):
    b, k = batch["prefix_valid"].shape
    all_obs = observations(batch)
    initial = observations(batch, 0)
    tactile = variant != "proprio"
    proprio = variant != "tactile"
    anchor_loss = torch.zeros((), device=batch["actions"].device)
    regularization = torch.zeros_like(anchor_loss)
    student_obs = initial
    if drop >= 1:
        student_obs = {key: value for key, value in initial.items() if key != "pixels"}
    if teacher is not None or "teacher_targets" in batch:
        targets = batch.get("teacher_targets")
        if targets is None:
            with torch.no_grad():
                targets = teacher.encode(all_obs).reshape(b, k + 1, -1)
        latent, visibility = model.encode(student_obs, spatial=spatial, drop=drop, generator=generator,
                                          tactile=tactile, proprio=proprio, return_visibility=True)
        anchor_loss = F.mse_loss(latent.float(), targets[:, 0].float())
        if config["student_sigreg"]:
            regularization = sigreg(latent.float()[None])
        weight = config["student_sigreg"]
    else:
        if drop >= 1:
            all_obs.pop("pixels", None)
        visual = model.visual(all_obs["pixels"]) if variant in ("adapt", "joint") else None
        embeddings, visibility = model.encode(all_obs, visual_latent=visual, return_visibility=True)
        embeddings = embeddings.reshape(b, k + 1, -1)
        latent = embeddings[:, 0]
        if visual is not None:
            anchor = visual.detach().reshape(b, k + 1, -1)
            anchor_loss = F.mse_loss(embeddings.float(), anchor.float())
        targets = anchor if variant == "adapt" else embeddings
        weight = 0. if variant == "adapt" else config["teacher_sigreg"]
        if weight:
            regularization = sigreg(embeddings.float().transpose(0, 1))
    prediction = model.predict(latent, batch["actions"])
    errors = (prediction.float() - targets[:, 1:].float()).square().mean(-1)
    valid = batch["prefix_valid"]
    if loss_group is None:
        dense = errors[valid].mean()
    else:
        grouped_errors = errors.masked_fill(~valid, 0).reshape(-1, loss_group * k)
        grouped_counts = valid.reshape(-1, loss_group * k).sum(-1)
        dense = (grouped_errors.sum(-1) / grouped_counts).mean()
    total = dense + config["alignment_weight"] * anchor_loss + weight * regularization
    horizon = (errors.detach() * valid).sum(0)
    return total, {"prediction": dense.detach(), "alignment": anchor_loss.detach(),
                   "sigreg": regularization.detach(), "horizon": horizon, "valid": valid.sum(0),
                   "latent_variance": latent.detach().float().var(0, unbiased=False).mean(),
                   "actual_visual_dropout": 1 - visibility[:, 0].mean(),
                   "actual_spatial_fraction": visibility[:, 1].sum() / visibility[:, 0].sum().clamp_min(1)}


class ParallelBatch(torch.nn.Module):
    def __init__(self, model, teacher, sigreg, variant, config, micro):
        super().__init__()
        self.model, self.teacher, self.sigreg = model, teacher, sigreg
        self.variant, self.config, self.micro = variant, config, micro

    def forward(self, batch, spatial, drop, seed):
        generator = torch.Generator(device=batch["actions"].device)
        generator.manual_seed(seed + batch["actions"].device.index)
        losses, totals = [], {}
        for unit in zip(*(value.split(self.micro) for value in batch.values())):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                loss, metrics = compute(self.model, self.teacher, dict(zip(batch, unit)),
                                        self.variant, spatial, drop, generator, self.sigreg, self.config)
            losses.append(loss)
            metrics["loss"] = loss.detach()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0) + value
        return torch.stack(losses).mean().reshape(1), {k: v.unsqueeze(0) for k, v in totals.items()}


def sample_batches(dataset_size, batch_size, seed, start, stop):
    for step in range(start, stop):
        rng = torch.Generator().manual_seed(seed + step)
        yield torch.randint(dataset_size, (batch_size,), generator=rng).tolist()


def save_checkpoint(path, value):
    temporary = path.with_suffix(".part")
    torch.save(value, temporary)
    temporary.replace(path)


def load_model(runtime, config, stats, device, checkpoint=None):
    model = MultimodalJEPA(load_backbone(runtime, device), config["model"], stats).to(device)
    if checkpoint:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
    return model


def optimization(model, variant, config):
    model.train()
    model.backbone.eval().requires_grad_(False)
    backbone = model.backbone
    groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")],
               "lr": config["new_lr"]}]
    if variant != "adapt":
        dynamics = (backbone.predictor, backbone.action_encoder, backbone.pred_proj)
        params = [p for module in dynamics for p in module.requires_grad_(True).parameters()]
        lr = config["new_lr"] if variant == "scratch" else config["dynamics_lr"]
        groups.append({"params": params, "lr": lr})
    if config.get("unfreeze_last_vision", False) and variant in ("joint", "abrupt", "fixed", "curriculum"):
        block = backbone.encoder.encoder.layer[-1].requires_grad_(True)
        groups.append({"params": list(block.parameters()), "lr": config["vision_lr"]})
    return torch.optim.AdamW(groups, weight_decay=1e-3)


def evaluate_stage(args, config, output, checkpoint, step, stage, spatial, drop, record):
    from .evaluate import evaluate

    optional_data = os.environ.get("PUSHT_DATA")
    source = args.stage_source or (Path(optional_data) / "pusht_expert_train.h5" if optional_data else None)
    split = args.stage_split or (args.replay.parent / "splits.json")
    if source is None or not split.exists():
        return
    for mode, fraction in (("blind", 1.), ("masked", 1. - (1. - spatial) * (1. - drop))):
        if mode == "masked" and drop >= 1.:
            continue
        destination = output / "stages" / f"{stage:02d}-{mode}"
        if (destination / "measurements.json").exists():
            continue
        evaluate(argparse.Namespace(
            config=args.config, mode=mode, device=config["device"], seed=None, execute=None,
            smoke=False, contact_initialized=False, output=destination,
            runtime=args.runtime, source=source, replay=args.replay, split=split,
            protocol="validation", checkpoint=checkpoint, teacher=args.teacher, goal="teacher",
            goals=None, episodes=config["evaluation"].get("stage_episodes", 10), videos=0,
            spatial_mask=spatial if mode == "masked" else 0.,
            visual_dropout=drop if mode == "masked" else 1.,
            stage_metrics={
                "variant": f"curriculum {mode}", "removed_percent": 100 * fraction,
                "optimizer_updates": step, "gpu_hours": record["gpu_hours"],
                "training_episodes": record["unique_training_episodes"],
            },
        ))


def train(args):
    cfg = json.loads(args.config.read_text())
    cfg["seed"] = args.seed if args.seed is not None else cfg["seed"]
    cfg["device"] = args.device or cfg["device"]
    train_cfg = cfg["training"]
    variant = args.variant
    if not args.smoke:
        if args.gate is None or not json.loads(args.gate.read_text()).get("gate_b"):
            raise ValueError("Full training requires a passing official and instrumented baseline")
        if variant not in ("adapt", "joint") and not json.loads(args.gate.read_text()).get("gate_e"):
            raise ValueError("Full student training requires a qualified closed-loop multimodal teacher")
    if variant not in ("adapt", "scratch") and args.initialize is None:
        raise ValueError(f"{variant} needs --initialize")
    if variant in DISTILLED and args.teacher is None:
        raise ValueError(f"{variant} needs a frozen --teacher checkpoint")
    device = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    n_steps = args.steps or train_cfg[
        {"adapt": "adapt_steps", "joint": "joint_steps"}.get(variant, "student_steps")
    ]
    batch_size = args.batch_size or train_cfg["batch_size"]
    micro = min(train_cfg["microbatch_size"], batch_size)
    if batch_size % micro:
        raise ValueError("Batch size must be divisible by microbatch size")
    dataset_args = (cfg["model"]["history"], cfg["prediction"]["block_size"], cfg["prediction"]["blocks"])
    train_data = ReplayWindows(args.replay, "train", *dataset_args, count=cfg["data"]["train"])
    valid_data = ReplayWindows(args.replay, "validation", *dataset_args)
    if not args.smoke and len(train_data.episode_ids) != cfg["data"]["train"]:
        raise ValueError("Training dataset does not contain the required number of episodes")
    original_micro = micro
    cache = os.environ.get("PUSHT_TEACHER_CACHE") if args.continue_from else None
    if cache:
        from .teacher_cache import CachedWindows, verified_settings
        settings = verified_settings(Path(cache), args, cfg)
        micro = settings["microbatch_size"]
        if batch_size % micro or micro % original_micro or train_cfg["student_sigreg"]:
            raise ValueError("Incompatible cached continuation microbatch")
        train_data = CachedWindows(train_data, Path(cache))
        valid_data = CachedWindows(valid_data, Path(cache))
    stats = train_data.stats
    model = load_model(args.runtime, cfg, stats, device, args.initialize)
    teacher = load_model(args.runtime, cfg, stats, device, args.teacher).eval().requires_grad_(False) if args.teacher and not cache else None
    if variant == "scratch":
        for branch in (model.backbone.action_encoder, model.backbone.predictor, model.backbone.pred_proj):
            for layer in branch.modules():
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
    from module import SIGReg

    optimizer = optimization(model, variant, train_cfg)
    sigreg = SIGReg().to(device)
    gpu_count = int(os.environ.get("PUSHT_GPU_COUNT", "1"))
    parallel = None
    if gpu_count > 1:
        if device.type != "cuda" or torch.cuda.device_count() < gpu_count or batch_size % (gpu_count * micro):
            raise ValueError("Need one or more whole microbatches per requested CUDA device")
        parallel = torch.nn.DataParallel(ParallelBatch(model, teacher, sigreg, variant, train_cfg, micro),
                                         device_ids=list(range(gpu_count)))
    latest = output / "latest.pt"
    continuation = getattr(args, "continue_from", None)
    resolved = {
        "config": cfg, "variant": variant, "updates": n_steps, "batch_size": batch_size,
        "replay": str(args.replay.resolve()), "runtime": str(args.runtime.resolve()),
        "initialization": str(args.initialize), "teacher": str(args.teacher),
        "episodes": train_data.episode_ids, "normalization": stats, "smoke": args.smoke,
    }
    if continuation:
        resolved["continuation"] = str(continuation.resolve())
        if variant not in ("curriculum", "abrupt"):
            raise ValueError("Continuation requires a distilled student")
        original = json.loads((continuation.parent / "resolved.json").read_text())
        for key in ("config", "variant", "batch_size", "episodes", "normalization", "teacher"):
            if original[key] != resolved[key]:
                raise ValueError(f"Continuation changed original {key}")
        if original["updates"] != 12000 or n_steps != 21000:
            raise ValueError("Expected a 12k to 21k continuation")
    resolved_path = output / "resolved.json"
    begin, best, elapsed = 1, float("inf"), 0.
    seen = set()
    previous_gpu_hours = 0.
    optimization_seconds = 0.
    if cache and not latest.exists():
        raise ValueError("Optimized continuation requires an existing resumable checkpoint")
    if latest.exists():
        if json.loads(resolved_path.read_text()) != resolved:
            raise ValueError("Resume configuration differs from the recorded run")
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "rng" in state:
            torch.random.set_rng_state(state["rng"]["cpu"])
            if device.type == "cuda" and state["rng"]["cuda"] is not None:
                torch.cuda.set_rng_state(state["rng"]["cuda"], device)
        begin, best, elapsed = state["step"] + 1, state["best"], state["elapsed_seconds"]
        seen.update(state["seen"])
        optimization_seconds = state.get("optimization_seconds", 0.)
        previous_gpu_hours = state.get("gpu_hours", elapsed / 3600 if device.type == "cuda" else 0)
        log = output / "metrics.jsonl"
        if log.exists():
            lines = [line for line in log.read_text().splitlines(keepends=True)
                     if line.endswith("\n") and json.loads(line)["step"] < begin]
            temporary = output / "metrics.part"
            temporary.write_text("".join(lines))
            temporary.replace(log)
    else:
        if continuation:
            state = torch.load(continuation, map_location="cpu", weights_only=True)
            if state["step"] != 12000:
                raise ValueError("Continuation requires the final 12k checkpoint")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            begin = 12001
            seen.update(state["seen"])
        save_json(resolved_path, resolved)
    (output / "job-id.txt").write_text(os.environ.get("SLURM_JOB_ID", "local") + "\n")
    workers = 0 if args.smoke or cache else train_cfg["workers"]
    batches = DataLoader(train_data, batch_sampler=sample_batches(len(train_data), batch_size,
                        cfg["seed"], begin, n_steps + 1), num_workers=workers,
                        pin_memory=device.type == "cuda")
    def move(batch):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    clock = time.perf_counter()
    validation = DataLoader(valid_data, batch_sampler=list(sample_batches(
        len(valid_data), original_micro, 111, 0, 2 if args.smoke else 8)))
    generator = torch.Generator(device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    cache_seconds = 0.
    evaluation_seconds = 0.
    for step, batch in enumerate(batches, start=begin):
        update_started = time.perf_counter()
        seen.update(batch["episode"].tolist())
        stage, spatial, drop = (6, 0., 1.) if continuation else schedule(cfg, variant, step, n_steps)
        generator.manual_seed(cfg["seed"] + step * 3)
        torch.manual_seed(cfg["seed"] + step * 7)
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        if parallel is not None:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                losses, per_gpu = parallel(batch, spatial, drop, cfg["seed"] + step * 3)
            if not torch.isfinite(losses).all():
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            losses.mean().backward()
            totals = {key: value.sum(0) for key, value in per_gpu.items()}
        else:
            for start in range(0, batch_size, micro):
                unit = move({k: value[start:start + micro] for k, value in batch.items()})
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss, metrics = compute(model, teacher, unit, variant, spatial, drop, generator, sigreg,
                                            train_cfg, loss_group=original_micro if micro != original_micro else None)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at step {step}")
                (loss * micro / batch_size).backward()
                metrics["loss"] = loss.detach()
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0) + value
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["gradient_clip"])
        optimizer.step()
        if continuation and device.type == "cuda":
            torch.cuda.synchronize(device)
        optimization_seconds += time.perf_counter() - update_started
        seconds = elapsed + time.perf_counter() - clock
        record = {"step": step, "stage": stage, "spatial": spatial, "drop": drop,
                  "elapsed_seconds": seconds, "unique_training_episodes": len(seen),
                  "gradient_norm": float(gradient), "gpu_hours": previous_gpu_hours + (seconds - elapsed) * gpu_count / 3600 if device.type == "cuda" else 0,
                  "gpu_count": gpu_count,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
        if parallel is not None:
            record["peak_gpu_bytes_by_device"] = [torch.cuda.max_memory_allocated(i)
                                                  for i in parallel.device_ids]
        record.update({k: float(v) * micro / batch_size for k, v in totals.items()
                       if k not in ("horizon", "valid")})
        record["horizon_mse"] = (totals["horizon"] / totals["valid"].clamp_min(1)).tolist()
        improved = False
        if cache:
            cache_seconds += time.perf_counter() - update_started
            record.update(cached_teacher=True, microbatch_size=micro,
                          optimized_step_seconds=cache_seconds, optimized_from_update=begin - 1)
        validation_started = time.perf_counter()
        if step == 1 or step == n_steps or step % train_cfg["validate_every"] == 0:
            model.eval()
            values = []
            blind_values = []
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                for unit in validation:
                    generator.manual_seed(111)
                    unit = move(unit)
                    _, val = compute(model, teacher, unit, variant, spatial, drop, generator,
                                     sigreg, train_cfg)
                    values.append(float(val["prediction"]))
                    if variant in DISTILLED and drop < 1:
                        _, blind_val = compute(model, teacher, unit, variant, 0., 1.,
                                               generator, sigreg, train_cfg)
                        blind_values.append(float(blind_val["prediction"]))
            model.train()
            model.backbone.eval()
            record["validation_prediction"] = sum(values) / len(values)
            selection = record["validation_prediction"]
            if variant not in ("adapt", "joint"):
                selection = sum(blind_values) / len(blind_values) if blind_values else selection
                record["validation_blind_prediction"] = selection
            if selection < best:
                best = selection
                improved = True
                save_checkpoint(output / "best.pt", {"model": model.state_dict(), "step": step})
        if cache:
            if "validation_prediction" in record:
                evaluation_seconds += time.perf_counter() - validation_started
            record["validation_seconds_since_resume"] = evaluation_seconds
        if continuation:
            record.update(optimization_seconds=optimization_seconds,
                          exclusively_blind_updates=step - (9000 if variant == "curriculum" else 0),
                          continuation_examples=(step - 12000) * batch_size,
                          learning_rates=[group["lr"] for group in optimizer.param_groups])
            if step % 1500 == 0:
                save_checkpoint(output / f"step-{step}.pt", {"model": model.state_dict(), "step": step})
        boundary = not continuation and variant == "curriculum" and not args.smoke and (
            step == n_steps or schedule(cfg, variant, step + 1, n_steps)[0] != stage
        )
        if improved or boundary or step == 1 or step == n_steps or step % train_cfg["save_every"] == 0:
            save_checkpoint(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "step": step, "best": best, "elapsed_seconds": seconds, "seen": sorted(seen),
                                    "gpu_hours": record["gpu_hours"], "optimization_seconds": optimization_seconds,
                                    "rng": {"cpu": torch.random.get_rng_state(),
                                            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}})
        with (output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
        if boundary:
            evaluate_stage(args, cfg, output, latest, step, stage, spatial, drop, record)
    save_json(output / "complete.json", {"variant": variant, "updates": n_steps, "best_validation": best})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    for name in ("runtime", "replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("initialize", "teacher", "gate"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--stage-source", type=Path)
    parser.add_argument("--stage-split", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())
