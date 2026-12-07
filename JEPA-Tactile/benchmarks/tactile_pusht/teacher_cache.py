"""Frozen per-endpoint teacher targets for the fully blind continuation."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from .source import save_json
from .train import compute, load_model, observations, optimization, sample_batches, save_checkpoint
from .windows import ReplayWindows, causal_history

SENSORY = ("tactile", "proprio", "tactile_valid", "action")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def provenance(args, cfg):
    return {
        "teacher_sha256": digest(args.teacher),
        "replay_manifest_sha256": digest(args.replay / "validation.json"),
        "replay": str(args.replay.resolve()),
        "model": cfg["model"], "prediction": cfg["prediction"],
        "compute_dtype": "bfloat16",
        "runtime": str(args.runtime.resolve()),
        "backbone_sha256": digest(args.runtime / "Fast-lewm_pusht_object.ckpt"),
        "implementation": {name: digest(Path(__file__).with_name(name))
                           for name in ("model.py", "windows.py", "teacher_cache.py", "train.py")},
    }


def verified_settings(cache, args, cfg):
    metadata = json.loads((cache / "verified.json").read_text())
    if metadata["provenance"] != provenance(args, cfg):
        raise ValueError("Verified teacher cache has different provenance")
    if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_name() != metadata["gpu"]:
        raise ValueError("Teacher cache was validated on a different CUDA device type")
    return metadata


class CachedWindows(Dataset):
    def __init__(self, dataset, cache):
        self.dataset = dataset
        self.episode_ids = dataset.episode_ids
        self.stats = dataset.stats
        self.data = {}
        for episode in self.episode_ids:
            with h5py.File(dataset.root / f"episode-{episode}.h5") as file:
                sensory = file["sensory"]
                arrays = {key: sensory[key][:] for key in SENSORY}
            saved = torch.load(cache / f"episode-{episode}.pt", weights_only=True)
            if saved["episode"] != episode or len(saved["targets"]) != len(arrays["proprio"]):
                raise ValueError(f"Wrong endpoint cache for episode {episode}")
            self.data[episode] = (arrays, saved["targets"])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        episode, start = self.dataset.index[index]
        arrays, targets = self.data[episode]
        return self.dataset.window(episode, start, arrays, targets)


@torch.no_grad()
def build_episode(teacher, dataset, episode, cache, chunk_size):
    with h5py.File(dataset.root / f"episode-{episode}.h5") as file:
        sensory = file["sensory"]
        frames = {key: sensory[key][:] for key in SENSORY if key != "action"}
        commands = sensory["action"][:]
        targets = []
        for first in range(0, len(frames["proprio"]), chunk_size):
            stop = min(first + chunk_size, len(frames["proprio"]))
            history = causal_history(frames, commands, np.arange(first, stop), dataset.history,
                                     dataset.action_mean, dataset.action_scale)
            image = sensory["pixels"][first:stop]
            # Match the original teacher's BF16 input batch shape, including the last chunk.
            padding = chunk_size - len(image)
            history["pixels"] = image
            inputs = {key: torch.from_numpy(np.concatenate((array, np.repeat(array[-1:], padding, axis=0))))
                      .cuda() for key, array in history.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                targets.append(teacher.encode(inputs)[:stop - first].cpu())
    save_checkpoint(cache / f"episode-{episode}.pt", {"episode": episode, "targets": torch.cat(targets)})


def cuda_batch(dataset, indices):
    return {key: value.cuda() for key, value in default_collate([dataset[i] for i in indices]).items()}


def gradients(model, teacher, batch, variant, cfg, micro, original_micro):
    model.zero_grad(set_to_none=True)
    generator = torch.Generator(device="cuda").manual_seed(123)
    torch.manual_seed(456)
    total = torch.zeros((), device="cuda")
    n = len(batch["actions"])
    for start in range(0, n, micro):
        unit = {key: value[start:start + micro] for key, value in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = compute(model, teacher, unit, variant, 0., 1., generator, None, cfg,
                              loss_group=original_micro if micro != original_micro else None)
        loss = loss * micro / n
        loss.backward()
        total += loss.detach()
    return total, {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def compare(reference, actual, rtol, atol):
    torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol, check_dtype=False)
    return (actual.float() - reference.float()).abs().max().item()


def verify(args, cfg, teacher, datasets, caches, cache):
    train = cfg["training"]
    original = train["microbatch_size"]
    batch_size = train["batch_size"]
    variants = {}
    selected = (batch_size, batch_size // 2, batch_size // 4, original)
    for variant in ("curriculum", "abrupt"):
        path = args.followup / "extended_blind_training" / variant / "latest.pt"
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert state["step"] > 12000 and state["optimizer"]["state"] and state["seen"]
        model = load_model(args.runtime, cfg, datasets[0].stats, "cuda", path)
        optimizer = optimization(model, variant, train)
        assert not any(isinstance(layer, torch.nn.Dropout) and layer.training and layer.p
                       for layer in model.modules())
        trials = []
        target_delta = 0.
        for data, cached in zip(datasets, caches):
            batches = list(sample_batches(len(data), batch_size, cfg["seed"], state["step"], state["step"] + 2))
            # Include the final usable start so the clipped future endpoints are exercised.
            batches[-1][0] = len(data) - 1
            for indices in batches:
                uncached, precomputed = cuda_batch(data, indices), cuda_batch(cached, indices)
                for key in uncached.keys() - {"pixels"}:
                    torch.testing.assert_close(uncached[key], precomputed[key], rtol=0, atol=0)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    targets = torch.cat([teacher.encode(observations({
                        key: val[start:start + original] for key, val in uncached.items()
                    })).reshape(original, -1, cfg["model"]["latent_dim"])
                       for start in range(0, batch_size, original)])
                target_delta = max(target_delta, compare(targets, precomputed["teacher_targets"], 0.008, 0.005))
                before, grads = gradients(model, teacher, uncached, variant, train, original, original)
                trials.append((precomputed, before, grads))
        errors = {}
        for micro in selected:
            try:
                torch.cuda.reset_peak_memory_stats()
                deltas, losses = [], []
                for data, loss, grads in trials:
                    actual, new_grads = gradients(model, None, data, variant, train, micro, original)
                    losses.append(compare(loss, actual, 0.003, 0.0005))
                    assert grads.keys() == new_grads.keys()
                    for key, reference in grads.items():
                        result = new_grads[key]
                        scale = reference.abs().max().item()
                        deltas.append(compare(reference, result, 0.035, max(scale * 0.012, 3e-6)))
                errors[micro] = {"max_absolute_gradient_difference": max(deltas),
                                 "max_absolute_loss_difference": max(losses),
                                 "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
            except (AssertionError, torch.cuda.OutOfMemoryError) as error:
                errors[micro] = {"failure": str(error)}
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        variants[variant] = {"checkpoint_update": state["step"], "max_absolute_target_difference": target_delta,
                             "microbatches": errors}
        del model, optimizer, trials, grads, new_grads, state
    valid = [micro for micro in selected if all(
        "failure" not in result["microbatches"][micro] for result in variants.values())]
    if not valid:
        save_json(cache / "verification-failed.json", variants)
        raise ValueError("Neither the original nor any larger microbatch passed numerical verification")
    return valid[0], variants


def benchmark(args, cfg, teacher, datasets, caches, micro):
    result = {}
    batch_size = cfg["training"]["batch_size"]
    for name in ("curriculum", "abrupt"):
        model = load_model(args.runtime, cfg, datasets[0].stats, "cuda",
                           args.followup / "extended_blind_training" / name / "latest.pt")
        optimizer = optimization(model, name, cfg["training"])
        baseline = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        counts = {}
        for label, dataset, reference, group in (
            ("uncached", datasets[0], teacher, cfg["training"]["microbatch_size"]),
            ("cached", caches[0], None, micro),
        ):
            model.load_state_dict(baseline)
            optimizer.state.clear()
            batches = list(sample_batches(len(dataset), batch_size, cfg["seed"], 0, 20))
            times = []
            for i, indices in enumerate(batches):
                torch.cuda.synchronize()
                start = time.perf_counter()
                batch = cuda_batch(dataset, indices)
                loaded = time.perf_counter()
                gradients(model, reference, batch, name, cfg["training"], group, cfg["training"]["microbatch_size"])
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
                optimizer.step()
                torch.cuda.synchronize()
                if i >= 3:
                    times.append((time.perf_counter() - start, loaded - start))
            wall, loading = np.asarray(times).mean(axis=0)
            counts[label] = {"mean_seconds_per_update": float(wall), "updates_per_second": float(1 / wall),
                             "mean_load_seconds_per_update": float(loading), "timed_updates": len(times)}
        counts["speedup"] = counts["cached"]["updates_per_second"] / counts["uncached"]["updates_per_second"]
        result[name] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "replay", "teacher", "followup", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name("config.json").read_text())
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    metadata = provenance(args, cfg)
    manifest = cache / "provenance.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Cache provenance changed")
    save_json(manifest, metadata)
    assert torch.cuda.is_bf16_supported()
    spec = (cfg["model"]["history"], cfg["prediction"]["block_size"], cfg["prediction"]["blocks"])
    datasets = [ReplayWindows(args.replay, split, *spec, count=cfg["data"]["train"] if split == "train" else None)
                for split in ("train", "validation")]
    teacher = load_model(args.runtime, cfg, datasets[0].stats, "cuda", args.teacher).eval().requires_grad_(False)
    clock = time.perf_counter()
    count = 0
    for dataset in datasets:
        for episode in dataset.episode_ids:
            if not (cache / f"episode-{episode}.pt").exists():
                build_episode(teacher, dataset, episode, cache,
                              cfg["training"]["microbatch_size"] * (cfg["prediction"]["blocks"] + 1))
                count += 1
                if count % 25 == 0:
                    print(f"Cached {count} episodes", flush=True)
    seconds = time.perf_counter() - clock
    save_json(cache / "build-timing.json", {"episodes_written": count, "wall_seconds": seconds,
                                          "allocated_gpu_hours": seconds / 3600})
    caches = [CachedWindows(dataset, cache) for dataset in datasets]
    micro, checks = verify(args, cfg, teacher, datasets, caches, cache)
    timing = benchmark(args, cfg, teacher, datasets, caches, micro)
    save_json(cache / "verified.json", {"provenance": metadata, "microbatch_size": micro,
                                      "gpu": torch.cuda.get_device_name(), "checks": checks, "benchmark": timing})
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
