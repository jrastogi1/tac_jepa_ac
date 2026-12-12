"""Validate replay storage, split boundaries and training-only normalizers."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .source import MANIFEST, save_json

SPLITS = ("train", "validation", "test")


def normalizer(values):
    samples = np.concatenate(values, axis=0).astype(np.float64)
    if len(samples) == 0 or not np.isfinite(samples).all():
        raise ValueError("Normalizer needs finite training data")
    return {"mean": samples.mean(0).tolist(),
            "scale": np.maximum(samples.std(0), 1e-6).tolist()}


def validate(root, split_path, source_report, config, smoke=False):
    spec = json.loads(split_path.read_text())
    source = json.loads(source_report.read_text())
    if spec["source_revision"] != MANIFEST["dataset_revision"]:
        raise ValueError("Split manifest refers to a different source revision")
    if source["sources"]["dataset_revision"] != spec["source_revision"]:
        raise ValueError("Source statistics and split manifest disagree")
    declared = [episode for split in SPLITS for episode in spec[split]]
    if len(set(declared)) != len(declared) or set(declared) & set(spec["official_excluded"]):
        raise ValueError("Source episode leakage between splits")
    accepted = {split: [] for split in SPLITS}
    lengths = {}
    rejected = {}
    counts = {split: {"contact": 0, "no_contact": 0} for split in SPLITS}
    proprio = []
    tactile = []
    for split in SPLITS:
        for episode in spec[split]:
            name = root / f"episode-{episode}.h5"
            if not name.exists():
                continue
            with h5py.File(name, "r") as file:
                if file.attrs["source_episode"] != episode:
                    raise ValueError(f"File {name} contains the wrong source episode")
                if file.attrs["source_revision"] != spec["source_revision"]:
                    raise ValueError(f"File {name} has the wrong source revision")
                if file.attrs["action_row_offset"] != 0:
                    raise ValueError(f"File {name} violates the canonical action convention")
                if not file.attrs["usable"]:
                    rejected[str(episode)] = file.attrs["rejection_reason"]
                    continue
                obs = file["sensory"]
                n = len(obs["proprio"])
                taxels = config["model"]["taxels"]
                expected = {
                    "pixels": (n, 224, 224, 3), "tactile": (n, taxels, 3),
                    "tactile_valid": (n,), "proprio": (n, 4),
                    "action": (n - 1, 2), "source_row": (n,), "step": (n,),
                    "time": (n,), "done": (n,), "observation_valid": (n,),
                }
                if any(obs[key].shape != shape for key, shape in expected.items()):
                    raise ValueError(f"Unaligned sensory arrays in {name}")
                if obs["pixels"].dtype != np.uint8:
                    raise ValueError(f"Expected image pixels to be uint8 in {name}")
                if (not np.array_equal(obs["step"][:], np.arange(n))
                        or not np.all(np.diff(obs["source_row"][:]) == 1)
                        or not obs["observation_valid"][:].all()
                        or obs["done"][:-1].any()
                        or not obs["done"][-1]):
                    raise ValueError(f"Invalid timeline in {name}")
                readings = obs["tactile"][:]
                valid = obs["tactile_valid"][:].astype(bool)
                if valid[0] or not valid[1:].all() or readings[0].any():
                    raise ValueError(f"Invalid reset tactile reading in {name}")
                for array in (readings, obs["proprio"][:], obs["action"][:]):
                    if not np.isfinite(array).all():
                        raise ValueError(f"Nonfinite input in {name}")
                occupied = readings[valid, :, 2].max(axis=1) > 0
                counts[split]["contact"] += int(occupied.sum())
                counts[split]["no_contact"] += int((~occupied).sum())
                lengths[str(episode)] = n
                accepted[split].append(episode)
                if split == "train" and len(accepted[split]) <= config["data"]["train"]:
                    tactile.append(readings[valid].reshape(-1, 3))
                    proprio.append(obs["proprio"][:])
    minimum = 1 if smoke else config["data"]["train"]
    if len(accepted["train"]) < minimum or not accepted["validation"] or not accepted["test"]:
        raise ValueError(f"Insufficient usable episodes: { {k: len(v) for k, v in accepted.items()} }")
    if not all(counts["train"].values()):
        raise ValueError("Training replay needs both contact and no-contact samples")
    report = {
        "source_revision": spec["source_revision"], "smoke": smoke, "episodes": accepted,
        "lengths": lengths, "rejected": rejected, "contact_counts": counts,
        "normalization_episodes": accepted["train"][:config["data"]["train"]],
        "normalization": {
            "action": {"mean": source["actions"]["evaluation_mean"],
                       "scale": source["actions"]["evaluation_scale"]},
            "tactile": normalizer(tactile), "proprio": normalizer(proprio),
        },
    }
    save_json(root / "validation.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = validate(args.root, args.split, args.source_report, json.loads(args.config.read_text()),
                      args.smoke)
    print({split: len(episodes) for split, episodes in report["episodes"].items()})
