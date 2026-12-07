"""Pinned Fast-LeWM and expert archive access."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py
import hdf5plugin  # Registers the filters used by upstream HDF5.
import numpy as np
from sklearn.preprocessing import StandardScaler

MANIFEST = json.loads(Path(__file__).with_name("sources.json").read_text())
CHECKPOINT = "Fast-lewm_pusht_object.ckpt"


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_checkpoint(runtime):
    runtime = Path(runtime).resolve()
    source = runtime / "Fast-LeWorldModel"
    git = ["git", "-C", str(source)]
    rev = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True)
    if rev != MANIFEST["source_commit"] or changes:
        raise ValueError("Check out the pinned, unmodified Fast-LeWorldModel source")
    checkpoint = runtime / CHECKPOINT
    with checkpoint.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MANIFEST["checkpoint_sha256"]:
        raise ValueError(f"Unexpected Fast-LeWM checkpoint digest at {checkpoint}")
    return source, checkpoint


def load_backbone(runtime, device="cpu"):
    import torch

    source, checkpoint = verify_checkpoint(runtime)
    sys.path.insert(0, str(source))
    try:
        model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    finally:
        sys.path.remove(str(source))
    if model._action_encoder_input_dim() != 10:
        raise ValueError("Checkpoint must expect five two-dimensional actions per prefix token")
    return model.eval().to(device)


def official_bank(dataset, count=50, seed=42, offset=25):
    """Match eval.py sampling and HDF5Dataset's exclusive end index."""
    col = "episode_idx" if "episode_idx" in dataset else "ep_idx"
    ids = dataset[col][:]
    steps = dataset["step_idx"][:]
    lengths = dataset["ep_len"][:]
    offsets = dataset["ep_offset"][:]
    if not np.array_equal(offsets[ids] + steps, np.arange(len(steps))):
        raise ValueError("Expert archive indexes differ from pinned HDF5Dataset")
    valid = np.flatnonzero(steps <= lengths[ids] - offset - 1)
    selected = np.sort(valid[np.random.default_rng(seed).choice(len(valid) - 1, count, replace=False)])
    result = []
    for row in selected:
        goal = row + offset - 1
        result.append({
            "episode": int(ids[row]), "step": int(steps[row]),
            "initial_row": int(row), "goal_row": int(goal),
            "state": dataset["state"][row].tolist(),
            "goal_state": dataset["state"][goal].tolist(),
        })
    return result


def action_alignment(dataset, actions):
    """Check command indexing against the original relative PD pusher."""
    steps = dataset["step_idx"][:]
    states = dataset["state"][:]
    rows = np.flatnonzero((steps[:-1] >= 1) & (steps[1:] == steps[:-1] + 1))
    errors = {}
    for offset in (-1, 0, 1):
        pos = states[rows, :2].astype(np.float64)
        vel = states[rows, -2:].astype(np.float64)
        target = pos + actions[rows + offset] * 100.0
        for _ in range(10):
            vel += (100.0 * (target - pos) - 20.0 * vel) * 0.01
            pos += vel * 0.01
        error = np.linalg.norm(pos - states[rows + 1, :2], axis=1)
        quantiles = np.nanquantile(error, [.5, .95, .99, 1])
        errors[str(offset)] = dict(zip(("median", "p95", "p99", "max"), quantiles.tolist()))
    actual = errors["0"]
    if actual["p99"] > .001 or min(errors["-1"]["median"], errors["1"]["median"]) < .01:
        raise ValueError(f"Could not verify canonical action alignment: {errors}")
    return {"transition_count": len(rows), "action_row_offset": 0, "position_error": errors}


def column_schema(dataset):
    properties = dataset.id.get_create_plist()
    filters = []
    for index in range(properties.get_nfilters()):
        identifier, flags, options, name = properties.get_filter(index)
        filters.append({"id": identifier, "name": name.decode(), "flags": flags, "options": options})
    return {"shape": list(dataset.shape), "dtype": str(dataset.dtype), "chunks": dataset.chunks,
            "filters": filters}


def inspect_source(path, output):
    with h5py.File(path, "r") as ds:
        action = ds["action"][:]
        scaler = StandardScaler().fit(action[np.isfinite(action).all(axis=1)])
        bank = official_bank(ds)
        save_json(output, {
            "sources": MANIFEST,
            "columns": {k: column_schema(v) for k, v in ds.items()},
            "actions": {
                "evaluation_mean": scaler.mean_.tolist(),
                "evaluation_scale": scaler.scale_.tolist(),
                "training_sample_std": action[np.isfinite(action).all(axis=1)].std(0, ddof=1).tolist(),
            },
            "action_alignment": action_alignment(ds, action),
            "official_evaluation_bank": bank,
        })


def select_episodes(path, count, validation, test, seed, min_transitions, output):
    """One deterministic permutation supplies every nested training subset."""
    with h5py.File(path, "r") as ds:
        official = {row["episode"] for row in official_bank(ds)}
        lengths = ds["ep_len"][:]
        eligible = np.flatnonzero(lengths > min_transitions)
        eligible = [int(ep) for ep in eligible if ep not in official]
    selected = np.random.default_rng(seed).permutation(eligible).tolist()
    if validation + test + count > len(selected):
        raise ValueError(f"Need {validation + test + count} eligible episodes, found {len(selected)}")
    save_json(output, {
        "seed": seed, "source_revision": MANIFEST["dataset_revision"],
        "official_excluded": sorted(official),
        "train": selected[validation + test:validation + test + count],
        "validation": selected[:validation],
        "test": selected[validation:validation + test],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("runtime", type=Path)
    verify.add_argument("--device", default="cpu")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("dataset", type=Path)
    inspect.add_argument("output", type=Path)
    select = commands.add_parser("select")
    select.add_argument("dataset", type=Path)
    select.add_argument("output", type=Path)
    select.add_argument("--train", type=int, default=2000)
    select.add_argument("--validation", type=int, default=100)
    select.add_argument("--test", type=int, default=150)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--min-transitions", type=int, default=25)
    args = parser.parse_args()
    if args.command == "verify":
        import torch

        model = load_backbone(args.runtime, args.device)
        config = model.encoder.config
        image_shape = tuple(np.broadcast_to(config.image_size, (2,)))
        patch_shape = tuple(np.broadcast_to(config.patch_size, (2,)))
        if (config.hidden_size, image_shape, patch_shape) != (192, (224, 224), (14, 14)):
            raise ValueError("Unexpected pretrained ViT architecture")
        pixels = torch.zeros(1, 1, 3, *image_shape, device=args.device)
        actions = torch.zeros(1, 5, 10, device=args.device)
        with torch.inference_mode():
            output = model.encode({"pixels": pixels, "action": actions})
            prediction = model.predict(output["emb"], output["act_emb"])
        if prediction.shape != (1, 5, 192) or not torch.isfinite(prediction).all():
            raise ValueError("Unexpected dense prediction output from the official checkpoint")
        print(f"{type(model).__name__}: {sum(p.numel() for p in model.parameters()):,} parameters, "
              f"predictions {tuple(prediction.shape)}, torch {torch.__version__}")
        if args.device.startswith("cuda"):
            print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda,
                  "bf16 supported:", torch.cuda.is_bf16_supported())
    elif args.command == "inspect":
        inspect_source(args.dataset, args.output)
    else:
        select_episodes(args.dataset, args.train, args.validation, args.test,
                        args.seed, args.min_transitions, args.output)
