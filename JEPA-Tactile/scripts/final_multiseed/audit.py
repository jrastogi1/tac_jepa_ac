"""Lock the archived inputs and validate the campaign graph before submission."""
import argparse
import hashlib
from pathlib import Path

from .workflow import METHODS, SEEDS, plan, write
import json

HISTORICAL = {
    "A": "lewam-curriculum-dagger-integration2k-15k/checkpoints/step-15000.pt",
    "B": "pusht-extended-training-dagger/checkpoints/deterministic-dagger/step-17000.pt",
    "D": "pusht-bc-17k/step-17000.pt",
    "E": "pusht-lewam-curriculum/checkpoints/student/curriculum/step-12000.pt",
    "F": "lewam-curriculum-dagger-12k/checkpoints/step-12000.pt",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def audit(root, out):
    original = root / "pusht-lewam-curriculum"
    replay = root / "replay/validation.json"
    integration = original / "checkpoints/integration/multimodal/step-2000.pt"
    teacher = original / "checkpoints/teacher/multimodal/step-3000.pt"
    replay_hash, teacher_hash, integration_hash = (digest(p) for p in (replay, teacher, integration))
    offline = read(original / "checkpoints/student/curriculum/resolved.json")
    assert offline["teacher_sha256"] == teacher_hash and offline["replay_sha256"] == replay_hash
    assert offline["seed"] == 42 and offline["updates"] == 12000
    masks = [[0, 0], [.25, .1], [.5, .25], [.75, .5], [.9, .75], [1, 1]]
    for variant, updates, initial_hash in (
        ("lewam-curriculum-dagger-integration2k-15k", 15000, integration_hash),
        ("lewam-curriculum-dagger-12k", 12000, teacher_hash),
    ):
        folder = root / variant
        config = read(folder / "configs/resolved.json")
        assert config["original"] == offline
        assert config["stage_boundaries"] == [0, 1800, 3600, 5400, 7200, 9000, updates]
        assert config["masks"] == masks and config.get("initial_sha256", config["original"]["teacher_sha256"]) == initial_hash
        assert config["episodes_per_stage"] == 50 and config["offline_fraction"] == .5
        assert read(folder / "profiling/training-gpus.json")["gpus"] == 4
        for stage in range(1, 7):
            rows = read(folder / f"dataset/stage-{stage}/manifest.json")["episodes"]
            assert len(rows) == 50
            assert all(row["interactions"] == 50 and row["queries"] == 10 for row in rows)
    assert read(original / "teacher_cache/multimodal/provenance.json")["teacher"] == teacher_hash
    assert read(original / "teacher_cache/visual/provenance.json")["replay_sha256"] == replay_hash
    assert read(root / "baseline-comparison/behavioral-cloning/training.json")["world_size"] == 2
    for i in range(1, 5):
        row = read(root / f"pusht-extended-training-dagger/dagger_data/deterministic/round-{i}/complete.json")
        assert row["interactions"] == 5000 and row["queries"] == 1000

    banks = {}
    for name, filename in (("pusht-expert-heldout", "trajectories.h5"),
                           ("truly-heldout-eval", "heldout_100.h5")):
        folder = root / name
        rows = read(folder / "bank.json")
        assert len(rows) == len({row["episode"] for row in rows}) == 100
        assert all("contact_start" not in row for row in rows)
        hashes = {file: digest(folder / file) for file in ("bank.json", filename)}
        if name == "pusht-expert-heldout":
            lock = read(folder / "bank-lock.json")["sha256"]
            assert all(lock[file] == hash_ for file, hash_ in hashes.items())
            overlap = read(folder / "instrumented-overlap.json")
            assert overlap["replay_manifest_sha256"] == replay_hash and overlap["bank_sha256"] == hashes["bank.json"]
            assert overlap["exact_trajectory_matches"] == 0
        banks[name] = hashes

    pending = set()
    for task in plan():
        assert task.name not in pending and pending.issuperset(task.dependencies)
        assert 0 <= task.gpus <= 4
        pending.add(task.name)
    assert sum("-regular-" in name or "-ood-" in name for name in pending) == 84
    assert sum(name.endswith("-checkpoint") for name in pending) == len(METHODS) * len(SEEDS)
    write(out / "provenance.json", {
        "seeds": SEEDS, "masks": masks, "bank_sha256": banks, "evaluation_budget": 50,
        "replay_manifest_sha256": replay_hash, "seed_42_teacher_sha256": teacher_hash,
        "seed_42_integration_sha256": integration_hash,
        "historical_models": {method: {"path": str(root / path), "sha256": digest(root / path)}
                              for method, path in HISTORICAL.items()},
        "student_steps": {"A": 15000, "C": 15000, "E": 12000, "F": 12000},
        "dagger_training_episodes": {"A": 300, "B": 400, "C": 300, "F": 300},
        "dagger_training_actions": {"A": 15000, "B": 20000, "C": 15000, "F": 15000},
        "dagger_training_queries": {"A": 3000, "B": 4000, "C": 3000, "F": 3000},
        "additional_validation": {"episodes": 20, "actions": 1000, "queries": 200},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.output)
