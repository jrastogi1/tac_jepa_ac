"""Summarize measured compute for an optimized extended JEPA continuation."""

import argparse
import json
from pathlib import Path

from .source import save_json


def metrics(path):
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def compute_report(root):
    followup = root / "followup"
    cache = followup / "teacher-target-cache"
    handoff = json.loads((cache / "handoff.json").read_text())
    result = {"cache_construction": json.loads((cache / "build-timing.json").read_text()),
              "verification": json.loads((cache / "verified.json").read_text()), "variants": {}}
    for name, transition in handoff["variants"].items():
        start = transition["checkpoint_step"]
        training = followup / "extended_blind_training" / name
        rows = metrics(training / "metrics.jsonl")
        before = next(row for row in rows if row["step"] == start)
        after = [row for row in rows if row.get("cached_teacher")]
        original = metrics(root / f"{name}-42" / "metrics.jsonl")[-1]
        closed_loop = [json.loads(path.read_text())["summary"]["wall_seconds_total"]
                       for path in training.rglob("measurements.json")]
        optimized = None
        if after:
            last = after[-1]
            optimized = {"updates": last["step"] - start,
                         "wall_seconds": last["elapsed_seconds"] - before["elapsed_seconds"],
                         "allocated_gpu_hours": last["gpu_hours"] - before["gpu_hours"],
                         "optimizer_seconds": last["optimization_seconds"] - before["optimization_seconds"],
                         "validation_seconds_since_latest_resume": last["validation_seconds_since_resume"],
                         "peak_gpu_bytes": max(row["peak_gpu_bytes"] for row in after)}
            optimized["updates_per_optimizer_second"] = optimized["updates"] / optimized["optimizer_seconds"]
        result["variants"][name] = {
            "original_12k": {key: original.get(key) for key in ("step", "gpu_hours", "elapsed_seconds")},
            "original_continuation": {"through_update": start, "wall_seconds": before["elapsed_seconds"],
                                      "allocated_gpu_hours": before["gpu_hours"],
                                      "optimizer_seconds": before["optimization_seconds"],
                                      "updates_per_optimizer_second": (start - 12000) / before["optimization_seconds"]},
            "optimized_continuation": optimized,
            "closed_loop_evaluation_episode_seconds": sum(closed_loop),
        }
    save_json(cache / "compute-report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compute_report(parser.parse_args().root)
