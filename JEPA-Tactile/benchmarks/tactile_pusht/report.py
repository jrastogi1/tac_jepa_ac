"""Summarize measured planning and training runs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .source import save_json


def wilson(successes, count, z=1.96):
    p = successes / count
    scale = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / scale
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / scale
    return max(0.0, centre - radius), min(1.0, centre + radius)


def summarize(run):
    raw = json.loads(run.read_text())
    episodes = raw["episodes"]
    count = len(episodes)
    if count < 1:
        raise ValueError(f"No evaluation episodes in {run}")
    successes = sum(row["success"] for row in episodes)
    result = {
        "source": str(run), "successes": successes, "episodes": count,
        "success_rate": successes / count, "wilson_95": wilson(successes, count),
    }
    for key in ("final_block_position_error", "final_block_orientation_error_rad",
                "goal_overlap", "episode_actions", "contact_loss_frequency",
                "contact_recovery_rate"):
        values = [ep[key] for ep in episodes if ep.get(key) is not None]
        if values:
            result[key] = float(np.mean(values))
    if raw.get("planning_latency_seconds"):
        result["planning_seconds_median"] = float(np.median(raw["planning_latency_seconds"]))
        result["planning_seconds_p95"] = float(np.quantile(raw["planning_latency_seconds"], .95))
    return result


def paired_comparison(first, second):
    if len(first) != len(second):
        return None
    run_deltas = []
    keys = ("episode", "start_step", "goal_row")
    for left, right in zip(first, second):
        a = json.loads(Path(left["source"]).read_text())["episodes"]
        b = json.loads(Path(right["source"]).read_text())["episodes"]
        if [tuple(row.get(key) for key in keys) for row in a] != [
                tuple(row.get(key) for key in keys) for row in b]:
            return None
        run_deltas.append(np.array([int(x["success"]) - int(y["success"]) for x, y in zip(a, b)]))
    generator = np.random.default_rng(42)
    episode_means = np.array([
        generator.choice(values, size=(10000, len(values)), replace=True).mean(1)
        for values in run_deltas
    ])
    return {"mean_difference": float(np.mean([v.mean() for v in run_deltas])),
            "paired_interval_95": np.quantile(episode_means.mean(0), [.025, .975]).tolist(),
            "wins": sum(int((run > 0).sum()) for run in run_deltas),
            "losses": sum(int((run < 0).sum()) for run in run_deltas),
            "pairs": sum(len(run) for run in run_deltas)}


def compare(paths, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = defaultdict(list)
    for label, name in paths:
        runs[label].append(summarize(Path(name)))
    if not runs:
        raise ValueError("At least one measured evaluation is required")
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, values in runs.items():
        rates = np.array([row["success_rate"] for row in values])
        if len(rates) > 1:
            generator = np.random.default_rng(42)
            bootstrap = generator.choice(rates, (10000, len(rates)), replace=True).mean(axis=1)
            interval = np.quantile(bootstrap, [.025, .975]).tolist()
        else:
            interval = values[0]["wilson_95"]
        results[label] = {"runs": values, "mean_success": float(rates.mean()),
                          "interval_95": interval}
    save_json(output / "comparison.json", results)
    if "Progressive masking" in runs and "Abrupt distillation" in runs:
        paired = paired_comparison(runs["Progressive masking"], runs["Abrupt distillation"])
        if paired is not None:
            save_json(output / "progressive-vs-abrupt.json", paired)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for i, (label, row) in enumerate(results.items()):
        mean = row["mean_success"]
        lo, hi = row["interval_95"]
        ax.barh(i, mean, color="#2d7284", xerr=[[max(0, mean - lo)], [max(0, hi - mean)]],
                capsize=4)
    ax.set_yticks(range(len(results)), list(results))
    ax.set(xlim=(0, 1), xlabel="Closed-loop success rate")
    ax.invert_yaxis()
    fig.savefig(output / "success.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=2, metavar=("LABEL", "MEASUREMENTS_JSON"),
                        action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.run, args.output)
