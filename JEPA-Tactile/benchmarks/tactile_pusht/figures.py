"""Render research figures from measured logs and evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def plot(output, filename, rows, cols, draw):
    fig, axes = plt.subplots(rows, cols, figsize=(5.3 * cols, 3.7 * rows),
                             layout="constrained", squeeze=False)
    draw(axes)
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)


def training_curves(output, runs):
    logs = {}
    for label, file in runs:
        with Path(file).open() as source:
            indexed = {}
            for line in source:
                row = json.loads(line)
                indexed[row["step"]] = row
        logs[label] = [indexed[k] for k in sorted(indexed)]
    def draw(axes):
        for label, data in logs.items():
            steps = [row["step"] for row in data]
            valid = [row for row in data if "validation_prediction" in row]
            axes[0, 0].plot(steps, [row["prediction"] for row in data], label=label, alpha=.65)
            axes[0, 1].plot([row["step"] for row in valid],
                            [row["validation_prediction"] for row in valid], label=label)
            axes[1, 0].plot(steps, [row["alignment"] for row in data], label=label, alpha=.65)
            actual = [row for row in data if "actual_visual_dropout" in row]
            if actual:
                axes[1, 1].plot(
                    [row["step"] for row in actual],
                    [100 * (1 - (1 - row["actual_spatial_fraction"]) * (1 - row["actual_visual_dropout"]))
                     for row in actual], label=label, alpha=.65,
                )
        labels = ("Train prefix MSE", "Validation prefix MSE", "Latent alignment MSE", "Visual patches removed (%)")
        for ax, label in zip(axes.flat, labels):
            ax.set(xlabel="Optimizer update", ylabel=label)
        for ax in axes.flat:
            if ax.lines:
                ax.legend()
    plot(output, "training-curves.png", 2, 2, draw)


def dynamic_diagnostics(output, runs):
    def draw(axes):
        for label, file in runs:
            data = read(Path(file))
            for method in ("recorded", "shuffled", "persistence"):
                losses = data["horizon_mse"][f"{method}/all"]
                axes[0, 0].plot(np.arange(1, len(losses) + 1) * 5,
                                [np.nan if v is None else v for v in losses],
                                marker="o", label=f"{label} {method}")
            ranks = [row["spearman"] for row in data["counterfactuals"] if row["spearman"] is not None]
            if ranks:
                axes[0, 1].scatter(np.arange(len(ranks)), ranks, label=label)
        axes[0, 0].set(xlabel="Raw environment actions", ylabel="Latent prediction MSE")
        axes[0, 1].set(xlabel="Counterfactual start index", ylabel="Spearman rank correlation", ylim=(-1, 1))
        for ax in axes.flat:
            if ax.has_data():
                ax.legend()
    plot(output, "dynamics.png", 1, 2, draw)


def progress(output, runs):
    metrics = [read(Path(path)) for path in runs]
    x_keys = ("removed_percent", "optimizer_updates", "gpu_hours", "training_episodes")
    x_labels = ("Visual patches removed (%)", "Optimizer updates", "GPU hours", "Unique training episodes")
    def draw(axes):
        for ax, key, label in zip(axes.flat, x_keys, x_labels):
            groups = {}
            for row in metrics:
                if key in row:
                    groups.setdefault(row["variant"], []).append((row[key], row["success_rate_percent"]))
            for name, points in groups.items():
                x, y = zip(*sorted(points))
                ax.plot(x, y, "o-", label=name)
            ax.set(xlabel=label, ylabel="Closed-loop success (%)", ylim=(-2, 102))
            if groups:
                ax.legend()
    plot(output, "closed-loop-progress.png", 2, 2, draw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--training", nargs=2, action="append", metavar=("LABEL", "JSONL"))
    cli.add_argument("--diagnostics", nargs=2, action="append", metavar=("LABEL", "JSON"))
    cli.add_argument("--evaluation", action="append", metavar="JSON")
    opts = cli.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)
    if opts.training:
        training_curves(opts.output, opts.training)
    if opts.diagnostics:
        dynamic_diagnostics(opts.output, opts.diagnostics)
    if opts.evaluation:
        progress(opts.output, opts.evaluation)
