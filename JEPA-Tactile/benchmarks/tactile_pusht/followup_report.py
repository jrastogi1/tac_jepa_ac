"""Produce a measured snapshot of the serial follow-up campaign."""

import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root, records, comparisons=None, final=None):
    report = ["# Tactile Push-T follow-up", "", "All results use one training seed. "
              "Paired intervals quantify uncertainty across episodes.", ""]
    groups = ("replanning", "contact_initialized", "checkpoint_selection", "shared_bank",
              "teacher_ablations", "extended_blind_training")
    titles = ("Replanning frequency", "Contact initialization", "Checkpoint selection",
              "Shared evaluation bank", "Teacher modality utilization", "Extended training")
    for i, (group, title) in enumerate(zip(groups, titles), 1):
        report += [f"## Experiment {i} — {title}", "",
                   "| Condition | Success | Position error | Angle error (rad) | Calls/episode | Seconds/episode | Recovery |",
                   "|---|---:|---:|---:|---:|---:|---:|"]
        for entry, row in records.items():
            if not entry.startswith(group + "/") or "/smoke/" in entry:
                continue
            recovery = "—" if row["recovery"] is None else f'{row["recovery"]:.0%}'
            report.append(f'| {entry.removeprefix(group + "/")} | {row["successes"]}/{row["n"]} | '
                          f'{row["final_block_position_error"]["mean"]:.2f} | '
                          f'{row["final_block_orientation_error_rad"]["mean"]:.3f} | '
                          f'{row["planning_calls"]["mean"]:.1f} | {row["wall_seconds"]["mean"]:.2f} | {recovery} |')
        report.append("")
    selection = root / "checkpoint_selection/manifest.json"
    if selection.exists():
        report += ["### Checkpoint selection decisions", "",
                   "| Model | MSE-selected update | Control-selected update | Validation gain (points) |",
                   "|---|---:|---:|---:|"]
        inventory = json.loads(selection.read_text())
        for name, item in inventory["selected"].items():
            old = inventory["available"][name][0]["update"]
            new = item["update"]
            a, b = [records[f"checkpoint_selection/validation/{name}/{u}"]["success"] for u in (old, new)]
            report.append(f"| {name} | {old} | {new} | {b-a:+.1f} |")
        report += ["", inventory["unavailable"], ""]
    report += ["### Contact initialization diagnostics", ""]
    for name, row in records.items():
        if name.startswith("contact_initialized/") and "/smoke/" not in name:
            report.append(f'- {name.removeprefix("contact_initialized/")} had mean initial combined '
                          f'error {row["initial_combined_error"]["mean"]:.1f}. '
                          f'{row["success_after_contact"]}/{row["contacted"]} episodes that made contact succeeded. '
                          f'Failure categories were {row["failure_categories"]}.')
    report.append("")
    offline = root / "teacher_ablations/offline.json"
    if offline.exists():
        report += ["### Offline teacher diagnostics", "",
                   "| Ablation | Contact | Mean latent L2 change | Mean cosine | Prefix MSE | Candidate changed |",
                   "|---|---|---:|---:|---:|---:|"]
        samples = defaultdict(list)
        for row in json.loads(offline.read_text()):
            samples[row["condition"], row["contact"]].append(row)
        for (name, contact), rows in samples.items():
            report.append(f'| {name} | {contact} | {np.mean([r["l2"] for r in rows]):.4f} | '
                          f'{np.mean([r["cosine"] for r in rows]):.4f} | '
                          f'{np.mean([v for r in rows for v in r["prediction_mse"]]):.4f} | '
                          f'{np.mean([r["action_changed"] for r in rows]):.1%} |')
        full = [r["residual_ratio"] for r in json.loads(offline.read_text()) if r["condition"] == "full"]
        report += ["", f"Median multimodal residual / visual norm is {np.median(full):.4f}.", ""]
    if comparisons:
        report += ["## Fixed-budget endpoints", "",
                   "| Model | Total updates | Exclusively blind updates | Validation | Fresh test | Additional training GPU h |",
                   "|---|---:|---:|---:|---:|---:|"]
        for name in ("curriculum", "abrupt"):
            log = [json.loads(line) for line in (root / f"extended_blind_training/{name}/metrics.jsonl").open()]
            for update in (12000, 21000):
                row = records[f"extended_blind_training/{name}/validation/{update}"]
                test = final[f"{name}-{update//1000}k"]["summary"]
                hours = log[-1]["gpu_hours"] if update == 21000 else 0
                blind = update - (9000 if name == "curriculum" else 0)
                report.append(f'| {name} | {update} | {blind} | {row["success"]:.0f}% | '
                              f'{test["success"]:.0f}% | {hours:.2f} |')
        report += ["", "## Paired final-bank comparisons", "",
                   "| Comparison | Difference (points) | 95% interval | Wins | Losses |",
                   "|---|---:|---:|---:|---:|"]
        for name, row in comparisons.items():
            low, high = row["ci95"]
            report.append(f'| {name} | {row["points"]:+.1f} | {low:+.1f} to {high:+.1f} | {row["wins"]} | {row["losses"]} |')
        report += ["", "## Interpretation", ""]
        for pair in ("curriculum-12k minus abrupt-12k", "curriculum-21k minus abrupt-21k",
                     "curriculum-21k minus abrupt-12k", "curriculum-21k minus curriculum-12k",
                     "abrupt-21k minus abrupt-12k"):
            row = comparisons[pair]
            low, high = row["ci95"]
            evidence = "interval spans zero" if low <= 0 <= high else "interval excludes zero"
            report.append(f'- {pair}: {row["points"]:+.1f} points, {evidence}.')
        report += ["", "Contact initialization supplies expert-assisted physical state and, where specified, "
                   "causal history. Compare starting errors and sample counts when interpreting localization. "
                   "Teacher ablations change online inputs while retaining full teacher goals. "
                   "Offline candidate sensitivity and closed-loop success measure different effects."]
    else:
        report += ["## Status", "", "Experiments 1–5 are measured on validation. "
                   "Continuation training and the locked final bank are pending."]
    (root / "REPORT.md").write_text("\n".join(report) + "\n")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    metrics = [("success", "Success (%)"), ("final_block_position_error", "Final block position error"),
               ("final_block_orientation_error_rad", "Final angle error (rad)"),
               ("recovery", "Contact recovery"), ("planning_calls", "Planning calls / episode"),
               ("wall_seconds", "Seconds / episode")]
    for name in ("curriculum", "abrupt"):
        x = [1, 5, 10, 25]
        for ax, (key, title) in zip(axes.flat, metrics):
            y = [records[f"replanning/{name}-{i}"][key] for i in x]
            y = [v["mean"] if isinstance(v, dict) else v for v in y]
            ax.plot(x, y, "o-", label=name)
            ax.set(xlabel="Executed actions per plan", ylabel=title, xticks=x)
    axes[0, 0].legend()
    fig.savefig(root / "replanning/comparison.png", dpi=150)
    plt.close(fig)
    if selection.exists():
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for name, items in inventory["available"].items():
            ordered = sorted(items, key=lambda item: item["update"])
            steps = [item["update"] for item in ordered]
            success = [records[f"checkpoint_selection/validation/{name}/{step}"]["success"] for step in steps]
            mse = [item["prediction_mse"] for item in ordered]
            for ax, x, y in zip(axes, (steps, steps, mse), (success, mse, success)):
                ax.plot(x, y, "o-", label=name)
        for ax, xlabel, ylabel in zip(axes, ("Optimizer update", "Optimizer update", "Blind prediction MSE"),
                                     ("Blind validation success (%)", "Blind prediction MSE",
                                      "Blind validation success (%)")):
            ax.set(xlabel=xlabel, ylabel=ylabel)
        axes[0].legend()
        fig.savefig(root / "checkpoint_selection/comparison.png", dpi=150)
        plt.close(fig)
    contact_records = [(name, row) for name, row in records.items()
                       if name.startswith("contact_initialized/") and "/smoke/" not in name]
    if contact_records:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
        for name in ("teacher", "curriculum", "abrupt"):
            values = [(key.split("/")[1], row) for key, row in contact_records if key.endswith("/" + name)]
            axes[0].plot([k for k, _ in values], [r["success"] for _, r in values], "o-", label=name)
            axes[1].scatter([r["initial_combined_error"]["mean"] for _, r in values],
                            [r["success"] for _, r in values], label=name)
        axes[0].tick_params(axis="x", labelrotation=25)
        axes[0].set(ylabel="Success (%)")
        axes[1].set(xlabel="Mean initial combined position error", ylabel="Success (%)")
        axes[0].legend()
        fig.savefig(root / "contact_initialized/comparison.png", dpi=150)
        plt.close(fig)
    if final:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for name in ("curriculum", "abrupt"):
            folders = sorted((root / f"extended_blind_training/{name}/validation").glob("*/measurements.json"))
            updates = [int(p.parent.name) for p in folders]
            outcomes = [json.loads(p.read_text())["summary"] for p in folders]
            for ax, values, label in [
                (axes[0, 0], updates, "Total updates"),
                (axes[0, 1], [u - (9000 if name == "curriculum" else 0) for u in updates], "Exclusively blind updates")
            ]:
                ax.plot(values, [r["success"] for r in outcomes], "o-", label=name)
                ax.set(xlabel=label, ylabel="Validation success (%)")
            log = [json.loads(line) for line in (root / f"extended_blind_training/{name}/metrics.jsonl").open()]
            for ax, key in ((axes[1, 0], "prediction"), (axes[1, 1], "alignment")):
                ax.plot([r["step"] for r in log], [r[key] for r in log], alpha=.65, label=name)
                ax.set(xlabel="Total updates", ylabel=f"{key.capitalize()} MSE")
        axes[0, 0].legend()
        fig.savefig(root / "extended_blind_training/learning-curves.png", dpi=150)
        plt.close(fig)
