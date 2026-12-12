"""Produce the baseline comparison from completed evaluation and training artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .followup import paired, read
from .source import save_json


def report(out, root):
    shared = out / "shared-evaluation"
    results = {split: {path.parent.name: read(path) for path in (shared / split).glob("*/measurements.json")}
               for split in ("validation", "historical", "final")}
    final = results["final"]
    comparisons = out / "comparison"
    comparisons.mkdir(exist_ok=True)
    pairs = [(name, other) for name in ("abrupt", "curriculum", "fixed")
             for other in ("scratch-adapter", "bc-12k-matched", "bc-selected")]
    pairs.append(("scratch-adapter", "scratch-self"))
    estimates = {}
    for a, b in pairs:
        rows_a, rows_b = final[a]["episodes"], final[b]["episodes"]
        estimate = paired(rows_a, rows_b)
        for key in ("final_block_position_error", "final_block_orientation_error_rad", "final_combined_error",
                    "plan_seconds"):
            estimate[key] = final[a]["summary"][key]["mean"] - final[b]["summary"][key]["mean"] if key != "plan_seconds" else (
                final[a]["summary"][key] - final[b]["summary"][key])
        estimates[f"{a} minus {b}"] = estimate
    save_json(comparisons / "paired.json", estimates)

    def metric(collection, name, key):
        return collection[name]["summary"][key]

    def markdown_table(header, rows):
        return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|",
                *["| " + " | ".join(map(str, row)) + " |" for row in rows]]

    def fmt(value):
        return f"{value:.3g}"

    def training_cost(name, update):
        if name == "bc":
            p = out / "behavioral-cloning" / "metrics" / f"{update:05}.json"
            return read(p) if p.exists() else {}
        p = root / f"{name}-42" / "metrics.jsonl"
        if p.exists():
            with p.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["step"] == update:
                        row["wall_seconds"] = row.get("elapsed_seconds")
                        row["examples"] = update * 64
                        return row
        return {}

    def save_plot(name, ylabel=None):
        if ylabel:
            plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(comparisons / f"{name}.png", dpi=150)
        plt.close()

    lines = ["# Tactile Push-T baseline comparison", "",
             "One training seed. Paired bootstrap intervals quantify episode variability over the locked final bank.",
             "All methods use the same additional demonstration pool where applicable. Fast-LeWM was pretrained separately on a larger visual dataset.",
             "Historical results are from the previously inspected bank. The scratch self-goal comparison uses tactile goal history.", "",
             "## Scratch checkpoint comparison", ""]
    scratch_rows = []
    for stem, step in (("best", 250), ("latest", 12000)):
        diagnosis = read(out / "scratch-final" / f"{stem}-diagnostics.json")
        directory = out / "scratch-final" / f"step-{step}"
        scratch_rows.append((step, diagnosis["latent"]["latent_variance"], diagnosis["latent"]["effective_rank"],
                             *(read(directory / split / "measurements.json")["summary"]["success"]
                               for split in ("validation", "historical"))))
    lines.extend(markdown_table(["Updates", "Latent variance", "Effective rank", "Validation %", "Historical %"],
                                [[fmt(value) for value in row] for row in scratch_rows]))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for index, title in ((1, "Latent variance"), (2, "Effective rank")):
        ax = axes[index - 1]
        ax.bar([str(row[0]) for row in scratch_rows], [row[index] for row in scratch_rows])
        ax.set_title(title)
        ax.set_yscale("log")
    save_plot("scratch-latents")
    lines += ["", "## Scratch goal conditioning", ""]
    lines.extend(markdown_table(["Goal", "Validation %", "Historical %", "Historical block error", "Historical angle (rad)"],
                                [[name, fmt(metric(results["validation"], name, "success")),
                                  fmt(metric(results["historical"], name, "success")),
                                  fmt(metric(results["historical"], name, "final_block_position_error")["mean"]),
                                  fmt(metric(results["historical"], name, "final_block_orientation_error_rad")["mean"])]
                                 for name in ("scratch-self", "scratch-adapter")]))
    plt.figure(figsize=(5, 3))
    plt.bar(["Self", "Visual adapter"], [metric(final, name, "success") for name in ("scratch-self", "scratch-adapter")])
    save_plot("scratch-goals", "Final success (%)")
    lines += ["", "## Shared controller evaluation", ""]
    main = []
    costs = {}
    for name in final:
        definition = read(shared / "final" / name / "resolved.json")
        path = Path(definition["checkpoint"])
        step = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["step"] if path.is_file() else None
        base = "bc" if name.startswith("bc-") else name.split("-")[0]
        cost = training_cost(base, step)
        costs[name] = cost
        main.append([name, step or "—", definition["config"]["evaluation"]["execute"],
                     *[fmt(metric(results[split], name, "success")) for split in results],
                     fmt(cost["gpu_hours"]) if "gpu_hours" in cost else "—",
                     fmt(metric(final, name, "plan_seconds") * 1000),
                     fmt(final[name]["evaluation_wall_seconds"])])
    lines.extend(markdown_table(["Controller", "Updates", "Interval", "Validation %", "Historical %", "Final %",
                                 "Training GPU h", "Inference ms/call", "Final evaluation s"], main))
    lines += ["", "## Validation-selected JEPA checkpoints", ""]
    selected_jepa = []
    for name in ("curriculum", "abrupt", "fixed"):
        candidates = (name, f"{name}-mse-best")
        def validation_key(candidate):
            summary = results["validation"][candidate]["summary"]
            return (-summary["success"], summary["final_combined_error"]["mean"],
                    summary["final_block_orientation_error_rad"]["mean"])
        selected = min(candidates, key=validation_key)
        selected_jepa.append([name, selected, fmt(metric(results["validation"], selected, "success")),
                              fmt(metric(final, selected, "success"))])
    lines.extend(markdown_table(["Controller", "Selected checkpoint", "Validation %", "Final %"], selected_jepa))
    lines += ["", "## BC execution interval", ""]
    intervals = [read(out / "behavioral-cloning" / "intervals" / str(interval) / "measurements.json")["summary"]
                 for interval in (1, 5, 10, 25)]
    lines.extend(markdown_table(["Interval", "Validation %", "Mean block error", "Inference ms/call"],
                                [[i, fmt(s["success"]), fmt(s["final_block_position_error"]["mean"]),
                                  fmt(1000 * s["plan_seconds"])] for i, s in zip((1, 5, 10, 25), intervals)]))
    lines += ["", "## Paired final comparisons", ""]
    lines.extend(markdown_table(["Difference", "Percentage points", "95% CI", "Wins", "Losses", "Block error Δ", "Angle Δ (rad)"],
                                [[name, fmt(e["points"]), ", ".join(map(fmt, e["ci95"])), e["wins"], e["losses"],
                                  fmt(e["final_block_position_error"]), fmt(e["final_block_orientation_error_rad"])]
                                 for name, e in estimates.items()]))
    names = list(final)
    for title, values, ylabel in (
        ("held-out-success", [metric(final, name, "success") for name in names], "Final success (%)"),
        ("inference-runtime", [metric(final, name, "plan_seconds") * 1000 for name in names], "Inference (ms/call)"),
    ):
        plt.figure(figsize=(9, 4))
        plt.bar(names, values)
        plt.xticks(rotation=45, ha="right")
        save_plot(title, ylabel)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for ax, metric_name, title in zip(axes, ("final_block_position_error", "final_block_orientation_error_rad"),
                                       ("Final block position error", "Final block orientation error (rad)")):
        ax.boxplot([[row[metric_name] for row in final[name]["episodes"]] for name in names])
        ax.set_xticks(range(1, len(names)+1), names, rotation=30, ha="right")
        ax.set_title(title)
    save_plot("error-distributions")
    values = list(estimates.values())
    points = np.asarray([v["points"] for v in values])
    bounds = np.asarray([v["ci95"] for v in values]).T
    plt.figure(figsize=(9, 5))
    plt.errorbar(points, range(len(points)), xerr=np.maximum(0, np.stack((points-bounds[0], bounds[1]-points))), fmt="o")
    plt.yticks(range(len(points)), list(estimates))
    plt.axvline(0, color="gray")
    plt.xlabel("Paired success difference (percentage points)")
    save_plot("paired-confidence-intervals")
    efficiency = []
    for item in (out / "behavioral-cloning" / "selection" / "screen").glob("*-execute-25/measurements.json"):
        step = int(item.parent.name.split("-")[1])
        cost = training_cost("bc", step)
        efficiency.append({"method": "BC checkpoint screen (10 episodes)", "update": step,
                           "success": read(item)["summary"]["success"], **cost})
    for name in ("curriculum", "abrupt", "fixed", "scratch-self", "bc-12k-matched"):
        step = int(next(row[1] for row in main if row[0] == name))
        efficiency.append({"method": name, "update": step, "success": metric(results["validation"], name, "success"),
                           **costs[name]})
    save_json(comparisons / "efficiency.json", efficiency)
    for field, label in (("update", "Optimizer updates"), ("gpu_hours", "Training GPU hours")):
        plt.figure(figsize=(8, 4))
        for method in sorted({point["method"] for point in efficiency}):
            points = sorted((p[field], p["success"]) for p in efficiency if p["method"] == method and p.get(field) is not None)
            if points:
                plt.plot(*zip(*points), marker="o", label=method)
        plt.xlabel(label)
        plt.legend(fontsize=8)
        save_plot(f"success-vs-{field}", "Validation success (%)")
    extraction = read(out / "embeddings" / "timing.json")["wall_seconds"]
    adapter_metrics = read(sorted((out / "scratch-goal-adapter" / "metrics").glob("*.json"))[-1])
    teacher_logs = [root / name / "metrics.jsonl" for name in ("teacher-adapt", "teacher-joint")]
    teacher_hours = 0.
    for path in teacher_logs:
        if path.exists():
            teacher_hours += json.loads(path.read_text().splitlines()[-1]).get("gpu_hours", 0.)
    save_json(comparisons / "compute.json", {
        "incremental_training": costs,
        "adapter_training": adapter_metrics,
        "shared_goal_extraction_wall_seconds": extraction,
        "shared_goal_extraction_allocated_gpu_hours": extraction * 2 / 3600,
        "shared_teacher_adaptation_gpu_hours_from_logs": teacher_hours,
        "fast_lewm_pretraining_compute": None,
    })
    lines += ["", "## Compute and interpretation", "",
              f"Shared goal extraction took {extraction:.1f} s of wall time. Adapter training took "
              f"{adapter_metrics['wall_seconds']:.1f} s and {adapter_metrics['gpu_hours']:.3f} allocated GPU hours. "
              "The main table lists the scratch backbone cost separately. Add adapter and shared extraction costs for the adapted system.",
              f"The shared teacher adaptation logs record {teacher_hours:.3g} GPU hours. Fast-LeWM pretraining compute is unavailable here. "
              "The compute ledger records shared costs once and keeps inference and evaluation timing separate.",
              "BC checkpoint screens use a smaller validation subset. The experiment does not reconstruct missing JEPA checkpoints.",
              f"Scratch latent variance changed from {scratch_rows[0][1]:.3g} to {scratch_rows[1][1]:.3g}, while historical control changed "
              f"from {scratch_rows[0][4]:g}% to {scratch_rows[1][4]:g}%. See the scratch diagnostics for action sensitivity and probe outcomes.",
              f"On the final bank, the scratch visual adapter changed success by {estimates['scratch-adapter minus scratch-self']['points']:+g} percentage points.",
              "The paired table gives the observed transfer and imitation gaps. The update and GPU-hour plots cover the available control checkpoints.",
              "Representation quality, teacher initialization, goal calibration, and a single training seed limit attribution. "
              "These results measure optimization at a fixed additional-data budget.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
