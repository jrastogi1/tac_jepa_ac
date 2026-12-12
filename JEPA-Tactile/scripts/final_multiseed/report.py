"""Aggregate independent training seeds and paired PushT episodes."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .workflow import BANKS, LEWAM_MODES, METHODS, SEEDS, plan, write

NAMES = {
    "D": "Standard BC", "B": "Deterministic DAgger", "E": "Original offline curriculum LeWAM",
    "F": "Original curriculum LeWAM + DAgger", "C": "Abrupt LeWAM + DAgger",
    "A": "Optimized curriculum LeWAM + DAgger",
}
COLORS = dict(zip(METHODS, ("#667085", "#3274a1", "#8064a2", "#cb5565", "#cf8746", "#138175")))
PAIRS = ("AB", "AC", "AD", "FE", "AF", "ED", "BD")
METRICS = ("official", "object", "unsolved_official", "unsolved_object")
HISTORICAL_FOLDERS = {
    "A": "lewam-curriculum-dagger-integration2k-15k",
    "B": "pusht-extended-training-dagger",
    "D": "pusht-bc-17k",
    "E": "pusht-lewam-curriculum",
    "F": "lewam-curriculum-dagger-12k",
}
BANK_NAMES = {"regular": "Perturbed expert routes", "ood": "Randomized OOD"}


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.touch()


def stats(values):
    return {"mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values, default=None), "max": max(values, default=None),
            "n": len(values), "values": values}


def summarize(rows):
    unsolved = [row for row in rows if row["initially_unsolved"]]
    avg = lambda rs, key: statistics.mean(row[key] for row in rs) if rs else None
    latencies = [value for row in rows for value in row["inference_latency_seconds"]]
    no_contact = sum(row["time_to_first_contact"] is None for row in rows)
    return {
        "official": avg(rows, "success"), "object": avg(rows, "object_only_success"),
        "unsolved_official": avg(unsolved, "success"),
        "unsolved_object": avg(unsolved, "object_only_success"), "initially_unsolved": len(unsolved),
        "final_block_position_error": avg(rows, "final_block_position_error"),
        "final_block_orientation_error_rad": avg(rows, "final_block_orientation_error_rad"),
        "final_pusher_position_error": avg(rows, "final_pusher_position_error"),
        "contact_fraction": avg(rows, "contact_fraction"), "no_contact": no_contact,
        "no_contact_fraction": no_contact / len(rows), "block_goal_progress": avg(rows, "block_goal_progress"),
        "inference_latency_ms": 1000 * statistics.mean(latencies) if latencies else None,
        "evaluation_episode_seconds": sum(row["wall_seconds"] for row in rows),
    }


def primary(method):
    return "deterministic" if method in "BD" else "best_of_k"


def history(root, output, method, seed):
    current = output / f"seed-{seed}" / method
    historical = root / HISTORICAL_FOLDERS[method] if seed == 42 and method in HISTORICAL_FOLDERS else None
    return historical or current


def training(root, output, method, seed, statuses):
    folder = history(root, output, method, seed)
    recorded = sum(item["wall_seconds"] * item["gpus"] for key, item in statuses.items()
                   if key.startswith(f"{seed}-{method}-") and "-checkpoint" not in key
                   and "-regular-" not in key and "-ood-" not in key) / 3600
    reused = seed == 42 and method in HISTORICAL_FOLDERS
    if reused and method in "AF":
        text = (folder / "REPORT.md").read_text()
        recorded = sum(float(re.search(pattern, text).group(1)) for pattern in (
            r"Optimization ([0-9.]+) GPU-hours", r"Collection ([0-9.]+) GPU-hours",
            r"Expert labeling with shared teacher cache ([0-9.]+) GPU-hours"))
    elif reused and method == "E":
        recorded = read(folder / "checkpoints/student/curriculum/metrics/12000.json")["allocated_gpu_hours"]
    elif reused and method == "D":
        original = root / "baseline-comparison/behavioral-cloning/metrics/12000.json"
        text = (folder / "REPORT.md").read_text()
        recorded = read(original)["gpu_hours"] + float(re.search(r"Additional training GPU-hours ([0-9]+(?:[.][0-9]+)?)", text).group(1))
    elif reused and method == "B":
        rounds = [read(folder / f"dagger_data/deterministic/round-{i}/complete.json") for i in range(1, 5)]
        recorded = sum(row["expert_seconds"] + row["learner_seconds"] for row in rounds) / 3600
        # The final 26k run timer cannot identify the 17k optimization cost.
        recorded = None
    prep = (root / "pusht-lewam-curriculum" if seed == 42 else output / f"seed-{seed}/preparation")
    teacher_seconds = []
    if method in "ACEF":
        for part, stage in (("integration", "integration"), ("adaptation", "teacher")):
            metrics = prep / "checkpoints" / stage / "multimodal" / "metrics"
            last = sorted(metrics.glob("*.json"))
            teacher_seconds.append((part, read(last[-1]).get("wall_seconds") if last else None))
        cached = prep / "teacher_cache/multimodal/complete.json"
        teacher_seconds.append(("teacher_cache", read(cached).get("wall_seconds") if cached.exists() else None))
    if method in "ACF":
        manifests = sorted((folder / "dataset").glob("stage-*/manifest.json"))
        samples = [row for path in manifests for row in read(path)["episodes"]]
        expected_rounds = 6
        records = samples
    elif method == "B":
        manifests = [folder / f"dagger_data/deterministic/round-{i}/complete.json" for i in range(1, 5)]
        records = [read(path) for path in manifests if path.exists()]
        expected_rounds = 4
        samples = []
    else:
        records, samples, manifests, expected_rounds = [], [], [], 0
    def count(key):
        return sum(row.get(key, 0) for row in records)
    return {
        "method": method, "seed": seed, "reused": reused, "updates": 17000,
        "rounds_observed": sum(path.exists() for path in manifests), "rounds_expected": expected_rounds,
        "interactions": count("interactions"), "expert_queries": count("queries"),
        "labeled_actions": count("valid_labeled_actions") if method == "B" else count("expert_simulator_actions"),
        "expert_seconds": count("expert_seconds"), "learner_rollout_seconds": count("learner_seconds"),
        "offline_episodes": 500, "online_episodes": len(samples) if method in "ACF" else 100 * len(records),
        "task_gpu_hours": recorded or None,
        **{f"shared_{part}_seconds": value for part, value in teacher_seconds},
    }


def main(root, campaign):
    output = campaign / "report"
    output.mkdir(exist_ok=True)
    status = campaign / "status"
    statuses = {path.name.removesuffix(".ok.json"): read(path) for path in status.glob("*.ok.json")}
    failures = {task.name: read(status / f"{task.name}.failed.json") if (status / f"{task.name}.failed.json").exists()
                else {"missing": True} for task in plan() if task.name not in statuses}
    budgets = [training(root, campaign, method, seed, statuses) for method in METHODS for seed in SEEDS]
    cells, episodes = {}, {}
    episode_csv = []
    for method in METHODS:
        for seed in SEEDS:
            for bank in BANKS:
                modes = (primary(method),) if method in "BD" else LEWAM_MODES
                for mode in modes:
                    if f"{seed}-{method}-{bank}-{mode}" not in statuses:
                        continue
                    suffix = mode if mode == "deterministic" else f"{mode}-e5"
                    folder = campaign / f"seed-{seed}/{method}/evaluations/{bank}/{suffix}"
                    rows = [read(path) for path in sorted(folder.glob("episode-*.json"))]
                    if len(rows) != 100 or len({row["episode"] for row in rows}) != 100:
                        failures[f"{seed}-{method}-{bank}-{mode}"] = {"episode_count": len(rows)}
                        continue
                    key = (method, seed, bank, mode)
                    cells[key] = summarize(rows)
                    episodes[key] = {row["episode"]: row for row in rows}
                    for row in rows:
                        episode_csv.append({"method": method, "seed": seed, "bank": bank, "mode": mode,
                                            **{k: row[k] for k in ("episode", "initial_row", "goal_row",
                                               "success", "object_only_success", "initially_unsolved",
                                               "contact_fraction", "final_block_position_error")}})
    aggregate = []
    for method in METHODS:
        for bank in BANKS:
            for mode in ((primary(method),) if method in "BD" else LEWAM_MODES):
                for metric in METRICS:
                    values = {seed: cells.get((method, seed, bank, mode), {}).get(metric) for seed in SEEDS}
                    result = stats([v for v in values.values() if v is not None])
                    aggregate.append({"method": method, "bank": bank, "mode": mode, "metric": metric,
                                      **result, "seed_42": values[42], "seed_123": values[123], "seed_456": values[456]})
    paired = []
    paired_episodes = []
    for left, right in PAIRS:
        for bank in BANKS:
            for metric, flag in (("official", "success"), ("object", "object_only_success")):
                per_seed = {}
                for seed in SEEDS:
                    a = episodes.get((left, seed, bank, primary(left)), {})
                    b = episodes.get((right, seed, bank, primary(right)), {})
                    if not a or a.keys() != b.keys():
                        continue
                    for ep in a:
                        for key in ("initial_row", "goal_row", "initially_unsolved"):
                            if a[ep][key] != b[ep][key]:
                                raise ValueError(f"Pair {left}/{right} differs on {bank} {ep}: {key}")
                        paired_episodes.append({"pair": left + right, "seed": seed, "bank": bank,
                                                "metric": metric, "episode": ep,
                                                "difference_pp": 100 * (int(a[ep][flag]) - int(b[ep][flag]))})
                    per_seed[seed] = statistics.mean(100 * (int(a[ep][flag]) - int(b[ep][flag])) for ep in a)
                paired.append({"pair": left + right, "bank": bank, "metric": metric, "per_seed": per_seed,
                               **stats(list(per_seed.values()))})
    individual = [{"method": m, "seed": s, "bank": b, "mode": i, **cell}
                  for (m, s, b, i), cell in cells.items()]
    allocation = [read(p) for p in status.glob("allocation-*.json")]
    telemetry = []
    for file in (campaign / "logs").glob("gpu-utilization-*.csv"):
        with file.open() as stream:
            for row in csv.reader(stream):
                if len(row) == 4:
                    telemetry.append(row)
    gpu_activity = {"sample_period_seconds": 5, "samples": len(telemetry),
                    "gpu_hours_with_nonzero_sampled_utilization": sum(int(row[2]) > 0 for row in telemetry) * 5 / 3600,
                    "sampled_peak_memory_mib": max((int(row[3]) for row in telemetry), default=None),
                    "allocated_gpu_hours": sum(row["wall_seconds"] * row["gpus"] for row in allocation) / 3600}
    write(output / "results.json", {"individual": individual, "aggregate": aggregate,
                                     "paired_pp": paired, "training": budgets,
                                     "allocation": allocation, "gpu_activity": gpu_activity, "missing_or_failed": failures})
    for name, rows in (("seed_results", individual), ("aggregates", aggregate),
                       ("episodes", episode_csv), ("paired_episodes", paired_episodes)):
        save_csv(output / f"{name}.csv", rows)
    save_csv(output / "training.csv", [
        {**{key: None for key in ("shared_integration_seconds", "shared_adaptation_seconds",
                                  "shared_teacher_cache_seconds")}, **row} for row in budgets
    ])

    def performance(method, bank, mode, metric):
        item = next(row for row in aggregate if (row["method"], row["bank"], row["mode"], row["metric"])
                    == (method, bank, mode, metric))
        if item["n"] != 3:
            return f"Pending ({item['n']}/3)"
        return f"{100 * item['mean']:.1f} ± {100 * item['sd']:.1f}"

    def budget_text(method, key):
        rows = [r for r in budgets if r["method"] == method
                and f"{r['seed']}-{method}-checkpoint" in statuses and r[key] is not None]
        if len(rows) != 3:
            return f"Partial ({len(rows)}/3)"
        return f"{statistics.mean(row[key] for row in rows):,.2f}" if key == "task_gpu_hours" else str(
            round(statistics.mean(row[key] for row in rows)))
    main_rows = [[NAMES[m], *(performance(m, b, primary(m), k) for b in BANKS for k in METRICS[:2]),
                  "17000", *(budget_text(m, k) for k in ("interactions", "expert_queries", "task_gpu_hours"))]
                 for m in METHODS]
    headers = ["Method", "Regular official", "Regular object", "OOD official", "OOD object",
               "Updates", "Learner actions", "Expert queries", "GPU-hours"]
    lines = ["# PushT multi-seed results", "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in main_rows]
    lines += ["", "## Inference ablation", "",
              "| Method | Inference | Regular official | Regular object | OOD official | OOD object |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += ["| " + " | ".join([NAMES[m], i, *(performance(m, b, i, k) for b in BANKS for k in METRICS[:2])]) + " |"
              for m in METHODS if m not in "BD" for i in LEWAM_MODES]
    lines += ["", "## Paired differences", "",
              "| Comparison | Bank | Metric | Mean pp | Sample SD pp | Matched seeds |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in paired:
        mean = f"{row['mean']:+.1f}" if row["mean"] is not None else "Pending"
        sd = f"{row['sd']:.1f}" if row["sd"] is not None else "—"
        lines.append(f"| {row['pair']} | {row['bank']} | {row['metric']} | {mean} | {sd} | {row['n']}/3 |")
    lines += ["", "## Interpretation", "",
              "Success cells show the three-seed mean ± sample SD in percent. Seed uncertainty is limited with three training seeds.",
              "Regular evaluation uses held-out perturbations of expert routes. The fixed upstream checkpoint may share route families.",
              "A and C match interaction and query targets at 15,000 and 3,000 respectively. Confirm realized counts in training.csv.",
              "A and F use different initializations and have 6,000 and 3,000 blind updates respectively. Each uses the 3k adapted teacher.",
              "The seed-42 historical 57% for the offline curriculum used gradient inference. The main table uses best-of-K.",
              "Task GPU-hours measure assigned GPU time within method tasks. Shared preparation, evaluation, and allocation are recorded separately.",
              "", f"Incomplete or failed tasks: {len(failures)}. See results.json for details."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    row_end = r" \\"
    latex = [r"\begin{tabular}{lrrrrrrrr}", " & ".join(headers) + row_end, r"\hline"]
    latex.extend(" & ".join(field.replace("±", r"\(\pm\)") for field in row) + row_end for row in main_rows)
    (output / "main_results.tex").write_text("\n".join([*latex, r"\end{tabular}"]) + "\n")
    figures(root, campaign, output, cells, budgets)


def figures(root, campaign, output, cells, budgets):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def success(ax, methods, bank, metric):
        for x, method in enumerate(methods):
            values = [100 * cells[(method, seed, bank, primary(method))][metric]
                      for seed in SEEDS if (method, seed, bank, primary(method)) in cells]
            if values:
                ax.errorbar(x, statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None,
                            fmt="_", markersize=13, color=COLORS[method], capsize=4)
                ax.scatter(x + np.linspace(-.12, .12, len(values)), values, color=COLORS[method], s=16)
        ax.set(ylim=(-3, 103), ylabel=f"{metric.title()} success (%)", title=BANK_NAMES[bank],
               xticks=range(len(methods)), xticklabels=[NAMES[m] for m in methods])
        ax.tick_params(axis="x", labelrotation=24)

    for bank in BANKS:
        for metric in METRICS[:2]:
            fig, ax = plt.subplots(figsize=(8, 3.9))
            success(ax, METHODS, bank, metric)
            save(fig, f"{bank}_{metric}_success")
    for name, methods in (("progressive_vs_abrupt", "CA"), ("offline_vs_dagger", "EF"),
                          ("original_vs_optimized", "FA"), ("individual_seed_success", METHODS)):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, bank in zip(axes, BANKS):
            success(ax, methods, bank, "official")
        save(fig, name)

    for name, keys in (("training_losses", ("dynamics", "flow", "alignment", "sigreg")),
                       ("latent_statistics", ("effective_rank", "latent_variance"))):
        fig, axes = plt.subplots(len(keys), 1, figsize=(8, 2.2 * len(keys)), squeeze=False)
        for ax, key in zip(axes[:, 0], keys):
            for method in "EFCA":
                for validation in ((False, True) if name == "training_losses" else (True,)):
                    curves = []
                    for seed in SEEDS:
                        base = history(root, campaign, method, seed)
                        if seed == 42 and method == "E":
                            base = base / "checkpoints/student/curriculum"
                        lookup = key
                        if validation and name == "training_losses":
                            lookup = ("validation_" if method == "E" else "offline_validation_") + key
                        if method == "E" and key == "latent_variance":
                            lookup = "validation_latent_variance"
                        values = [read(path) for path in sorted((base / "metrics").glob("*.json"))]
                        curves.append({row["step"]: row[lookup] for row in values if lookup in row})
                    available = [curve for curve in curves if curve]
                    if available:
                        steps = sorted(set.intersection(*(set(curve) for curve in available)))
                        if steps:
                            matrix = np.array([[curve[step] for step in steps] for curve in available])
                            avg = matrix.mean(0)
                            ax.plot(steps, avg, "--" if validation and name == "training_losses" else "-",
                                    color=COLORS[method], label=method if not validation or name == "latent_statistics" else None)
                            if len(available) > 1:
                                sd = matrix.std(0, ddof=1)
                                ax.fill_between(steps, avg - sd, avg + sd, color=COLORS[method], alpha=.13)
            ax.set(ylabel=key.replace("_", " "), xlabel="Student updates")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(ncol=4)
        fig.tight_layout()
        save(fig, name)

    for name, xlabel in (("success_vs_latency", "Mean inference latency (ms per decision)"),
                         ("success_vs_compute", "Method task GPU-hours")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        compute = {(x["method"], x["seed"]): x["task_gpu_hours"] for x in budgets}
        for ax, bank in zip(axes, BANKS):
            for (method, seed, current_bank, mode), row in cells.items():
                if current_bank != bank:
                    continue
                x = row["inference_latency_ms"] if name.endswith("latency") else compute[method, seed]
                if x is None or (name.endswith("compute") and mode != primary(method)):
                    continue
                ax.scatter(x, 100 * row["official"], color=COLORS[method],
                           marker={"direct": "x", "best_of_k": "o", "grad": "^", "deterministic": "s"}[mode])
            ax.set(xlabel=xlabel, ylabel="Official success (%)", title=BANK_NAMES[bank], ylim=(-3, 103))
        fig.tight_layout()
        save(fig, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("campaign", type=Path)
    opts = parser.parse_args()
    main(opts.root, opts.campaign)
