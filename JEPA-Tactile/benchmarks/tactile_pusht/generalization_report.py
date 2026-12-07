"""Paired zero-shot generalization results and measured compute."""

from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from .followup import read
from .source import save_json


def bootstrap(delta):
    sample = np.asarray(delta, dtype=float)
    draws = np.random.default_rng(42).choice(sample, (10000, len(sample)), replace=True).mean(1)
    return {"mean": float(sample.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "wins": int((sample > 0).sum()), "losses": int((sample < 0).sum())}


def vector(rows, key="success"):
    return np.asarray([row[key] for row in rows], dtype=float)


def identity(rows):
    return [(row["episode"], row["initial_row"]) for row in rows]


def comparison(a, b):
    assert identity(a) == identity(b) and len(set(identity(a))) == len(a)
    difference = vector(a) - vector(b)
    success = bootstrap(100 * difference)
    wins, losses = success["wins"], success["losses"]
    success["p_exact"] = binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.
    return {"success_pp": success, **{key: bootstrap(vector(a, key) - vector(b, key)) for key in (
        "final_pusher_position_error", "final_block_position_error", "final_block_orientation_error_rad",
        "final_overlap", "final_combined_error", "inference_seconds")}}


def summarize(rows):
    n = len(rows)
    result = {key: float(vector(rows, key).mean()) for key in (
        "success", "object_only_success", "final_pusher_position_error", "final_block_position_error",
        "final_block_orientation_error_rad", "final_overlap", "final_combined_error",
        "min_combined_error", "max_post_event_error", "inference_seconds", "wall_seconds", "episode_actions",
        "contact_fraction", "contact_losses", "contacts_recovered", "mean_tactile_impulse")}
    losses = sum(row["contact_losses"] for row in rows)
    result["contact_recovery_rate"] = sum(row["contacts_recovered"] for row in rows) / losses if losses else None
    result["n"] = n
    success_times = [row["post_event_time_to_success"] for row in rows if row["post_event_time_to_success"] is not None]
    result["actions_to_success"] = float(np.mean(success_times)) if success_times else None
    contacts = [row["time_to_first_contact"] for row in rows if row["time_to_first_contact"] is not None]
    result["actions_to_first_contact"] = float(np.mean(contacts)) if contacts else None
    result["inference_ms_per_call"] = 1000 * float(np.mean([t for row in rows for t in row["inference_latency_seconds"]]))
    result["timing_seconds_per_episode"] = {key: float(np.mean([row["timing"][key] for row in rows]))
                                             for key in rows[0]["timing"]}
    result["success_by_budget"] = {key: sum(row["success_by_budget"][key] for row in rows) / n
                                   for key in rows[0]["success_by_budget"]}
    if rows[0]["event"]:
        events = [row["event"] for row in rows]
        pre_contact = [row for row in rows if row["event"]["pre_contact"]]
        effective = [row for row in rows if row["event"]["contact_interrupted"]]
        delays = [event["time_to_next_contact"] for event in events if event["time_to_next_contact"] is not None]
        result["event"] = {
            **{key: float(np.mean([evt[key] for evt in events])) for key in (
                "applied", "pusher_displacement", "block_displacement", "block_rotation_degrees", "pre_contact",
                "contact_interrupted")},
            "contact_interruption_rate_given_contact": len(effective) / len(pre_contact) if pre_contact else None,
            "contact_recovered_given_interruption": sum(row["event"]["time_to_next_contact"] is not None
                                                        for row in effective) / len(effective) if effective else None,
            "post_event_success_given_interruption": sum(row["success"] for row in effective) / len(effective) if effective else None,
            "time_to_next_contact": float(np.mean(delays)) if delays else None,
        }
    if rows[0]["switch"]:
        result["switch"] = {key: float(np.mean(values)) for key, values in {
            "combined_error_at_switch": [row["switch"]["error_to_new_goal"][3] for row in rows],
            "error_reduction": [row["switch"]["error_reduction"] for row in rows],
            "decision_ms": [row["switch"]["first_decision_seconds"] * 1000 for row in rows],
        }.items()}
    if len(rows[0]["stage_completion_actions"]) == 3:
        completed = [[row["stage_completion_actions"][stage] for row in rows] for stage in range(3)]
        cumulative = [sum(action is not None for action in stage) for stage in completed]
        result["stage_success"] = [count / n for count in cumulative]
        result["stage_conditional_success"] = [count / denom if denom else None
                                               for count, denom in zip(cumulative, [n, *cumulative[:2]])]
        result["stage_mean_actions"] = [float(np.mean([action for action in stage if action is not None]))
                                        if count else None for stage, count in zip(completed, cumulative)]
    return result


def matched_reference(label):
    group, name = label.split("/")
    if group == "disturbances" and name != "nominal":
        return "disturbances/nominal"
    if group == "physics_shift" and name != "nominal":
        return "physics_shift/friction-reference" if name.startswith("friction-") and name != "friction-reference" else "physics_shift/nominal"
    if group == "long_horizon" and name != "25":
        return "long_horizon/25"
    if label == "goal_switching/switch":
        return "goal_switching/b-from-start"
    return None


def plots(out, conditions, data, summaries, paired, changes, support_path):
    folder = out / "comparison"
    focus = ("curriculum-12k", "abrupt-12k", "bc-12k-10", "bc-12k-25", "teacher", "fast-lewm",
             "curriculum-21k", "abrupt-21k")

    def save(name, ylabel=None):
        if ylabel:
            plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(folder / f"{name}.png", dpi=125)
        plt.close()

    support = np.load(support_path)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].scatter(*support["goal_states"][::20, 2:4].T, s=3, alpha=.25, label="Training support")
    axes[1].hist(support["goal_states"][:, 4] % (2 * np.pi), bins=24, density=True, histtype="step", label="Training")
    for label in conditions:
        if not label.startswith("goal_ood/"):
            continue
        rows = conditions[label]["bank"]
        goals = np.asarray([row["goals"][0]["state"] for row in rows])
        axes[0].scatter(*goals[:, 2:4].T, s=8, label=label.split("/")[1])
        axes[1].hist(goals[:, 4] % (2 * np.pi), bins=24, range=(0, 2*np.pi), density=True, histtype="step")
        axes[2].scatter(goals[:, 4] % (2 * np.pi), [row["goals"][0]["training_bin_counts"][2] for row in rows],
                        s=8, label=label.split("/")[1])
    axes[0].set(xlabel="Block x", ylabel="Block y")
    axes[1].set(xlabel="Wrapped angle (rad)", ylabel="Density")
    axes[2].set(xlabel="Wrapped angle (rad)", ylabel="Joint training occupancy")
    axes[0].legend(fontsize=7)
    save("training-and-ood-goals")

    def lines(group, name, keys=None):
        labels = keys or [key for key in summaries if key.startswith(group + "/")]
        if not labels:
            return
        plt.figure(figsize=(max(7, len(labels)*.65), 4))
        for method in focus:
            values = [(i, 100 * summaries[key][method]["success"]) for i, key in enumerate(labels)
                      if method in summaries.get(key, {})]
            if values:
                plt.plot(*zip(*values), ".-", label=method)
        plt.xticks(range(len(labels)), [key.split("/")[1] for key in labels], rotation=35, ha="right")
        plt.legend(fontsize=7, ncol=2)
        save(name, "Success (%)")

    lines("goal_ood", "absolute-ood-success")
    lines("long_horizon", "success-vs-expert-horizon")
    lines("physics_shift", "success-vs-physics")
    lines("disturbances", "success-vs-disturbance-severity",
          sorted((key for key in summaries if key.startswith("disturbances/")),
                 key=lambda key: (key.split("/")[1].split("-")[0],
                                  int(key.rsplit("-", 1)[1]) if "-" in key else 0)))

    for selector, feature, plot_name, xlabel in (
        ("goal_ood", lambda goal: -np.log1p(goal["training_bin_counts"][2]),
         "success-vs-goal-novelty", "Negative log joint training occupancy"),
        ("long_horizon", lambda goal: goal["combined_distance"], "success-vs-physical-difficulty",
         "Initial combined goal distance"),
    ):
        plt.figure(figsize=(7, 4))
        for method in focus:
            points = [(feature(case["goals"][-1]), row["success"]) for key, methods in data.items()
                      if key.startswith(selector + "/") and method in methods
                      for row, case in zip(methods[method], conditions[key]["bank"])]
            if not points:
                continue
            bins = np.array_split(np.asarray(sorted(points)), min(8, len(points)))
            plt.plot([x[:, 0].mean() for x in bins], [100*x[:, 1].mean() for x in bins], ".-", label=method)
        plt.xlabel(xlabel)
        if plt.gca().has_data():
            plt.legend(fontsize=7)
        save(plot_name, "Success (%)")

    if "goal_switching/switch" in data:
        plt.figure(figsize=(8, 4))
        for method, rows in data["goal_switching/switch"].items():
            plt.plot(np.mean([[step[3] for step in row["trace"]] for row in rows], axis=0), label=method)
        plt.axvline(24.5, color="black", ls="--")
        plt.xlabel("Action index")
        plt.legend(fontsize=7)
        save("goal-switch-error", "Combined goal error")

    if "goal_switching/sequence" in summaries:
        plt.figure(figsize=(7, 4))
        for method, stats in summaries["goal_switching/sequence"].items():
            plt.plot(["Goal A", "Goal B", "Goal C"], np.asarray(stats["stage_success"]) * 100, ".-", label=method)
        plt.legend(fontsize=7)
        save("sequential-completion", "Unconditional success (%)")

    if "disturbances/translation-20" in data:
        plt.figure(figsize=(8, 4))
        for method in ("curriculum-12k", "bc-12k-10"):
            for key in ("disturbances/nominal", "disturbances/translation-20"):
                if method in data.get(key, {}):
                    plt.plot(np.mean([[step[3] for step in row["trace"]] for row in data[key][method]], axis=0),
                             label=f"{method}, {key.split('/')[1]}")
        plt.axvline(24.5, color="black", ls="--")
        plt.legend(fontsize=7)
        save("paired-disturbance-trajectories", "Combined goal error")

    if changes:
        plt.figure(figsize=(11, 5))
        names = list(changes)
        for model in focus[:4]:
            points = [(i, changes[key][model]["delta"]["mean"]) for i, key in enumerate(names)
                      if model in changes[key]]
            if points:
                plt.plot(*zip(*points), ".-", label=model)
        plt.axhline(0, color="black", lw=.5)
        plt.xticks(range(len(names)), names, rotation=65, ha="right", fontsize=7)
        plt.legend(fontsize=7)
        save("degradation", "Difference (percentage points)")

    if paired:
        reference = "curriculum-12k minus bc-12k-10"
        points = [(key, values[reference]["success_pp"]) for key, values in paired.items() if reference in values]
        if points:
            plt.figure(figsize=(8, max(4, .28*len(points))))
            for i, (label, point) in enumerate(points):
                plt.plot(point["ci95"], [i, i], color="tab:blue")
                plt.plot(point["mean"], i, ".", color="tab:blue")
            plt.yticks(range(len(points)), [key for key, _ in points], fontsize=8)
            plt.axvline(0, color="black", lw=.5)
            plt.xlabel("Curriculum minus BC (percentage points)")
            save("paired-confidence-intervals")

    plt.figure(figsize=(8, 5))
    for method in focus:
        points = [(values[method]["inference_seconds"], 100 * values[method]["success"])
                  for values in summaries.values() if method in values]
        if points:
            plt.scatter(*zip(*points), s=13, label=method)
    plt.xlabel("Cumulative planner or BC policy seconds per episode")
    if plt.gca().has_data():
        plt.legend(fontsize=7)
    save("generalization-vs-inference-cost", "Success (%)")


def render(root, out, conditions):
    folder = out / "comparison"
    folder.mkdir(exist_ok=True)
    raw, compute = {}, {}
    for label in conditions:
        results = {path.parent.name: read(path) for path in (out / label).glob("*/measurements.json")}
        if results:
            raw[label] = {key: result["episodes"] for key, result in results.items()}
            compute[label] = {key: {field: result[field] for field in (
                "wall_seconds_this_session", "episode_wall_seconds_total", "gpu_hours_this_session")}
                              for key, result in results.items()}
    summaries = {key: {name: summarize(rows) for name, rows in controllers.items()}
                 for key, controllers in raw.items()}
    pairs = [("curriculum-12k", "abrupt-12k")]
    pairs += [(name, baseline) for name in ("curriculum-12k", "abrupt-12k")
              for baseline in ("bc-12k-10", "bc-12k-25")]
    supplemental = [(name + "-21k", name + "-12k") for name in ("curriculum", "abrupt")]
    paired, changes, advantage = {}, {}, {}
    p_values = []
    for label, methods in raw.items():
        paired[label] = {}
        for a, b in pairs + supplemental:
            if a in methods and b in methods:
                key = f"{a} minus {b}"
                estimate = comparison(methods[a], methods[b])
                paired[label][key] = estimate
                if (a, b) in pairs:
                    p_values.append((estimate["success_pp"]["p_exact"], label, key))
        reference = matched_reference(label)
        if reference in raw:
            changes[label] = {}
            degradation = {}
            for method, rows in methods.items():
                if method in raw[reference]:
                    nominal = raw[reference][method]
                    assert identity(rows) == identity(nominal)
                    degradation[method] = 100 * (vector(rows) - vector(nominal))
                    base = vector(nominal).mean()
                    changes[label][method] = {"reference": reference, "delta": bootstrap(degradation[method]),
                                              "retention": float(vector(rows).mean() / base) if base else None}
            advantage[label] = {f"{a} minus {b}": bootstrap(degradation[a] - degradation[b])
                                for a, b in pairs if a in degradation and b in degradation and b.startswith("bc")}
    cumulative = 0.
    for index, (p, label, key) in enumerate(sorted(p_values)):
        cumulative = max(cumulative, min(1., p * (len(p_values)-index)))
        paired[label][key]["success_pp"]["p_holm_primary_family"] = cumulative
    save_json(folder / "results.json", summaries)
    save_json(folder / "paired.json", {"within_condition": paired, "paired_degradation": changes,
                                      "relative_generalization_advantage": advantage})
    timing = {p.stem: read(p) for p in (out / "goal-cache").glob("timing-*.json")}
    loading = {p.stem: read(p) for p in (out / "model-loading").glob("*.json")}
    cache_ledger = root / "followup/teacher-target-cache/compute-report.json"
    training = read(cache_ledger) if cache_ledger.exists() else None
    allocations = {}
    for path in out.glob("job-*-start.txt"):
        job = path.name.split("-")[1]
        started = datetime.fromisoformat(path.read_text().strip())
        end_file = out / f"job-{job}-end.txt"
        end = datetime.fromisoformat(end_file.read_text().strip()) if end_file.exists() else datetime.now(started.tzinfo)
        allocations[job] = {"wall_seconds": (end - started).total_seconds(),
                            "allocated_gpu_hours": 2 * (end - started).total_seconds() / 3600,
                            "as_of": end.isoformat()}
    pilots = {str(p.parent.relative_to(out)): read(p)["gpu_hours_this_session"]
              for label in conditions for p in (out / label).glob("*/pilot.json")}
    save_json(folder / "compute.json", {"allocations": allocations, "pilot_gpu_hours": pilots,
                                      "goal_cache_per_worker": timing, "model_loading": loading,
                                      "conditions": compute, "extended_training": training,
                                      "episode_simulation_encoder_and_preprocessing": {
                                          label: {name: stats["timing_seconds_per_episode"] for name, stats in values.items()}
                                          for label, values in summaries.items()},
                                      "pretraining_compute": "Unavailable"})
    manifest_root = out / "manifests" if (out / "manifests").exists() else out.parent / "manifests"
    plots(out, conditions, raw, summaries, paired, changes, manifest_root / "training-distribution.npz")

    lines = ["# Push-T zero-shot generalization", "",
             "All checkpoints are frozen. The primary comparison uses 12,000 updates for the blind students and BC. "
             "Extended 21,000-update results are supplementary. The reported bootstrap intervals quantify variation across source episodes from one training seed.", "",
             "## Provenance", "",
             "See the locked protocol and per-controller resolved configurations for checkpoint hashes, simulator versions and bank membership. "
             "Goal inputs use archived RGB and matching goal pusher proprioception. Blind controllers receive live tactile-proprioceptive history and past commands. "
             "The frozen teacher goal cache is shared across JEPA and BC. Goal rarity is defined relative to the 500 additional multimodal trajectories.", "",
             "The original Pymunk shapes have zero effective contact friction. The friction sweep uses an explicit effective coefficient of 0.5 as its paired reference "
             "and tests 0.4 and 0.6. Original zero-friction physics remains a separate benchmark. Mass and inertia are varied independently. "
             "The kinematic pusher interventions relocate the pusher. Block interventions apply linear or angular impulse followed by one physics substep. "
             "The control buffer is cleared at action 25 in both disturbed and nominal trials.", "",
             "## Standard reference performance", ""]
    standard = root / "baseline-comparison/shared-evaluation/final"
    for name in ("fast-lewm", "teacher", "bc-selected", "bc-12k-matched", "curriculum", "abrupt", "fixed"):
        path = standard / name / "measurements.json"
        if path.exists():
            value = read(path)["summary"]
            lines.append(f"- {name} achieved {value['success']:g}% on the previous locked benchmark.")
    titles = {"goal_ood": "Novel goal configurations", "long_horizon": "Longer-horizon manipulation",
              "disturbances": "Unexpected disturbances", "physics_shift": "Changed physical dynamics",
              "goal_switching": "Sequential goal switching"}
    for group, title in titles.items():
        lines.extend(["", f"## {title}", "",
                      "| Condition | Controller | Episodes | Success | Object-only success | Block error | Pusher error | Angle (rad) | Inference s/episode |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for label, controllers in summaries.items():
            if not label.startswith(group + "/"):
                continue
            for method, stats in controllers.items():
                lines.append(f"| {label.split('/')[1]} | {method} | {stats['n']} | {stats['success']:.0%} | "
                             f"{stats['object_only_success']:.0%} | {stats['final_block_position_error']:.2f} | "
                             f"{stats['final_pusher_position_error']:.2f} | {stats['final_block_orientation_error_rad']:.3f} | "
                             f"{stats['inference_seconds']:.3f} |")
    aggregate = {
        "nominal": ["goal_ood/nominal"],
        "novel goals": [f"goal_ood/{name}" for name in ("position", "orientation", "compositional")],
        "long horizon": [f"long_horizon/{name}" for name in (50, 75, 100)],
        "disturbances": [f"disturbances/{name}-20" for name in ("translation", "rotation", "pusher", "contact")],
        "changed physics": [f"physics_shift/{name}-{factor}" for name in ("mass", "inertia", "friction") for factor in (.8, 1.2)],
        "goal switching": ["goal_switching/switch", "goal_switching/sequence"],
    }
    lines.extend(["", "## Aggregate generalization", "",
                  "Each column is an equal-weight mean of its listed conditions. Goal switching combines mid-rollout replacement and strict three-goal completion. "
                  "Disturbance aggregation uses the four moderate conditions. The columns remain separate outcomes.", "",
                  "| Controller | " + " | ".join(aggregate) + " |",
                  "|---|" + "|".join("---:" for _ in aggregate) + "|"])
    for method in sorted({name for values in summaries.values() for name in values}):
        numbers = []
        for labels in aggregate.values():
            values = [summaries[key][method]["success"] for key in labels if method in summaries.get(key, {})]
            numbers.append(f"{np.mean(values):.1%}" if len(values) == len(labels) else "—")
        lines.append(f"| {method} | " + " | ".join(numbers) + " |")
    lines.extend(["", "## Compute and interpretation", "",
                  "The compute ledger separates goal-cache construction, controller loading, online preprocessing and encoding, planning or policy inference, simulation, and extended training. "
                  "Historical Fast-LeWM pretraining compute is unavailable. The paired results include absolute differences, retention, a paired difference of degradations, "
                  "and Holm-adjusted exact tests over the primary comparison family. Confidence intervals remain exploratory.", ""])
    for group, title in titles.items():
        measured = [(key, values["curriculum-12k minus bc-12k-10"]["success_pp"]["mean"])
                    for key, values in paired.items() if key.startswith(group + "/") and
                    "curriculum-12k minus bc-12k-10" in values]
        if measured:
            best = max(measured, key=lambda item: item[1])
            worst = min(measured, key=lambda item: item[1])
            lines.append(f"- {title} showed curriculum-minus-BC differences from {worst[1]:+.1f} to {best[1]:+.1f} percentage points. "
                         "Check paired confidence intervals, nominal degradation, and object-only error before interpreting a practical advantage.")
    if not any(name.endswith("-21k") for values in summaries.values() for name in values):
        lines.append("\nThe 21k comparison is pending completed extended checkpoints. The same manifests are reserved for the supplemental pass.")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
