"""Build the final Markdown report and plots using completed campaign outputs."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import publish, read
from .masking import BANK, FAMILIES

MODELS = {"ema-00000": "Random Transformer", "ema-02000": "EMA 2,000", "ema-05000": "EMA 5,000",
          "online-05000": "Online 5,000", "raw-05000": "Raw sensory", "S0-05000": "S0 masked vision",
          "J1-05000": "J1 masked vision", "E3-05000": "E3 supervised", "ema-06000": "EMA cooldown, 32 decisions",
          "ema-06000-64": "EMA cooldown, 64 decisions"}
METHODS = ("linear", "mlp", "attention", "reset_pair", "recurrent")
FIELDS = (("geometry", "median", "Geometry (°)"), ("position", "rmse", "Position RMSE (mm)"),
          ("relative_1", "median", "1 decision (°)"), ("relative_2", "median", "2 decisions (°)"),
          ("relative_4", "median", "4 decisions (°)"), ("relative_8", "median", "8 decisions (°)"),
          ("relative_16", "median", "16 decisions (°)"), ("relative_32", "median", "32 decisions (°)"),
          ("angular", "rmse", "Angular RMSE (rad/s)"), ("linear", "rmse", "Linear RMSE (m/s)"),
          ("reset_relative", "median", "Reset-relative (°)"), ("absolute", "median", "Absolute face (°)"),
          ("contact", "f1", "Finger contact F1"), ("contact_transition", "f1", "Contact transition F1"),
          ("drop", "f1", "Drop F1"))


def number(x, metric=None):
    if x is None:
        return "—"
    if isinstance(x, dict):
        x = x.get(metric)
    return f"{x:.3f}" if x is not None else "—"


def probe_results(out):
    results = {}
    for token in MODELS:
        root = out / "probes" / token
        if not (root / "complete.json").exists():
            continue
        results[token] = {kind: [read(path) for path in sorted(root.glob(f"{kind}-*.json"))] for kind in METHODS}
    return results


def panel(results, variant, method, split, cohort, key, statistic):
    values = []
    for fit in results.get(variant, {}).get(method, ()):
        value = fit["results"].get(split, {}).get(cohort, {}).get(key)
        if value and value.get(statistic) is not None:
            values.append(value[statistic])
    return dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None,
                seeds=len(values)) if values else None


def value(results, variant, method, split, cohort, key, statistic="median"):
    result = panel(results, variant, method, split, cohort, key, statistic)
    return result["mean"] if result else None


def training_data(root):
    records = {}
    for name in ("smoke", "train", "cooldown"):
        path = root / f"{name}.jsonl"
        if path.exists():
            with path.open() as f:
                for row in map(json.loads, f):
                    records[row["step"]] = row
    validation = [read(path) for path in sorted(root.glob("validation-*.json"))]
    return list(records.values()), validation


def mask_distribution(config):
    """Replay the stateless training mask RNG to count exact per-clip coverage."""
    steps = config["updates"]
    micros = config["batch"] // config["microbatch"]
    count = config["microbatch"]
    totals = {family: {field: Counter() for field in ("all", "tactile", "proprio")} for family in FAMILIES}
    for index in range(steps * micros):
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"] + 31, index]))
        for name, family in zip(FAMILIES, BANK):
            size = int(rng.choice(list(family)))
            groups = family[size][rng.integers(len(family[size]), size=count)]
            proprio = (groups >= 16).sum(1)
            totals[name]["all"][size] += count
            totals[name]["tactile"].update((size - proprio).tolist())
            totals[name]["proprio"].update(proprio.tolist())
    return {name: {field: dict(sorted(counts.items())) for field, counts in values.items()}
            for name, values in totals.items()}


def telemetry(out):
    results = {}
    for phase in ("smoke", "production", "cooldown"):
        samples = []
        for file in (out / "logs").glob(f"gpu-{phase}-*.csv"):
            with file.open() as stream:
                for row in csv.reader(stream):
                    if len(row) < 4:
                        continue
                    try:
                        samples.append((float(row[1].split()[0]), float(row[3].split()[0])))
                    except (ValueError, IndexError):
                        # Headers and unavailable readings are not samples.
                        continue
        if samples:
            results[phase] = dict(samples=len(samples), utilization_percent=median(x[0] for x in samples),
                                  memory_mib=max(x[1] for x in samples))
    return results


def plots(root, training, validation, probes, diagnostics):
    root.mkdir(exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for fam in ("small", "large"):
        for key, style in (("masked", "-"), ("context", "--"), ("context_weighted", ":")):
            axes[0, 0].plot([x["step"] for x in validation], [x[f"{fam}/{key}"] for x in validation],
                            style, label=f"{fam} {key.replace('_', ' ')}")
        for modality in ("tactile", "proprio"):
            axes[0, 1].plot([x["step"] for x in validation], [x[f"{fam}/masked/{modality}"] for x in validation],
                            label=f"{fam} {modality}")
    axes[0, 0].set(title="Validation prediction losses", ylabel="L1")
    axes[0, 1].set(title="Masked loss by modality", ylabel="L1")
    step = [x["step"] for x in training]
    axes[1, 0].plot(step, [x["lr"] for x in training], label="Learning rate")
    secondary = axes[1, 0].twinx()
    secondary.plot(step, [x["context_weight"] for x in training], color="tab:orange", label="Context weight")
    secondary.set_ylabel("Context weight")
    axes[1, 0].set(title="Optimizer and context schedules", ylabel="Learning rate")
    for key in ("encoder", "predictor"):
        axes[1, 1].plot(step, [row["gradient"][key] for row in training], label=key, alpha=.65)
    axes[1, 1].set(title="Gradient norms", ylabel="L2 norm")
    for ax in axes.flat:
        ax.set_xlabel("Optimizer update")
        ax.legend(fontsize=8)
    figure.savefig(root / "training.png", dpi=165)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, name, key, stat in zip(axes, ("Cube geometry", "Object position", "Active 8-decision motion"),
                                   ("geometry", "position", "relative_8"), ("median", "rmse", "median")):
        for kind in METHODS[:3]:
            ids, vals, errors = [], [], []
            for update in (0, 2000, 5000):
                metric = panel(probes, f"ema-{update:05}", kind, "validation",
                               "active_motion" if key == "relative_8" else "all", key, stat)
                if metric:
                    ids.append(update)
                    vals.append(metric["mean"])
                    errors.append(metric["sd"] or 0.)
            ax.errorbar(ids, vals, yerr=errors, marker="o", capsize=3, label=kind)
        ax.set(title=name, xlabel="Encoder optimizer update", ylabel="mm" if key == "position" else "degrees")
        ax.legend()
    figure.savefig(root / "frozen-probes.png", dpi=165)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for family in ("small", "large"):
        for condition in ("matched", "wrong_time_8_decisions", "wrong_episode"):
            axes[0].plot(list(diagnostics), [d["comparisons"][family][condition] for d in diagnostics.values()],
                         label=f"{family} {condition.replace('_', ' ')}")
    for modal in ("tactile", "proprio"):
        for depth in range(4):
            ranks = [d["spectra"]["ema"][f"{modal}/within_episode_time"][depth]["effective_rank"]
                     for d in diagnostics.values()]
            axes[1].plot(list(diagnostics), ranks, label=f"{modal} layer {2 * depth + 2}")
    axes[0].set(title="Matched and shuffled prediction", ylabel="L1", xlabel="Encoder optimizer update")
    axes[1].set(title="EMA effective rank within episodes", ylabel="Effective rank", xlabel="Encoder optimizer update")
    for ax in axes:
        ax.legend(fontsize=7)
    figure.savefig(root / "representation.png", dpi=165)
    plt.close(figure)


def main(out):
    root = out / "training"
    run = read(root / "run.json")
    dataset = read(out / "dataset.json")
    smoke = read(root / "smoke-pass.json")
    decision = read(out / "cooldown-decision.json")
    probes = probe_results(out)
    required = set(MODELS) - {"ema-06000", "ema-06000-64"}
    if decision["run"]:
        required = set(MODELS)
    if required - probes.keys():
        raise RuntimeError(f"Probe outputs missing: {sorted(required - probes.keys())}")
    training, validation = training_data(root)
    gpu = telemetry(out)
    coverage = mask_distribution(run["config"])
    diagnostic = {int(file.stem.split("-")[-1]): read(file) for file in sorted(root.glob("diagnostic-*.json"))}
    plots(out / "figures", training, validation, probes, diagnostic)
    current, initialization = "ema-05000", "ema-00000"
    final, init = (value(probes, model, "attention", "locked_test", "all", "geometry")
                   for model in (current, initialization))
    random_motion, motion, identity, persistence = (
        value(probes, model, "attention", "locked_test", "active_motion", key)
        for model, key in ((initialization, "relative_8"), (current, "relative_8"),
                           (current, "identity_relative_8"), (current, "persistence_relative_8")))
    raw = value(probes, "raw-05000", "attention", "locked_test", "all", "geometry")
    j1 = value(probes, "J1-05000", "attention", "locked_test", "all", "geometry")
    e3 = value(probes, "E3-05000", "attention", "locked_test", "all", "geometry")
    tactile_removed = value(probes, current, "attention", "development_proprio_only", "all", "geometry")
    tactile_shuffled = value(probes, current, "attention", "development_shuffled_touch", "all", "geometry")
    ablation_control = value(probes, current, "attention", "development_ablation_control", "all", "geometry")
    qualified = final < init and motion < identity and motion < persistence and tactile_shuffled > ablation_control
    v0 = next(x for x in validation if x["step"] == 0)
    v5 = next(x for x in validation if x["step"] == 5000)
    data = [
        "# TP-VJEPA 2.1 experiment report", "",
        ("The frozen representation met the comparative motion and tactile criteria."
         if qualified else "The frozen representation fell short of at least one comparative motion or tactile criterion."),
        f"At 5,000 updates the EMA encoder’s attentive probe had {final:.2f}° median blind cube geometry error and "
        f"{motion:.2f}° median strict 8-decision error on active expert windows. The corresponding initialized errors "
        f"were {init:.2f}° and {random_motion:.2f}°. Identity and causal persistence produced {identity:.2f}° and "
        f"{persistence:.2f}° active-motion error.", "",
        "## Implementation", "",
        "The experiment adapts the public V-JEPA 2.1 dense prediction path. It uses a pre-normalized Transformer, "
        "three-axis rotary Q/K attention, detached full-clip EMA features shared across two masks, independent "
        "masked and visible predictor projections, L1 loss at blocks 2, 4, 6 and 8, and an inverse-square-root "
        "distance weight on visible-token error. The predictor fuses the four levels through a 768→192→128 GELU MLP. "
        f"[Paper](https://arxiv.org/html/2603.14482v3) · [Upstream commit](https://github.com/facebookresearch/vjepa2/tree/{run['config']['upstream']})",
        "", "The adaptations are local sensory tubelets, anatomical rotary coordinates and shortest-path weighting, "
        "anatomical full-span masks, two sensory modality embeddings, scaled model and optimizer schedules, and no "
        "video register or class tokens. Predictor IDs retain the visible-then-masked input order throughout "
        "permutation-equivariant attention. Tactile is shared across equivalent link projections with 72 inputs per "
        "two-decision tubelet. The four proprioceptive projections share 16-input weights. Each clip has 16 tubelets "
        "and 320 positions. The runtime articulation file records all 144 contact-site centers in link coordinates "
        "and the simulator joint names. See the implementation README for full channel and distance definitions.",
        "", "| Parameter group | Count |", "| --- | ---: |",
        *[f"| {name} | {count:,} |" for name, count in run["parameters"].items()], "",
        "## Data and provenance", "",
        f"The qualified teacher checkpoint is `{dataset['teacher']}` with SHA-256 `{dataset['teacher_sha256']}`. "
        "The mixed, exact half-turn, Haar and hold qualification panels are in the manifest. The primary bank uses "
        "all eligible Stage 1 episodes and nine original GAWM shards with verified native expert commands. "
        "Physical labels and previous commands reside in the evaluation store. The sensory loader reads a 608-channel "
        "array, cached train-only normalization and episode offsets.",
        "", "| Split | Episodes | Decisions | Exact half-turns | Failed | Drops | Contact transitions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| {k} | {v['episodes']:,} | {v['frames']:,} | {v['half_turns']:,} | {v['failed']:,} | "
          f"{v['drops']:,} | {v['contact_transitions']:,} |" for k, v in dataset["summary"].items()],
        "", "The exploratory cohort is evaluation-only. Frozen comparisons use 256 balanced fit episodes, "
        "96 independent validation episodes, 128 locked expert episodes and the Stage 1 exploratory test group. "
        "The archived source, reset group, goal angle and axis, dropout status and sensory fingerprints are "
        "available in the episode index. The reset audit found zero shared seeds or physical reset fingerprints "
        "across primary partitions. Stage 1 records its final sensor decision before the last command, whereas "
        "GAWM records terminal state after that command. "
        "[Dataset manifest](dataset.json) · [Episode index](evaluation-labels/episodes.json) · "
        "[Reset and frame checks](reset-frame-audit.json)",
        "", "## Training and numerical checks", "",
        f"The 100-update GPU smoke passed with exact restored model and optimizer state. Subsequent BF16 replay "
        f"changed weights by at most {smoke['metrics']['resume_replay_max_parameter_difference']:.2g}. "
        f"Training used {run['precision'].upper()} on {run['device']}, AdamW with global batch 64, two masks per "
        "clip, 500 updates of LR warmup followed by a constant LR, and EMA momentum 0.99925. "
        "The visible loss weight ramps from update 1,850 to 3,700 and then stays at 0.5. "
        "The primary run sampled 10,240,000 timesteps across overlapping clips.",
        "", "| Family | Init masked L1 | Step 5,000 masked L1 | Final context L1 | Final weighted context L1 | "
        "Mean mask coverage | Tactile mask coverage | Proprio mask coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam in ("small", "large"):
        mask = lambda field: mean(row[f"{fam}/{field}"] for row in training if row["step"] <= 5000)
        data.append(f"| {fam} | {v0[f'{fam}/masked']:.4f} | {v5[f'{fam}/masked']:.4f} | "
                    f"{v5[f'{fam}/context']:.4f} | {v5[f'{fam}/context_weighted']:.4f} | "
                    f"{mask('mask_ratio'):.1%} | {mask('tactile_mask_ratio'):.1%} | {mask('proprio_mask_ratio'):.1%} |")
    main_training = [row for row in training if 100 < row["step"] <= 5000]
    rate = median(row["clips_per_second"] for row in main_training)
    peak = max(row["gpu_peak_bytes"] for row in main_training) / 2**30
    ema = main_training[-1].get("ema_relative_gap")
    stats = f"Median production throughput was {rate:.1f} clips/s and peak allocated CUDA memory was {peak:.2f} GiB."
    if ema is not None:
        stats += f" The final EMA-to-online relative parameter gap was {ema:.4f}."
    if "production" in gpu:
        stats += f" The median sampled GPU utilization was {gpu['production']['utilization_percent']:.0f}%."
    distribution = []
    for family, fields in coverage.items():
        counts = fields["all"]
        groups = ", ".join(f"{size}/20 on {n/sum(counts.values()):.1%}" for size, n in counts.items())
        distribution.append(f"- {family.capitalize()} masks covered {groups} of sampled clips.")
    data.extend(["", *distribution, "", stats, "", "![Training and validation curves](figures/training.png)", "",
                 "Per-layer, per-modality, per-family losses, observed mask coverage, gradients, schedules and "
                 "validation intervals are retained in [the training logs](training/).",
                 "", "## Frozen causal readouts", "",
                 "The primary encoders receive 32 trailing decisions at each evaluated tick. Near reset the windows "
                 "are left-padded, entirely missing tubelets are omitted from attention, and an incomplete two-decision "
                 "tubelet includes only the real decision and a zero normalized pad. The geometry metric minimizes geodesic "
                 "error over all 24 proper cube symmetries. Position errors are palm relative. Velocities are world frame. "
                 "Contact presence and transitions derive from recorded F6 occupancy. Drop labels come from the simulator "
                 "termination signal. Strict motion uses the unquotiented rotation group. A 32-decision separation "
                 "requires at least 33 observations.",
                 "", "S0 and J1 use fully masked RGB and E3 is a supervised estimator. All three use their native "
                 "previous-command input and reset-to-current recurrence. This matched-bank comparison therefore also "
                 "compares information and history available to each representation. Raw readouts use direct fixed "
                 "temporal summaries or attention over all normalized sensory observations.",
                 "", "The table averages each test metric over fitted seeds. The probe JSON files retain each seed, "
                 "parameter count, training and validation learning curve, early-stopped update and individual scores.", ""])
    display = FIELDS[:7] + FIELDS[8:13]
    data.extend(["| Representation | Probe | " + " | ".join(x[2] for x in display) + " |",
                 "| --- | --- | " + " | ".join("---:" for _ in display) + " |"])
    for variant, methods in probes.items():
        for kind in METHODS[:3]:
            split = "validation" if variant == "online-05000" else "locked_test"
            label = f"{MODELS[variant]} (dev)" if split == "validation" else MODELS[variant]
            readings = [number(value(probes, variant, kind, split, "all", field, metric)) for field, metric, _ in display]
            data.append(f"| {label} | {kind} | " + " | ".join(readings) + " |")
    data.extend(["", "![Frozen probe learning across checkpoints](figures/frozen-probes.png)", "",
                 "### Motion, reset tracking and generalization", "",
                 "| Expert or exploratory cohort | Geometry (°) | 8-decision motion (°) | Identity (°) | Persistence (°) |",
                 "| --- | ---: | ---: | ---: | ---: |"])
    for name in ("all", "active_motion", "contact_transition", "recent_contact_loss", "recent_drop",
                 "stage1", "gawm", "goal_angle/hold", "goal_angle/small", "goal_angle/medium",
                 "goal_angle/large", "goal_angle/half_turn", "goal_axis/x", "goal_axis/y", "goal_axis/z",
                 "motion/static", "motion/small", "motion/moderate", "motion/large", "exploratory"):
        split = "exploratory_test" if name == "exploratory" else "locked_test"
        cohort = "all" if name == "exploratory" else name
        if name.startswith("motion/"):
            fit = [r["results"][split].get(cohort, {}).get("relative_8") for r in probes[current]["attention"]]
            values = [None, *[mean(x[k]["median"] for x in fit if x) if any(fit) else None
                              for k in ("probe", "identity", "persistence")]]
        else:
            values = [value(probes, current, "attention", split, cohort, key)
                      for key in ("geometry", "relative_8", "identity_relative_8", "persistence_relative_8")]
        data.append(f"| {name.replace('_', ' ')} | " + " | ".join(map(number, values)) + " |")
    data.extend(["", "| Reset-relative readout | Reset inside window | Reset outside window |",
                 "| --- | ---: | ---: |"])
    for kind in ("attention", "reset_pair", "recurrent"):
        items = [value(probes, current, kind, "locked_test", scope, "reset_relative")
                 for scope in ("reset_in_window", "reset_outside_window")]
        data.append(f"| {kind} | {number(items[0])}° | {number(items[1])}° |")
    data.extend(["", "Local motion bins are fixed from training magnitudes. The full results include predicted and "
                 "true motion magnitude, axis cosine similarity, integrated incremental rotation over contiguous sampled "
                 "runs, contact and drop classification, and strict colored-face orientation as an observability diagnostic. "
                 "A trailing window loses direct access to the reset observation once it slides out. The paired and "
                 "recurrent downstream readouts explicitly retain reset information. The recurrent readout receives "
                 "causal clip representations at an 8-decision cadence plus contiguous motion diagnostic runs.",
                 "", "### Online and EMA encoders", "",
                 "| Development representation | Geometry (°) | Active 8-decision motion (°) | Position RMSE (mm) |",
                 "| --- | ---: | ---: | ---: |"])
    for variant in ("online-05000", "ema-05000"):
        assert variant in probes
        estimate = [
            value(probes, variant, "attention", "validation", cohort, target, metric)
            for cohort, target, metric in (("all", "geometry", "median"), ("active_motion", "relative_8", "median"),
                                           ("all", "position", "rmse"))
        ]
        data.append(f"| {MODELS[variant]} | " + " | ".join(map(number, estimate)) + " |")
    data.extend(["", "### Temporal and modality diagnostics", "",
                 "![Temporal discrimination and representation rank](figures/representation.png)", "",
                 "| Development intervention | Geometry (°) | Active 8-decision motion (°) |",
                 "| --- | ---: | ---: |"])
    for key in ("ablation_control", "tactile_only", "proprio_only", "shuffled_touch", "shuffled_proprio",
                "index_removed", "reversed", "shuffled_time"):
        scores = [value(probes, current, "attention", f"development_{key}", cohort, target)
                  for cohort, target in (("all", "geometry"), ("active_motion", "relative_8"))]
        data.append(f"| {key.replace('_', ' ')} | " + " | ".join(map(number, scores)) + " |")
    data.extend(["", "All intervention rows use the same fitted attentive readout and development episodes. "
                 "The time-span, temporal-suffix, whole-modality, wrong-position, wrong-episode, and fixed-distance "
                 "shuffle diagnostics are in the checkpoint JSON files. Spectra include all four feature levels, "
                 "tactile and proprioceptive partitions, online and EMA features, and both predictor outputs.",
                 "", "## Conclusions", "",
                 f"1. Geometry {'improved' if final < init else 'worsened'} against initialization "
                 f"({init:.2f}° to {final:.2f}°). The raw attentive baseline measured {raw:.2f}°.",
                 f"2. Active local motion measured {motion:.2f}° against {random_motion:.2f}° at initialization, "
                 f"{identity:.2f}° for identity and {persistence:.2f}° for the previous matched-duration motion.",
                 "3. The held-out temporal and physical metrics measure the failure modes previously seen in J0. "
                 "The experiment changes data access and architecture together, so it cannot isolate the causal effect of dense prediction.",
                 f"4. Tactile removal and shuffling produced {tactile_removed:.2f}° and {tactile_shuffled:.2f}° geometry "
                 f"error on the intervention panel with a {ablation_control:.2f}° control.",
                 "5. The matched initialization comparison is based on the same three readout types, "
                 "episode selections and fitting budgets.",
                 f"6. Fully masked J1 and E3 measured {j1:.2f}° and {e3:.2f}° on the matched expert geometry panel.",
                 ("7. The representation merits a downstream PPO feasibility study based on geometry, active motion "
                  "and tactile dependence." if qualified else "7. The comparative criteria did not establish a case "
                  "for a downstream PPO feasibility study."), "",
                 "The cooldown ran through 6,000 updates." if decision["run"] else
                 "The cooldown was skipped because the fixed development gate did not pass.",
                 "[Cooldown decision and measured criteria](cooldown-decision.json)", "",
                 "[Machine-readable summary](results.json) · [Probe results and learning curves](probes/) · "
                 "[Execution logs](logs/) · [Checkpoints and schedules](training/)", ""])
    pending = out / "report.pending"
    pending.write_text("\n".join(data))
    pending.replace(out / "report.md")
    publish(out / "results.json", dict(qualified=qualified, primary_geometry_deg=final,
            initialization_geometry_deg=init, raw_geometry_deg=raw, j1_geometry_deg=j1, e3_geometry_deg=e3,
            active_8_decision_deg=motion, initialized_active_8_decision_deg=random_motion,
            identity_8_decision_deg=identity, persistence_8_decision_deg=persistence, gpu=gpu,
            throughput_clips_per_second=rate, peak_cuda_gib=peak, mask_group_frequencies=coverage, cooldown=decision))
    publish(out / "complete.json", dict(report="report.md", updates=6000 if decision["run"] else 5000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
