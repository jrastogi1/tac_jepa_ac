"""Verify the instrumented split and report matched-distribution expert-window results."""

from itertools import combinations
from pathlib import Path
import sys

import h5py
import numpy as np

from .expert_bank import FEATURES
from .followup import read
from .heldout_diagnostics import BLIND, VISUAL
from .heldout_report import compare, pct
from .source import save_json
from .teacher_cache import digest


NAMES = (VISUAL[1], *BLIND[4:], BLIND[0])
LABELS = dict(zip(NAMES, ("LeWAM teacher best-of-K", "LeWAM student direct", "LeWAM student best-of-K",
                         "LeWAM student gradient", "Standard BC")))


def audit(root, out):
    replay = root / "replay"
    manifest = replay / "validation.json"
    bank = read(out / "bank.json")
    keys = [{np.asarray(row[field], dtype=np.float32).tobytes() for row in bank}
            for field in ("state", "goal_state")]
    rounded = [{np.round(np.asarray(row[field][:5], dtype=np.float32), 3).tobytes() for row in bank}
               for field in ("state", "goal_state")]
    result = {}
    for split, ids in read(manifest)["episodes"].items():
        counts = dict(exact_initial=0, exact_goal=0, rounded_initial=0, rounded_goal=0)
        frames = 0
        for ep in ids:
            with h5py.File(replay / f"episode-{ep}.h5", "r") as file:
                states = file["diagnostics/replayed_state"][:].astype(np.float32)
            frames += len(states)
            for state, pose in zip(states, np.round(states[:, :5], 3)):
                full, reduced = state.tobytes(), pose.tobytes()
                counts["exact_initial"] += full in keys[0]
                counts["exact_goal"] += full in keys[1]
                counts["rounded_initial"] += reduced in rounded[0]
                counts["rounded_goal"] += reduced in rounded[1]
        assert not any(counts.values()), f"Overlap in replay split {split}: {counts}"
        result[split] = {"episodes": len(ids), "frames": frames, **counts}
    save_json(out / "instrumented-overlap.json", {"replay_manifest_sha256": digest(manifest),
              "bank_sha256": digest(out / "bank.json"), "splits": result,
              "exact_trajectory_matches": 0, "reason": "An identical trajectory must contain its exact evaluation start."})


def summarize(rows, rows_bank):
    assert [r["episode"] for r in rows] == [r["episode"] for r in rows_bank]
    unsolved = [r for r, window in zip(rows, rows_bank)
                if np.linalg.norm(np.asarray(window["state"][2:4])-window["goal_state"][2:4]) >= 20 or
                abs((window["state"][4]-window["goal_state"][4]+np.pi)%(2*np.pi)-np.pi) >= np.pi/9]
    def mean(values):
        return float(np.mean(values)) if len(values) else None

    return {
        "episodes": len(rows), "initially_unsolved_n": len(unsolved),
        **{field: mean([r.get(field) for r in rows if r.get(field) is not None])
           for field in ("success", "object_only_success", "final_block_position_error",
                         "final_block_orientation_error_rad", "final_pusher_position_error",
                         "contact_fraction", "inference_seconds", "wall_seconds")},
        "initially_unsolved_success": mean([r["success"] for r in unsolved]),
        "initially_unsolved_object_success": mean([r["object_only_success"] for r in unsolved
                                                  if "object_only_success" in r]),
        "no_contact": mean([r["time_to_first_contact"] is None for r in rows]),
        "planning_latency_seconds": mean([v for r in rows for v in r.get(
            "inference_latency_seconds", r.get("planning_latency_seconds", ()))])}


def report(root, out):
    bank = read(out / "bank.json")
    previous = root / "truly-heldout-eval"
    original = read(root / "baseline-comparison/banks/final.json")
    ood = read(previous / "bank.json")
    rows = {name: [read(out / "evaluations/expert" / name / f"episode-{i:03}.json") for i in range(100)]
            for name in NAMES}
    for records in rows.values():
        assert [(r["episode"],r["goal_row"]) for r in records] == [(r["episode"],r["goal_row"]) for r in bank]
    data = {"generated": {name:summarize(records,bank) for name,records in rows.items()}, "original": {}, "random_ood": {}}
    evaluation = root / "pusht-lewam-curriculum/evaluations"
    for name in NAMES:
        mode = name.split("-")[1]
        if name in BLIND[4:]:
            prior = read(evaluation / "final/curriculum/final" / f"{mode}-e5/measurements.json")["episodes"]
            data["original"][name] = summarize(prior,original)
        if name == NAMES[-1]:
            value = read(root / "frozen-jepa-policy/evaluation/final/standard-bc/step-12000-e10/measurements.json")
            data["original"][name] = summarize(value["episodes"],original)
        path = previous / "results" / name / "measurements.json"
        if path.exists():
            data["random_ood"][name] = summarize(read(path)["episodes"],ood)
        elif name == VISUAL[1]:
            folder = root / "pusht-heldout-diagnostics/evaluations/visual/lewam-teacher"
            files = sorted(folder.glob("episode-*.json"))
            if len(files) == 100:
                data["random_ood"][name] = summarize([read(path) for path in files],ood)
    paired = {f"{left} minus {right}": {field:compare(rows[left],rows[right],field)
              for field in ("success","object_only_success")} for left,right in combinations(NAMES,2)}
    stats = read(out / "bank-statistics.json")
    save_json(out / "results.json", {"summaries": data, "paired": paired,
              "episode_wall_sum_seconds": sum(r["wall_seconds"] for group in rows.values() for r in group)})
    lines = ["# Push-T held-out expert-window evaluation", "",
             "These are new simulator trajectories generated by adding fresh action noise and small reset perturbations "
             "to archive expert routes. DINO-WM describes generating the source data by noisy replay of human demonstrations. "
             "The available templates are already noisy, so this bank tests new executions within familiar expert-route families. "
             "Exact state and trajectory checks do not establish independence at the demonstration-family level. "
             "[DINO-WM data-generation description](https://arxiv.org/html/2411.04983)", "",
             f"All **{len(stats['expert_replay'])}** replayed expert windows reached the recorded 24-action goal. "
             "All audited archive and instrumented replay overlap counts were zero. Matching used simulator features before model inference. "
             "Evaluation starts with one causal observation and an empty action history, as in the original final bank. "
             "Prefix replay preserves physical state and velocities. The ring is cleared before the initial policy observation.", "",
             "| Bank | Controller | Official | Object-only | Initially unsolved official / object | Block position / angle / pusher error | Contact / no contact | Plan latency |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    def rate(x):
        return "—" if x is None else pct(x)

    def number(x):
        return "—" if x is None else f"{x:.3f}"

    for label in data:
        for name in NAMES:
            m = data[label].get(name)
            if m is None:
                continue
            controller = LABELS[name]
            lines.append(f"| {label} | {controller} | {rate(m['success'])} | {rate(m['object_only_success'])} | "
                         f"{rate(m['initially_unsolved_success'])} / {rate(m['initially_unsolved_object_success'])} "
                         f"(n={m['initially_unsolved_n']}) | {number(m['final_block_position_error'])} / "
                         f"{number(m['final_block_orientation_error_rad'])} / {number(m['final_pusher_position_error'])} | "
                         f"{rate(m['contact_fraction'])} / {rate(m['no_contact'])} | "
                         f"{number(m['planning_latency_seconds'])} s |")
    lines += ["", "Historical comparisons use recorded evaluations. The LeWAM teacher has a separate 96% validation "
              "qualification result and no recorded result on the original final bank. All reported BC runs use E=10.", "",
              "## Bank distributions", "",
              "| Feature | Original median [10th, 90th] | Generated median [10th, 90th] | Random bank median [10th, 90th] | Generated distance vs original |",
              "|---|---:|---:|---:|---:|"]
    for feature in FEATURES:
        item=stats["distributions"][feature]
        values=[f"{m['median']:.3f} [{m['q10']:.3f}, {m['q90']:.3f}]" for m in
                (item["original"],item["generated"],item["random_ood"])]
        lines.append(f"| {feature} | " + " | ".join(values) + f" | {item['distance_vs_original']:.3f} |")
    lines += ["", "Distances are empirical KS statistics for scalar features and differences of first circular moments "
              "for angles. Binary proportions are the means in the JSON file.", "",
              "## Within-bank paired differences", "",
              "| Controller contrast | Official difference [95% CI] | Object-only difference [95% CI] |",
              "|---|---:|---:|"]
    for name, fields in paired.items():
        formatted = [f"{m['difference']*100:+.1f} [{m['ci'][0]*100:+.1f}, {m['ci'][1]*100:+.1f}] pp"
                     for m in fields.values()]
        left,right=name.split(" minus ")
        lines.append(f"| {LABELS[left]} minus {LABELS[right]} | " + " | ".join(formatted) + " |")
    best = max(NAMES[1:], key=lambda name: data["generated"][name]["success"])
    lines += ["", "## Generalization across banks", "",
              f"On the generated bank, the teacher reached {rate(data['generated'][NAMES[0]]['success'])} official "
              f"success. The highest blind official rate was {rate(data['generated'][best]['success'])} for {LABELS[best]}.", ""]
    for name in NAMES:
        new = data["generated"][name]["success"]
        history = data["original"].get(name)
        random = data["random_ood"].get(name)
        contrasts = []
        if history:
            contrasts.append(f"{(new-history['success'])*100:+.1f} pp relative to the original bank")
        if random:
            contrasts.append(f"{(new-random['success'])*100:+.1f} pp relative to the random bank")
        if contrasts:
            lines.append(f"- {LABELS[name]}: " + " and ".join(contrasts) + ".")
    lines += ["", "The cross-bank comparisons are descriptive. Bank construction used known expert route families, "
              "and median initial block-to-goal position error is higher in the generated bank. "
              "The paired intervals use 5,000 resamples within the generated bank.", "",
              "[Bank statistics](bank-statistics.json) · [Replay independence audit](instrumented-overlap.json) · "
              "[Episode summaries and runtime](results.json)", ""]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    (audit if "--audit" in sys.argv else report)(Path(sys.argv[1]),Path(sys.argv[2]))
