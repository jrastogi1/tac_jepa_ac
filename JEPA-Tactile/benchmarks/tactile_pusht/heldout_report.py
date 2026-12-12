"""Consolidate paired diagnostic scores, bootstrap intervals, plots and telemetry."""
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .followup import read
from .heldout_diagnostics import BLIND, VISUAL, decorate
from .source import save_json

FIELDS = ("success", "object_only_success")
PAIR = {VISUAL[0]: BLIND[1], VISUAL[1]: BLIND[5]}


def compare(new, old, field):
    assert len(new) == len(old) and len(new) > 0
    delta = np.array([int(a[field]) - int(b[field]) for a, b in zip(new, old)])
    sampled = np.random.default_rng(42).choice(delta, (5000, len(delta))).mean(axis=1)
    return {"difference": float(delta.mean()), "ci": np.quantile(sampled, [.025, .975]).tolist()}


def average(values, fn=np.mean):
    return float(fn(values)) if len(values) else None


def metrics(rows):
    scalar = ("final_block_position_error", "final_block_orientation_error_rad", "final_pusher_position_error",
              "contact_fraction", "time_to_first_contact", "contact_losses", "contacts_recovered",
              "first_success_action", "first_object_success_action", "inference_seconds", "wall_seconds")
    result = {key: {stat: average([row[key] for row in rows if row[key] is not None], fn)
                    for stat, fn in (("mean", np.mean), ("median", np.median))}
              for key in scalar}
    latencies = [latency for row in rows for latency in row["inference_latency_seconds"]]
    result.update({field: average([row[field] for row in rows]) for field in FIELDS})
    result["planning_latency_seconds"] = average(latencies)
    result["no_contact"] = average([row["time_to_first_contact"] is None for row in rows])
    result["failures"] = dict(Counter(row["failure_mode"] for row in rows))
    result["flags"] = dict(Counter(key for row in rows for key, flag in row["flags"].items() if flag))
    result["episode_wall_sum_seconds"] = sum(row["wall_seconds"] for row in rows)
    return result


def pct(x):
    return f"{x:.1%}"


def pair_table(lines, results, original, condition, field):
    lines += [f"### {'Official' if field == 'success' else 'Object-only'} success", "",
              "| Controller | Original | Diagnostic | Difference | 95% paired CI |",
              "|---|---:|---:|---:|---:|"]
    for name in BLIND:
        a, b = original[name], results[condition, name]
        test = compare(b, a, field)
        lines.append(f"| {name} | {pct(average([r[field] for r in a]))} | {pct(average([r[field] for r in b]))} | "
                     f'{test["difference"] * 100:+.1f} pp | [{test["ci"][0] * 100:+.1f}, {test["ci"][1] * 100:+.1f}] pp |')
    lines.append("")


def plot(out, filename, draw, title):
    fig, ax = plt.subplots(figsize=(11, 5))
    draw(ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)


def main(root, out):
    source = root / "truly-heldout-eval"
    bank = read(source / "bank.json")
    original = {name: sorted(read(source / "results" / name / "measurements.json")["episodes"],
                             key=lambda r: r["episode"]) for name in BLIND}
    for name, rows in original.items():
        assert [(r["episode"], r["goal_row"]) for r in rows] == [(r["episode"], r["goal_row"]) for r in bank]
        original[name] = [decorate(row, base, 50, None) for row, base in zip(rows, bank)]
    results = {}
    for condition, names in (("visual", VISUAL), ("extended", BLIND), ("contact", BLIND)):
        for name in names:
            folder = out / "evaluations" / condition / name
            rows = [read(folder / f"episode-{index:03}.json") for index in range(100)]
            assert [(r["episode"], r["goal_row"]) for r in rows] == [(r["episode"], r["goal_row"]) for r in bank]
            results[condition, name] = rows
    data = {**{("original", name): rows for name, rows in original.items()}, **results}
    summary = {f"{c}/{n}": metrics(rows) for (c, n), rows in data.items()}
    tests = {f"{condition}/{name}": {field: compare(results[condition, name], original[name], field)
             for field in FIELDS} for condition in ("extended", "contact") for name in BLIND}
    tests.update({f"visual/{name}": {field: compare(results["visual", name], original[PAIR[name]], field)
                  for field in FIELDS} for name in VISUAL})
    tests["contact/best-of-K vs direct"] = {field: compare(results["contact", BLIND[5]], results["contact", BLIND[4]], field)
                                          for field in FIELDS}
    gains = {name: [int(new["success"]) - int(old["success"]) for new, old in
                    zip(results["extended", name], original[name])] for name in BLIND}
    for name in BLIND[4:]:
        tests[f"extended/{name} gain vs BC gain"] = {"success": compare(
            [{"difference": value} for value in gains[name]], [{"difference": value} for value in gains[BLIND[0]]],
            "difference")}
    cutoff = {}
    for name in BLIND:
        rows = results["extended", name]
        cutoff[name] = {field: {str(i): average([bool(r[field] and r[field] <= i) for r in rows])
                         for i in range(1, 101)} for field in ("first_success_action", "first_object_success_action")}
        summary[f"extended/{name}"]["prefix_verification"] = dict(Counter(
            "exact recorded actions and states" if r["prefix_match"].get("action_exact") and r["prefix_match"].get("state_exact")
            else "exact recorded error trace" if r["prefix_match"].get("recorded_trace_exact")
            else "different recorded prefix" for r in rows))
        summary[f"extended/{name}"]["max_recorded_prefix_delta"] = max(
            max(r["prefix_match"].get("max_state_delta", 0), r["prefix_match"].get("max_error_delta", 0)) for r in rows)
        summary[f"extended/{name}"]["first_success_after_50"] = {
            field: sum(bool(r[field] and r[field] > 50) for r in rows) for field in cutoff[name]}
    save_json(out / "statistics.json", {"summary": summary, "paired": tests, "cumulative": cutoff,
              "episode_wall_sum_seconds": sum(summary[f"{c}/{n}"]["episode_wall_sum_seconds"] for c,n in results)})

    fast = read(root / "teacher-qualification/measurements.json")["success_rate_percent"] / 100
    lewam = read(root / "pusht-lewam-curriculum/evaluations/teacher/qualification.json")["modalities"]["best_of_k"]["teacher"]
    lines = ["# Push-T independent-bank diagnostics", "",
             "The same 100 source episodes are paired throughout. Intervals are pointwise 95% paired percentile bootstrap "
             "intervals with 5,000 resamples. The inspected bank is for diagnostics.", "",
             "## A. Visual teacher performance", "",
             "| Teacher | Previous qualification | Independent official | Independent object-only | Blind counterpart official |",
             "|---|---:|---:|---:|---:|"]
    for name, qualification in zip(VISUAL, (fast, lewam)):
        s = summary[f"visual/{name}"]
        lines.append(f"| {name} | {pct(qualification)} | {pct(s['success'])} | {pct(s['object_only_success'])} | "
                     f"{pct(summary[f'original/{PAIR[name]}']['success'])} |")
    lines += ["", "## B. Action budget", "",
              "LeWAM retained the original goal offset and elapsed-action conditioning. After the offset expires it uses "
              "the native minimum of one latent step. Fast-LeWM and BC retain their planner and policy settings. "
              "Legacy Fast-LeWM and BC files store errors and overlap for the prefix check. LeWAM files also store actions and states. "
              "The comparison is a paired rerun wherever the recorded prefix differs. A matching error trace alone cannot verify action identity.", ""]
    for field in FIELDS:
        pair_table(lines, results, original, "extended", field)
    lines += ["| Controller | Prefix checks matching exactly | First official success after 50 | First object-only success after 50 |",
              "|---|---:|---:|---:|"]
    for name in BLIND:
        s = summary[f"extended/{name}"]
        exact = sum(n for label, n in s["prefix_verification"].items() if label.startswith("exact"))
        late = s["first_success_after_50"]
        lines.append(f"| {name} | {exact}/100 | {late['first_success_action']} | {late['first_object_success_action']} |")
    lines += ["", "| Controller | At 25 official / object | At 50 official / object | At 75 official / object | At 100 official / object |",
              "|---|---:|---:|---:|---:|"]
    for name in BLIND:
        rates = [f"{pct(cutoff[name]['first_success_action'][str(i)])} / {pct(cutoff[name]['first_object_success_action'][str(i)])}"
                 for i in (25, 50, 75, 100)]
        lines.append(f"| {name} | " + " | ".join(rates) + " |")
    lines += ["", "## C. Contact initialization", "",
              "Each contact episode used seven separate approach commands and eight authentic observations. "
              "Only the pusher approach location was selected, by an episode-specific RNG without goal direction. "
              "The maximum geometric overlap at contact was below the simulator solver tolerance. The bank records realized pose changes, "
              "impulses, contact locations and overlap audit results.", ""]
    for field in FIELDS:
        pair_table(lines, results, original, "contact", field)
    lines += ["## D. Contact diagnostics", "",
              "| Condition | Controller | No contact | First contact (actions) | Contact fraction | Mean losses | Mean recoveries |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key, s in summary.items():
        condition, name = key.split("/")
        first = s["time_to_first_contact"]["mean"]
        first = f"{first:.2f}" if first is not None else "—"
        lines.append(f"| {condition} | {name} | {pct(s['no_contact'])} | {first} | {pct(s['contact_fraction']['mean'])} | "
                     f"{s['contact_losses']['mean']:.2f} | {s['contacts_recovered']['mean']:.2f} |")
    lines += ["", "## Research questions", ""]
    for name in VISUAL:
        s = summary[f"visual/{name}"]
        ci = tests[f"visual/{name}"]["success"]["ci"]
        lines.append(f"- {name} solved {pct(s['success'])} of the independent bank. Its paired official advantage over the blind counterpart had a 95% interval of [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] pp.")
    for condition, label in (("extended", "Doubling the budget"), ("contact", "Providing initial contact")):
        supported = [name for name in BLIND if tests[f"{condition}/{name}"]["success"]["ci"][0] > 0]
        lines.append(f"- {label} produced positive official gains with intervals above zero for {', '.join(supported) or 'none of the seven controllers'}.")
    superior = [name for name in BLIND[4:] if tests[f"extended/{name} gain vs BC gain"]["success"]["ci"][0] > 0]
    lines.append(f"- LeWAM modes with official gains larger than BC and intervals above zero: {', '.join(superior) or 'none'}.")
    best = tests["contact/best-of-K vs direct"]["success"]
    lines.append(f"- With initial contact, best-of-K minus direct was {best['difference']*100:+.1f} pp "
                 f"with a 95% interval of [{best['ci'][0]*100:+.1f}, {best['ci'][1]*100:+.1f}] pp.")
    failure = Counter()
    for name in BLIND:
        failure.update(summary[f"contact/{name}"]["failures"])
    failure.pop("success", None)
    dominant, count = failure.most_common(1)[0] if failure else ("none", 0)
    lines.append(f"- The leading failure after initialization was **{dominant}** ({count} of 700 rollouts). "
                 "Loss and recovery rates in Table D help distinguish unsuccessful acquisition from failure after contact.")
    priority = ("contact acquisition" if dominant == "no-contact" else
                "contact maintenance and recovery" if dominant == "lost-object-success" else
                "manipulation after contact, including block position and orientation correction")
    lines.append(f"- Before further training, prioritize investigating **{priority}**. This priority is descriptive and does not establish causality.")
    lines += ["", "See [episode metrics and measured runtimes](statistics.json) for final errors, latency, timing, "
              "first successes, failure flags and all pairwise intervals.", ""]
    (out / "report.md").write_text("\n".join(lines))

    def teachers(ax):
        x = np.arange(len(VISUAL))
        ax.bar(x - .18, [summary[f"visual/{n}"]["success"] for n in VISUAL], .36, label="Visual teacher")
        ax.bar(x + .18, [summary[f"original/{PAIR[n]}"]["success"] for n in VISUAL], .36, label="Blind counterpart")
        ax.set_xticks(x, VISUAL)
        ax.legend()

    def cumulative(ax):
        for name, curves in cutoff.items():
            line, = ax.plot(range(1, 101), list(curves["first_success_action"].values()), label=name)
            ax.plot(range(1, 101), list(curves["first_object_success_action"].values()), "--", color=line.get_color())
        ax.axvline(50, color="black", linewidth=.7)
        ax.set_xlabel("Executed actions · solid official · dashed object-only")
        ax.legend(fontsize=8)

    def contact(ax):
        x = np.arange(len(BLIND))
        for i, condition in enumerate(("original", "contact")):
            ax.bar(x + (.35 * i - .175), [summary[f"{condition}/{n}"]["success"] for n in BLIND], .35, label=condition)
        ax.set_xticks(x, BLIND, rotation=25, ha="right")
        ax.legend()

    def failures(ax):
        conditions = ("original", "extended", "contact")
        pools = [Counter(r["failure_mode"] for name in BLIND for r in data[c, name]) for c in conditions]
        bottom = np.zeros(len(conditions))
        for failure in sorted(set().union(*pools)):
            values = np.array([pool[failure] / 700 for pool in pools])
            ax.bar(conditions, values, bottom=bottom, label=failure)
            bottom += values
        ax.legend(fontsize=8)

    for file, draw, title in (("teachers.png", teachers, "Official success on the independent bank"),
                              ("cumulative.png", cumulative, "Cumulative success"),
                              ("contact.png", contact, "Official success with contact initialization"),
                              ("failures.png", failures, "Outcome distributions across blind controllers")):
        plot(out, file, draw, title)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
