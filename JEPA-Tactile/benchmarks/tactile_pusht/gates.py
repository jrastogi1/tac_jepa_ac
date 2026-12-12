"""Evaluate each measured qualification criterion before advancing the pilot."""

import argparse
import json
import math
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def success(path, minimum_count):
    result = load(path)
    episodes = result["episodes"]
    if len(episodes) < minimum_count:
        raise ValueError(f"Expected at least {minimum_count} rollouts in {path}")
    fraction = sum(episode["success"] for episode in episodes) / len(episodes)
    if not math.isclose(fraction, result["success_rate_percent"] / 100):
        raise ValueError(f"Inconsistent success rates in {path}")
    return fraction


def paired_ids(run):
    return [tuple(row.get(key) for key in ("episode", "start_step", "goal_row"))
            for row in run["episodes"]]


def qualify(config, baseline, instrumented=None, teacher=None, diagnostics=None):
    settings = config["evaluation"]
    count = settings["validation_episodes"]
    rate = success(baseline, count)
    if rate < settings["baseline_min_success"]:
        raise ValueError(f"Gate A failed: official success {rate:.1%}")
    result = {"baseline_success": rate, "gate_a": True}
    if instrumented:
        original = load(baseline)
        touch = load(instrumented)
        if paired_ids(original) != paired_ids(touch):
            raise ValueError("Official and instrumented baseline must share evaluation rows")
        exact = sum(left["trace"] == right["trace"]
                    for left, right in zip(original["episodes"], touch["episodes"]))
        instrumented_rate = success(instrumented, count)
        if instrumented_rate < rate - settings["teacher_max_drop"]:
            raise ValueError(f"Gate B failed: instrumented success {instrumented_rate:.1%}")
        result.update(gate_b=True, instrumented_success=instrumented_rate,
                      identical_closed_loop_traces=exact, compared_traces=len(original["episodes"]))
    if teacher:
        reference = load(instrumented)
        candidate = load(teacher)
        if paired_ids(reference) != paired_ids(candidate):
            raise ValueError("Teacher and reference must use the same validation bank")
        teacher_rate = success(teacher, count)
        if teacher_rate < result["instrumented_success"] - settings["teacher_max_drop"]:
            raise ValueError(f"Gate E failed: teacher success {teacher_rate:.1%}")
        if diagnostics is None:
            raise ValueError("Teacher qualification requires a latent and modality utilization report")
        report = load(diagnostics)
        if report["latent"]["effective_rank"] < 2:
            raise ValueError("Gate E failed: effective latent rank is below 2")
        changes = report["horizon_mse"]
        if any(changes[name][0] <= 1e-8 for name in ("tactile_shuffled", "proprio_shuffled")):
            raise ValueError("Gate E failed: sensory shuffling produced negligible latent changes")
        result.update(gate_e=True, teacher_success=teacher_rate)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--instrumented", type=Path)
    cli.add_argument("--teacher", type=Path)
    cli.add_argument("--diagnostics", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.teacher and not args.instrumented:
        cli.error("--teacher requires --instrumented")
    report = qualify(load(args.config), args.baseline, args.instrumented, args.teacher, args.diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".part")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.output)
    print(report)
