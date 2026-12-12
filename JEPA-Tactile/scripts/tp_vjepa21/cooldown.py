"""Evaluate the prespecified development-only gate and conditionally cool down."""
import argparse
from pathlib import Path
from statistics import mean

from .dataset import publish, read
from .evaluate import SEEDS, main as evaluate
from .train import main as train


def development(out, step):
    estimates = [read(out / "probes" / f"ema-{step:05}" / f"attention-{seed}.json")["results"]["validation"]
                 for seed in SEEDS]
    return dict(
        geometry=mean(x["all"]["geometry"]["median"] for x in estimates),
        active_motion=mean(x["active_motion"]["relative_8"]["median"] for x in estimates),
        identity=mean(x["active_motion"]["identity_relative_8"]["median"] for x in estimates),
    )


def decide(out):
    initial, final = (development(out, step) for step in (0, 5000))
    diagnostics = read(out / "training" / "diagnostic-05000.json")
    comparisons = diagnostics["comparisons"]
    spectral = diagnostics["spectra"]["ema"]
    temporal_gap = mean(comparisons[family]["wrong_time_8_decisions"] - comparisons[family]["matched"]
                        for family in ("small", "large"))
    temporal_rank = mean(spectral[f"{modality}/within_episode_time"][-1]["effective_rank"]
                         for modality in ("tactile", "proprio"))
    criteria = dict(geometric_improvement=final["geometry"] < initial["geometry"],
                    motion_improvement=final["active_motion"] < initial["active_motion"],
                    beats_identity=final["active_motion"] < final["identity"],
                    temporal_discrimination=temporal_gap > 0 and temporal_rank > 1)
    decision = dict(run=all(criteria.values()), criteria=criteria, initial=initial, final=final,
                    temporal_gap=temporal_gap, temporal_rank=temporal_rank)
    publish(out / "cooldown-decision.json", decision)
    return decision


def main(out):
    decision = decide(out)
    print(decision, flush=True)
    if decision["run"]:
        if not (out / "training" / "cooldown-complete.json").exists():
            train(argparse.Namespace(output=out, phase="cooldown", device="cuda"))
        for history in (32, 64):
            evaluate(argparse.Namespace(output=out, model="ema", step=6000, history=history,
                                        updates=2000, smoke=False, device="cuda"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
