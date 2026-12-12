"""Report and validate two-GPU abrupt LeWAM results."""
from scripts.final_multiseed.report import METRICS, save_csv, stats, summarize
from scripts.final_multiseed.workflow import SEEDS, write

from .run import BANKS, MODES, read


def report(root, output):
    rows, aggregate, collection = [], [], []
    for seed in SEEDS:
        folder = output / f"seed-{seed}"
        episodes = [row for number in range(1, 7)
                    for row in read(folder / f"dataset/stage-{number}/manifest.json")["episodes"]]
        counts = {key: sum(row[key] for row in episodes)
                  for key in ("interactions", "queries", "expert_simulator_actions")}
        if len(episodes) != 300 or tuple(counts.values()) != (15000, 3000, 30000):
            raise ValueError(f"Collection budget mismatch for seed {seed}: {counts}")
        collection.append({"seed": seed, "episodes": len(episodes), **counts})
        for bank, (name, _) in BANKS.items():
            expected = read(root / name / "bank.json")
            for mode in MODES:
                path = folder / f"evaluations/{bank}/{mode}-e5"
                records = [read(path / f"episode-{row['episode']:03}.json") for row in expected]
                if len(records) != 100 or any(any(row[k] != spec[k] for k in ("episode", "initial_row", "goal_row"))
                                               for row, spec in zip(records, expected)):
                    raise ValueError(f"Incorrect evaluation bank coverage in {path}")
                rows.append({"seed": seed, "bank": bank, "mode": mode, **summarize(records)})
    config = read(output / "seed-42/resolved.json")
    adapted = bool(config["multimodal_student_adaptation_updates"])
    treatment = ("Each seed reused its 2,000-update sensory integration checkpoint followed by "
                 "its 3,000-update multimodal adaptation checkpoint. Abrupt masking removed current-state "
                 "vision at the start of the 12,000-update student stage."
                 if adapted else
                 "Each seed used its existing 2,000-update sensory integration checkpoint and then trained "
                 "a new student for 15,000 fully blind updates. The frozen teacher's 3,000 adaptation "
                 "updates are separate from student training.")
    text = ["# Abrupt LeWAM with DAgger", "", treatment,
            "The frozen multimodal teacher supplies visual expert corrections and latent targets. "
            "The student retains goal conditioning.",
            "", "Best-of-K is the primary inference mode. The regular bank contains held-out perturbations "
            "of expert routes. The OOD bank contains independently randomized episodes. Each used the same 50-action budget.",
            "", "| Bank | Mode | Metric | Seed 42 | Seed 123 | Seed 456 | Mean ± sample SD |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for bank in BANKS:
        for mode in ("best_of_k", "direct", "grad"):
            for metric in METRICS:
                values = [row[metric] for row in rows if row["bank"] == bank and row["mode"] == mode]
                summary = stats(values)
                aggregate.append({"bank": bank, "mode": mode, "metric": metric, **summary})
                cells = " | ".join(f"{100 * value:.1f}%" for value in values)
                text.append(f"| {bank} | {mode} | {metric} | {cells} | "
                            f"{100 * summary['mean']:.1f}% ± {100 * summary['sd']:.1f} pp |")
    text.extend(["", "Every seed completed 300 training rollouts, 15,000 learner actions, and "
                 "3,000 expert queries. The workflow also collected a separate 20-rollout validation set per seed.",
                 "", "[Evaluation diagnostics](seed_results.csv) · [Full numerical results](results.json)"])
    (output / "results.md").write_text("\n".join(text) + "\n")
    save_csv(output / "seed_results.csv", rows)
    write(output / "results.json", {"individual": rows, "aggregate": aggregate, "collection": collection})
