"""Summarize the completed stages and emit plots backed by recorded data."""
import json
import re

from .offline import atomic, read


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plots = root / "figures"
    plots.mkdir(exist_ok=True)

    def curves(name, x, series, xlabel, ylabel):
        if not series or not len(x):
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        for key, vals in series.items():
            ax.plot(x, vals, marker=".", label=key)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
        if len(series) > 1:
            ax.legend()
        fig.tight_layout()
        fig.savefig(plots / f"{name}.png", dpi=150)
        plt.close(fig)
        atomic(plots / f"{name}.json", dict(x=list(x), values={k: list(v) for k,v in series.items()}))

    training = jsonl(root / "pretraining" / "loss.jsonl")
    if training:
        unique = {r["update"]: r for r in training}
        keys = sorted(unique)
        curves("offline-losses", keys, {k: [unique[i][k] for i in keys]
                                      for k in ("total", "physical", "dynamics", "sigreg")}, "Update", "Loss")
        history = sorted((root / "pretraining").glob("validation-[0-9][0-9][0-9][0-9][0-9].json"))
        indices = [int(re.search(r"(\d+)$", p.stem)[1]) for p in history]
        curves("offline-rotation", indices, {k:[read(p)["physical"][k]["mean"] for p in history]
               for k in ("accum", "increment", "geometric")}, "Update", "Mean error (degrees)")
    n = []
    evaluations = []
    states = []
    masks = []
    schedule = read(root / "resolved.json")["mask_schedule"]
    curves("scheduled-masks", list(range(1, 26)),
           {k: [s[i] for s in schedule] for i,k in enumerate(("Blind episodes", "Spatial coverage", "Temporal coverage"))},
           "Block", "Fraction")
    for d in sorted(root.glob("block-*")):
        status = d / "complete.json"
        if status.exists():
            n.append(read(status)["block"])
            evaluations.append(read(d / "development.json"))
            states.append(read(d / "state-dynamics.json"))
            ppo = jsonl(d / "ppo.jsonl")
            masks.append(ppo[-1])
    curves("development-success", n, {k: [e[k]["all"]["success"]["rate"] for e in evaluations]
                                    for k in ("full", "scheduled", "blind")}, "Block", "Success")
    curves("blind-retention", n, {"Retained": [e["blind"]["all"]["retention"]["rate"] for e in evaluations]},
           "Block", "Retention")
    curves("blind-terminal-error", n, {"Terminal error": [e["blind"]["all"]["median_error"] for e in evaluations]},
           "Block", "Median geodesic error (degrees)")
    curves("realized-masks", n, {"Pixel availability": [e["visible_fraction"] for e in masks],
                                "Blind episodes": [e["blind_episode_fraction"] for e in masks]}, "Block", "Fraction")
    curves("latent-rank", n, {"Effective rank": [e["latent"]["effective_rank"] for e in states]}, "Block", "Rank")
    aligned = [(i, e["physical"]["alignment"]["mean"]) for i,e in zip(n,states) if "alignment" in e["physical"]]
    if aligned:
        curves("latent-alignment", [i for i,_ in aligned], {"Alignment MSE": [e for _,e in aligned]}, "Block", "MSE")
    replay = []
    for i in n:
        loss = jsonl(root / f"block-{i:02}" / "adaptation" / "loss.jsonl")
        counts = loss[-1].get("replay_draws", {})
        total = max(1, sum(counts.values()))
        replay.append([counts.get(str(key), 0)/total for key in range(3)])
    curves("replay-source-distribution", n, {f"Configured pool {key+1}": [r[key] for r in replay]
           for key in range(3)}, "Block", "Fraction of sampled episodes")
    teacher = [(i,e) for i,e in zip(n,states) if "teacher_accum" in e["physical"]]
    if teacher:
        curves("frozen-target-accuracy", [i for i,_ in teacher],
               {label: [e["physical"][key]["mean"] for _,e in teacher]
                for key,label in (("accum","Online"),("teacher_accum","Target"))}, "Block", "Mean geodesic error (degrees)")
    if states:
        last = states[-1]
        horizons = [1, 4, 8, 16, 32]
        if all(f"open_{h}" in last["dynamics"] for h in horizons):
            curves("open-loop-dynamics", horizons, {"Prediction MSE": [last["dynamics"][f"open_{h}"]["mean"] for h in horizons]},
                   "Decisions ahead", "Latent MSE")
        t = sorted(int(key) for key in last["accumulated_by_decision"] if key != "final")
        curves("rotation-versus-time", t, {"Accumulated": [last["accumulated_by_decision"][str(i)]["mean"] for i in t]},
               "Decision", "Mean geodesic error (degrees)")
        curves("rotation-versus-availability", [m["visible_fraction"] for m in masks],
               {"Accumulated": [s["physical"]["accum"]["mean"] for s in states]}, "Pixel availability", "Mean error (degrees)")
        motion = last["incremental_by_motion"]
        bins = sorted(int(key) for key in motion)
        curves("incremental-by-motion", bins, {k: [motion[str(i)][k] for i in bins]
               for k in ("zero_mean", "predicted_mean")}, "Motion bin", "Mean error (degrees)")
    lines = ["# PM-LeWM experimental report", "", f"Completed production blocks {len(n)} of 25.", ""]
    gate = root / "qualification.json"
    if gate.exists():
        result = read(gate)
        lines.extend([f"Full-vision qualification {'passed' if result['qualified'] else 'failed'}.", ""])
        for k,v in result["criteria"].items():
            lines.append(f"- {k.replace('_',' ')} {'passed' if v else 'failed'}")
        lines.append("")
    off = root / "pretraining" / "test-diagnostics.json"
    if off.exists():
        result = read(off)
        means = result["dynamics"]
        horizons = [1, 4, 8, 16, 32]
        curves("offline-open-loop", horizons,
               {"Prediction MSE": [means[f"open_{h}"]["mean"] for h in horizons]},
               "Decisions ahead", "Latent MSE")
        lines.extend([f"Historical held-out accumulated rotation mean error was {result['physical']['accum']['mean']:.2f}°.",
                      f"One-step latent MSE was {means['true']['mean']:.5g} with true actions, "
                      f"{means['shuffled']['mean']:.5g} with shuffled actions and {means['persistence']['mean']:.5g} with persistence.",
                      ""])
    if evaluations:
        lines.extend(["| Block | Full success | Scheduled success | Blind success | Blind retention | Blind median error |",
                      "|---|---:|---:|---:|---:|---:|"])
        for i, e in zip(n, evaluations):
            b = e["blind"]["all"]
            success = [e[k]["all"]["success"]["rate"] for k in ("full", "scheduled", "blind")]
            lines.append(f"| {i} | {success[0]:.1%} | {success[1]:.1%} | {success[2]:.1%} | "
                         f"{b['retention']['rate']:.1%} | {b['median_error']:.2f}° |")
        lines.append("")
    final = root / "locked" / "summary.json"
    if final.exists():
        from scipy.stats import beta
        result = read(final)
        world_y = result["world_y"]
        angles = sorted(float(x) for x in world_y)
        series = [world_y[str(x)] for x in angles]
        lower = [0. if not v["success"]["rate"] else float(beta.ppf(.05/len(angles),
                 round(v["n"]*v["success"]["rate"]), v["n"]-round(v["n"]*v["success"]["rate"])+1))
                 for v in series]
        curves("locked-world-y-success", angles, {"Success": [v["success"]["rate"] for v in series],
               "Simultaneous lower bound": lower}, "Requested angle (degrees)", "Success")
        curves("locked-world-y-error", angles, {"Median error": [v["median_error"] for v in series]},
               "Requested angle (degrees)", "Geodesic error (degrees)")
        lines.extend([f"Locked mean world-Y success was {result['mean_world_y']:.1%}. The lowest per-angle "
                      f"rate occurred at {float(result['worst_world_y']):.0f}°. The minimum simultaneous "
                      f"one-sided 95% lower bound was {min(lower):.1%}.", "",
                      f"Arbitrary-axis mixed success was {result['groups']['mixed']['success']['rate']:.1%}. "
                      f"Exact half-turn success was {result['groups']['half-turn']['success']['rate']:.1%}.", ""])
        reliance = {k: read(root / f"tactile-{k}" / "summary.json")["all"]
                    for k in ("intact", "zero", "mean", "hold")}
        atomic(plots / "tactile-reliance.json", reliance)
        lines.extend([f"Tactile intervention terminal success on matched goals was "
                      + ", ".join(f"{k} {v['success']['rate']:.1%}" for k,v in reliance.items()) + ".", ""])
    lines.extend(["Evaluation summaries, episode rows, policy traces and training logs accompany this report.",
                  "The experiment trained one progressive-masking policy without a matched curriculum control."])
    pending = root / "report.pending"
    pending.write_text("\n".join(lines)+"\n")
    pending.replace(root / "report.md")
