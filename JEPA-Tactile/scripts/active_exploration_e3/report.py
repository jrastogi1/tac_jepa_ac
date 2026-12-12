"""Publish E3 production results from locked evaluation and training artifacts."""
import json

import numpy as np

from estimator import ROOT, atomic, read


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p=ROOT/"production"
    done=read(p/"complete.json")
    if done["blocks"]!=16 or done["transitions"]!=10485760 or done["pilot"]:
        raise RuntimeError("The registered E3 production budget did not complete")
    final=read(p/"locked-final/metrics.json")
    if final["episodes"]!=512:
        raise RuntimeError("Incomplete locked evaluation")
    dev=[(int(x.parent.name.split("-")[-1]),read(x)) for x in sorted(p.glob("development-*/metrics.json"))]
    if [k for k,_ in dev]!=[1,2,4,8,12,16]:
        raise RuntimeError("Missing development bank")
    data=[json.loads(l) for l in (p/"ppo.jsonl").read_text().splitlines()]
    sup=[json.loads(l) for l in (p/"adaptation.jsonl").read_text().splitlines()]
    fig,ax=plt.subplots(3,3,figsize=(14,10),layout="constrained")
    horizons=final["horizons"]
    for axis,name,title,unit in zip(ax.flat,("initial_orientation","initial_position","geometric","accum"),
                                   ("Retrospective orientation","Retrospective position","Current orientation","Accumulated rotation"),
                                   ("Degrees","Meters","Degrees","Degrees")):
        values=[(int(k),v[name]["median"]) for k,v in horizons.items() if name in v]
        if values: axis.plot(*zip(*values),marker="o")
        axis.set(title=title,xlabel="Decision",ylabel=f"Median error ({unit})")
    x=[k for k,_ in dev]
    metrics=[r for _,r in dev]
    ax[1,1].plot(x,[r["retention"] for r in metrics],marker="o")
    ax[1,1].set(title="Development retention",xlabel="Block",ylabel="Fraction")
    ax[1,2].plot([r["transitions"] for r in data],[r["mean_reward"] for r in data])
    ax[1,2].set(title="Training information reward",xlabel="Simulator transitions")
    for name in sup[0]["loss"]:
        ax[2,0].plot([(r["block"]-1)*500+r["step"] for r in sup],[r["loss"][name] for r in sup],label=name,alpha=.75)
    ax[2,0].set(title="Supervised adaptation",xlabel="Update",yscale="log")
    ax[2,0].legend(fontsize="xx-small")
    gains=[(int(k),v["paired_initial_orientation_improvement"]) for k,v in horizons.items() if "paired_initial_orientation_improvement" in v]
    ax[2,1].plot(*zip(*gains),marker="o")
    ax[2,1].set(title="Paired initial orientation gain",xlabel="Decision",ylabel="Degrees")
    with np.load(p/"locked-final/trajectories.npz") as q:
        retained=q["alive"][-1]
        ax[2,2].plot(q["tactile_rms"][:,retained])
    ax[2,2].set(title="Tactile variation in retained examples",xlabel="Decision",ylabel="F6 RMS")
    for a in ax.flat:a.grid(alpha=.2)
    fig.savefig(ROOT/"curves.png",dpi=160)
    plt.close(fig)

    lines=["# E3 active tactile-proprioceptive state acquisition","",
           "The exploration actor and critic consume a frozen causal tactile estimator latent, measured hand state, "
           "previous executed action and elapsed time. Simulator state supervises the estimator and defines the "
           "telescoping information reward. The optimization alternates 20 on-policy updates with 500 supervised "
           "updates per block. The simulator resets the recurrent trajectories at each rollout and after estimator changes.","",
           "![E3 training and held-out evaluation curves](curves.png)","",
           "## Locked bank","",
           f"Deterministic evaluation completed {final['episodes']} episodes with {final['retention']:.1%} retention, "
           f"{final['drop']:.1%} drop, {final['excursion']:.1%} excursion and mean return {final['mean_reward']:.3f}. "
           "Horizon rows report eligible episodes that survived to that decision. The paired improvement at each "
           "horizon uses its eligible episodes' own initial predictions.","",
           "| Decision | Eligible | Initial orientation median | Initial position median | Current orientation median | Accumulated median | Paired initial orientation gain |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in horizons.items():
        if not r["eligible"]:
            lines.append(f"| {k} | 0 | — | — | — | — | — |")
            continue
        lines.append(f"| {k} | {r['eligible']} | {r['initial_orientation']['median']:.2f}° | {100*r['initial_position']['median']:.2f} cm | "
                     f"{r['geometric']['median']:.2f}° | {r['accum']['median']:.2f}° | "
                     f"{r['paired_initial_orientation_improvement']:.2f}° |")
    lines+=["","## Dependence on tactile input","",
            "| Condition | Retention | Mean return | Final initial orientation median |",
            "|---|---:|---:|---:|"]
    for treatment in ("final","tactile-zero","tactile-shuffle","stochastic"):
        r=read(p/f"locked-{treatment}/metrics.json")
        median=r["horizons"]["128"].get("initial_orientation",{}).get("median")
        value=f"{median:.2f}°" if median is not None else "—"
        lines.append(f"| {treatment} | {r['retention']:.1%} | {r['mean_reward']:.3f} | {value} |")
    lines+=["","The ablations reuse the same learned policy on the same reset bank. The actor sees a latent formed "
            "with the altered tactile input, so both state estimation and behavior can change. The saved initial and "
            "final pose spreads, per-episode returns and synchronized traces support checks for canonicalization "
            "and survival bias. The earliest and latest horizon differences describe information acquired within "
            "each eligible trajectory. These results concern state acquisition in simulation.","",
            "[Training and locked metrics](production/) · [Numerical tests](numerical-tests.json) · [Job ledger](jobs.json)",""]
    pending=ROOT/"report.pending"
    pending.write_text("\n".join(lines))
    pending.replace(ROOT/"report.md")
    atomic(ROOT/"complete.json",dict(reported=True,episodes=final["episodes"],transitions=done["transitions"]))


if __name__=="__main__": main()
