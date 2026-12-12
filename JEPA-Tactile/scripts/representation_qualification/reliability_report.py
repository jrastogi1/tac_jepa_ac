"""Summarize fixed and validation-selected readout fits."""
import statistics

from scripts.progressive_masking_lewm.offline import read
from .reliability import SEEDS


def summarize(root):
    lines=["", "## Probe reliability and generalization", "",
           "The reliability sweep uses frozen S0 and J1 encoders at 2,000 and 5,000 updates. Fit sets are nested and "
           "balanced across the four cohorts. It uses 32 independent validation episodes and a separate 32-episode final bank. "
           "The fixed-budget series continues through 2,000 updates. The early-stopped result restores the checkpoint "
           "with the lowest sum of normalized validation losses among checkpoints saved every 100 updates.",
           "", "| Arm | Encoder update | Mask | Probe episodes | Best fit update | Final geometry at 200 → 2,000 fit updates | "
           "Final geometry at selected fit | Native geometry | Selected absolute-derived geometry |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    variability=[]
    mechanisms=[]
    curves={}
    for arm in ("S0","J1"):
        for step in (2000,5000):
            for q in (0,4):
                folder=root/"reliability"/arm/f"{step}-{q}"
                nat=read(folder/"native.json")["final"]["all"]
                for count in (48,128,256):
                    run=read(folder/f"fit-{count}-{SEEDS[0]}.json")
                    curves[arm,step,q,count]=run["history"]
                    early=run["early_selected"]
                    def geom(d): return d["final"]["all"]["geometry"]["median"]
                    lines.append(f"| {arm} | {step:,} | {q*25}% | {count} | {early['step']:,} | "
                                 f"{geom(run['fixed']['200']):.2f}° → {geom(run['fixed']['2000']):.2f}° | "
                                 f"{geom(early):.2f}° | {nat['geometry']['median']:.2f}° | "
                                 f"{early['final']['all']['geometry_from_absolute']['median']:.2f}° |")
                    if count==128:
                        vals=[geom(read(folder/f"fit-128-{s}.json")["early_selected"]) for s in SEEDS]
                        variability.append(f"| {arm} | {step:,} | {q*25}% | {statistics.mean(vals):.2f}° | {statistics.stdev(vals):.2f}° |")
                short=read(folder/f"fit-48-{SEEDS[0]}.json")
                long=read(folder/f"fit-256-{SEEDS[0]}.json")
                opt=geom(short["fixed"]["2000"])-geom(short["fixed"]["200"])
                data=geom(long["early_selected"])-geom(short["early_selected"])
                val=long["early_selected"]["validation"]["geometry"]
                train=next(r["training"]["geometry"] for r in long["history"] if r["step"]==long["early_selected"]["step"])
                mechanisms.append(f"| {arm} | {step:,} | {q*25}% | {opt:+.2f}° | {data:+.2f}° | {train:.4f} | {val:.4f} |")
    lines.extend(["","Three probe seeds were used for each 128-episode condition. These are readout-level differences for fixed encoders.",
                  "", "| Arm | Encoder update | Mask | Mean selected geometry | Sample SD |",
                  "|---|---:|---:|---:|---:|",*variability,
                  "", "The fit-budget comparison holds the training data fixed. The data-size comparison uses validation-selected "
                  "fits. The loss-gap columns compare the same symmetry-aware chordal geometry objective on training and validation.",
                  "", "| Arm | Encoder update | Mask | Longer fit delta | More episodes delta | Training geometry loss | Validation geometry loss |",
                  "|---|---:|---:|---:|---:|---:|---:|",*mechanisms,""])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for ax,(a,s,q) in zip(axes.flat,((a,s,q) for a in ("S0","J1") for s in (2000,5000) for q in (0,4))):
        for n in (48,128,256):
            data=curves[a,s,q,n]
            x=[v["step"] for v in data]
            l=ax.plot(x,[sum(v["validation"].values()) for v in data],label=f"{n} episodes")[0]
            ax.plot(x,[sum(v["training"].values()) for v in data],ls=":",color=l.get_color(),alpha=.6)
        ax.set(title=f"{a} · {s:,} · {q*25}%",xlabel="Probe update",ylabel="Summed normalized loss")
        ax.grid(alpha=.2)
    axes.flat[0].legend()
    fig.savefig(root/"probe-reliability.png",dpi=150)
    plt.close(fig)
    lines.extend(["Dotted curves show training loss. Solid curves show independent validation loss.",
                  "", "[Probe convergence curves](probe-reliability.png) · [S0 reliability configuration](reliability/S0/config.json) · [J1 reliability configuration](reliability/J1/config.json)", ""])
    return lines
