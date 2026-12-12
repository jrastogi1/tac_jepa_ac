"""Compare matched frozen probes and produce research artifacts."""
import json
from pathlib import Path
import sys

from scripts.progressive_masking_lewm.offline import atomic, read

ARMS=("S0","J0","J1")
STEPS=(0,500,1000,2000,3000,4000,5000)
LEVELS=("0","0.25","0.5","0.75","1")


def compare(root,early=False):
    steps=(0,500,1000,2000) if early else STEPS
    samples={a:{s:read(root/a/f"probes-{s:05}.json") for s in steps} for a in ARMS}
    if any(v.get("mask_protocol")!="integer-quarters-v2" or len(v["conditions"])!=5
           for series in samples.values() for v in series.values()):
        print("Legacy or incomplete probes are invalid for the comparative report.")
        return
    train={a:[json.loads(x) for x in (root/a/"train.jsonl").read_text().splitlines()] for a in ARMS}
    table=["| Arm | Mask | Absolute median ° | Geometry median ° | Accumulated median / P90 ° | Incremental median ° | Position RMSE mm | Context rank |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    last=steps[-1]

    def block(a,step,level):
        return samples[a][step]["conditions"][level]["context"]

    def metric(a,step,level,key="accumulated"):
        return block(a,step,level)["mlp"]["all"][key]["median"]

    for a in ARMS:
        for l in LEVELS:
            g=block(a,last,l)
            m=g["mlp"]["all"]
            table.append(f"| {a} | {float(l):.0%} | {m['absolute']['median']:.2f} | {m['geometry']['median']:.2f} | "
                         f"{m['accumulated']['median']:.2f} / {m['accumulated']['p90']:.2f} | "
                         f"{m['incremental']['median']:.2f} | {m['position']['rmse']:.2f} | {g['diagnostics']['rank']:.1f} |")
    lines=["# Multimodal JEPA representation qualification","",
           f"Matched frozen probe results through optimizer update {last:,}. S0 uses supervised optimization. "
           "J0 uses JEPA-only optimization following supervised visual initialization. J1 combines clean physical "
           "supervision with masked cross-modal JEPA. Each arm uses the same initialized causal encoder, training sample "
           "stream and optimizer budget. A fully blind trajectory has no visual history from reset.","",
           "The AP-JEPA teacher serves only as an evaluation reference on the same 32 recorded held-out episodes. "
           "The 320 inspected E3 replay archives lack synchronized RGB. The matched training stream therefore uses "
           "Stage 1 and action-diverse replay, including Stage 1 exploration. The earlier T2 result averaged 57.70° "
           "of accumulated error on a different 208-episode bank with a different architecture and longer budget. "
           "That result provides historical context for the masking experiment.","",
           "## Frozen MLP readouts","",*table,"",
           "The probe JSON files also contain linear readouts, every evaluation horizon, contact transitions, individual cohorts, "
           "velocity readouts, coordinate variances and the matched AP-JEPA reference. Color-face orientation under blind input "
           "is diagnostic. Symmetry-invariant geometry and explicit reset-relative rotation are the blind comparison metrics.",""]
    best_clean=min(ARMS,key=lambda a:metric(a,last,"0"))
    best_blind=min(ARMS,key=lambda a:metric(a,last,"1"))
    best_geometry=min(ARMS,key=lambda a:metric(a,last,"1","geometry"))
    identity=block(best_blind,last,"1")["mlp"]["all"]["identity_accumulated"]["median"]
    ap=samples["S0"][last]["ap_teacher_same_episodes"]["accumulated"]
    blind=metric(best_blind,last,"1")
    delta={a:metric(a,last,"1")-metric(a,last,"0") for a in ARMS}
    baseline_text = (f"Its blind median is {blind:.2f}° against {identity:.2f}° for identity on the same episodes. "
                     f"The frozen AP-JEPA reference scored {ap['median']:.2f}° median and {ap['p90']:.2f}° P90 with full vision.")
    lines.extend(["## Comparative findings","",
                  f"S0's clean accumulated median changed from {metric('S0',0,'0'):.2f}° to {metric('S0',last,'0'):.2f}°. "
                  f"J0 changed from {metric('J0',0,'0'):.2f}° to {metric('J0',last,'0'):.2f}°. "
                  f"J1 changed from {metric('J1',0,'0'):.2f}° to {metric('J1',last,'0'):.2f}°.",
                  "",
                  f"{best_clean} had the lowest clean accumulated median. {best_blind} had the lowest blind accumulated median. "
                  f"{best_geometry} had the lowest blind geometric median. {baseline_text}","",
                  "From clean input to blind input, accumulated median changed by "
                  + ", ".join(f"{delta[a]:+.2f}° for {a}" for a in ARMS) + ".","",
                  "| Arm | Blind matched L1 | Blind shuffled L1 | Blind EMA rank | Blind predicted rank |",
                  "|---|---:|---:|---:|---:|"])
    for a in ("J0","J1"):
        groups=samples[a][last]["conditions"]["1"]
        p=groups["predicted"]
        lines.append(f"| {a} | {p['matched']:.4f} | {p['shuffled']:.4f} | "
                     f"{groups['ema']['diagnostics']['rank']:.1f} | {p['diagnostics']['rank']:.1f} |")
    ratios=[v["weighted_jepa_gradient"]/max(v["physical_gradient"],1e-12) for v in train["J1"] if "weighted_jepa_gradient" in v]
    lines.extend(["",f"The maximum logged J1 weighted JEPA-to-physical gradient ratio on the shared GRU and projection was {max(ratios):.3f}.",""])
    if not early:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
        for a in ARMS:
            axes[0,0].plot(steps,[metric(a,s,"0") for s in steps],label=a)
            axes[0,1].plot(steps,[metric(a,s,"1") for s in steps],label=a)
            axes[1,0].plot([float(x)*100 for x in LEVELS],[metric(a,last,l) for l in LEVELS],label=a)
            axes[1,1].plot(steps,[block(a,s,"1")["diagnostics"]["rank"] for s in steps],label=a)
        for ax,title,x,y in zip(axes.flat,("Clean tracking","Blind tracking","Masking robustness","Blind latent rank"),
                                ("Update","Update","Visual mask (%)","Update"),("Accumulated median (°)",)*3+("Effective rank",)):
            ax.set(title=title,xlabel=x,ylabel=y)
            ax.legend()
        fig.savefig(root/"comparison.png",dpi=150)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
        physical=("absolute","geometry","position","incremental")
        for a in ARMS:
            history=train[a]
            if a!="J0":
                axes[0,0].plot([d["step"] for d in history],[sum(d[k] for k in physical) for d in history],label=a,alpha=.8)
                val=[]
                for f in sorted((root/a).glob("validation-*.json")):
                    d=read(f)["native_heads"]["all"]["accumulated"]
                    val.append((int(f.stem.split("-")[1]),d["median"]))
                axes[0,1].plot(*zip(*val),label=a)
            if a!="S0":
                axes[1,0].plot([d["step"] for d in history],[d["jepa"] for d in history],label=a,alpha=.8)
        g=[d for d in train["J1"] if "weighted_jepa_gradient" in d]
        for key,label in (("weighted_jepa_gradient","Weighted JEPA"),("physical_gradient","Physical")):
            axes[1,1].plot([d["step"] for d in g],[d[key] for d in g],label=label)
        for ax,title,y in zip(axes.flat,("Physical training","Native-head validation","JEPA training","J1 shared gradients"),
                              ("Sum of physical losses","Accumulated median (°)","Normalized L1","Gradient norm")):
            ax.set(title=title,xlabel="Update",ylabel=y)
            ax.legend()
        fig.savefig(root/"training-curves.png",dpi=150)
        plt.close(fig)
        lines.extend(["[Comparison curves](comparison.png) · [Training and validation curves](training-curves.png) · [GPU ledger](ledger.json)",""])
        jobs={a:{"production":read(root/a/"config.json"),"integration":read(root/"integration"/a/"config.json"),
                 "runtime":read(root/a/"complete.json")} for a in ARMS}
        atomic(root/"ledger.json",jobs)
    path=root/("early-assessment.md" if early else "report.md")
    temp=path.with_suffix(".pending")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(path)


if __name__=="__main__":
    root=Path(sys.argv[1])
    if (root/"corrected-required.json").exists() and "--early" not in sys.argv:
        print("The legacy production dependency is superseded by the corrected diagnostic report.")
    else:
        compare(root,"--early" in sys.argv)
