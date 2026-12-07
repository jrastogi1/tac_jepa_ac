"""Publish frozen transfer outcomes, trajectory plots, and estimation diagnostics."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from run import ARMS,HORIZONS,G0,metrics,read,atomic

LABELS=dict(O="Oracle",R="Rotation substitution",F="Full substitution",H="Hold + full substitution")
COLORS=dict(O="#16669b",R="#a95525",F="#078473",H="#84478e")
EST=("initial_orientation","initial_position","geometric","position","accum","increment","angular","linear")


def traces(directory):
    for p in sorted(directory.glob("batch-*.json")):
        rows=read(p)
        with np.load(p.with_suffix(".npz")) as z:
            yield rows,{k:z[k] for k in z.files}


def diagnostic(directory):
    samples=defaultdict(lambda:defaultdict(list))
    motion=defaultdict(list)
    series={k:[[] for _ in range(601)] for k in ("accum","initial_orientation","geometric","goal")}
    motion_angle=defaultdict(list)
    handoff=[]
    for rows,d in traces(directory):
        for i,row in enumerate(rows):
            n=row["ticks"]
            handoff.append(dict(handoff_accum_error=row["handoff_accum_error"],terminal=row["terminal"],
                                final_goal_error=row["final_error"]))
            for t in HORIZONS:
                if t>n: continue
                for k in EST: samples[str(t)][k].append(float(d[k][t,i]))
            for k in EST: samples["final"][k].append(float(d[k][n,i]))
            for k,outer in series.items():
                for t,x in enumerate(d[k][:n+1,i]): outer[t].append(float(x))
            real=d["true_motion"][1:n+1,i].astype(float)
            for low,hi in ((0,.25),(.25,.5),(.5,1),(1,2),(2,181)):
                include=(real>=low)&(real<hi)
                motion[f"{low:g}-{hi:g}"].extend(d["increment"][1:n+1,i][include].astype(float).tolist())
                motion_angle[f"{low:g}-{hi:g}"].extend(real[include].tolist())
            for k in (4,8,16):
                for c in ("relative","relative_zero"):
                    key=f"{c}_{k}"
                    if key in d: motion[key].extend(d[key][:max(0,n+1-k),i].astype(float).tolist())
            if "contact_change" in d:
                change=d["contact_change"][1:n+1,i]
                motion["accum_contact_change"].extend(d["accum"][1:n+1,i][change].astype(float).tolist())
                motion["accum_contact_unchanged"].extend(d["accum"][1:n+1,i][~change].astype(float).tolist())
    return dict(horizon={t:{k:metrics(np.asarray(x)) for k,x in v.items()} for t,v in samples.items()},
        series={k:[float(np.median(x)) if x else None for x in values] for k,values in series.items()},
        motion={k:metrics(np.asarray(v)) for k,v in motion.items()},
        true_motion= {k:metrics(np.asarray(v)) for k,v in motion_angle.items()},handoff=handoff)


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=root/"figures";dest.mkdir(exist_ok=True)
    sets={part:{arm:read(root/part/arm/"summary.json") for arm in ARMS}
          for part in ("pilot","development","locked")}
    diagnostics={part:{arm:diagnostic(root/part/arm) for arm in ARMS}
                 for part in ("pilot","development","locked")}
    if (root/"pilot-128").exists():
        diagnostics["pilot-128"]={arm:diagnostic(root/"pilot-128"/arm) for arm in ARMS}
    atomic(root/"estimation-diagnostics.json",diagnostics)
    final=sets["locked"]
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    x=np.arange(len(ARMS))
    def value(arm,k):
        d=final[arm]["all"]
        if k=="retention":return 100*final[arm]["retained"]/d["n"]
        return 100*d[k]["rate"]
    axs[0].bar(x,[value(k,"success") for k in ARMS],color=[COLORS[v] for v in ARMS])
    axs[0].set(ylabel="Success (%)",title="Terminal within 5°")
    for off,k,name in ((-.24,"strict","3 decisions"),(0,"verified","30 decisions"),(.24,"retention","Retention")):
        axs[1].bar(x+off,[value(a,k) for a in ARMS],width=.23,label=name)
    axs[1].set(title="Goal reach and retention",ylabel="Percent")
    axs[1].legend(frameon=False,fontsize="small")
    axs[2].bar(x,[final[a]["all"]["median_error"] for a in ARMS],color=[COLORS[v] for v in ARMS])
    axs[2].set(title="Terminal goal error",ylabel="Median degrees")
    for ax in axs:ax.set_xticks(x,[f"E4-{a}" for a in ARMS])
    fig.savefig(dest/"manipulation.png",dpi=155);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for a in ARMS:
        d=diagnostics["locked"][a]
        for ax,key in zip(axs.flat,("accum","initial_orientation","geometric","goal")):
            ax.plot([np.nan if x is None else x for x in d["series"][key]],label=a,color=COLORS[a])
            ax.set(title=key.replace("_"," ").capitalize(),ylabel="Median degrees",xlabel="Decision")
            ax.axvline(32,color="#555",ls="--",lw=.8)
        pairs=[z for z in d["handoff"] if z["handoff_accum_error"] is not None]
        axs[1,1].scatter([p["handoff_accum_error"] for p in pairs],[p["final_goal_error"] for p in pairs],
                          alpha=.15,s=8,label=a,color=COLORS[a])
        if a in ("F","H"):
            axs[1,2].plot(range(33),d["series"]["accum"][:33],color=COLORS[a],label=a)
    axs[1,1].set(title="Error at handoff and at termination",xlabel="Accumulated estimation error (°)",ylabel="Terminal goal error (°)")
    axs[1,2].set(title="Exploration versus holding",xlabel="Decision",ylabel="Accumulated error (°)")
    axs[1,2].axvline(32,color="#555",ls="--",lw=.8)
    for ax in axs.flat:ax.legend(frameon=False)
    fig.savefig(dest/"estimation.png",dpi=155);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,a in zip(axs.flat,ARMS):
        _,trace=next(traces(root/"locked"/a))
        for k,name in (("true_accum","True"),("estimated_accum","Estimated")):
            m=trace[k][:,0].astype(float)
            angle=np.rad2deg(np.arccos(np.clip((np.trace(m,axis1=-2,axis2=-1)-1)/2,-1,1)))
            ax.plot(angle,label=name)
        ax.axvline(32,color="#555",ls="--",lw=.8)
        ax.set(title=f"E4-{a}",xlabel="Decision",ylabel="Accumulated magnitude (°)");ax.legend(frameon=False)
    fig.savefig(dest/"representative-rotations.png",dpi=155);plt.close(fig)
    lines=["# E4 exploration-to-manipulation transfer","",
           "A frozen E3 estimator carries its original sensory reference and recurrent state through a continuous 600-decision "
           "Allegro episode. The first 32 decisions use E3 exploration or hold the reset targets. The qualified feed-forward "
           "B2-native actor takes over for the remaining 568 decisions. No optimizer ran in this campaign.","",
           "![Manipulation results](figures/manipulation.png)","",
           "## Manipulation results","",
           "| Bank | Arm | Terminal | Strict reach | Verified reach | Retained | Drop | Excursion | Median final error | Median best error |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for part in sets:
        for a,r in sets[part].items():
            n=r["all"]["n"]; c=r["counters"]
            counts=[c["terminal"],c["strict"],c["verified"],r["retained"],c["drop"],c["excursion"]]
            lines.append(f"| {part} | E4-{a} | "+" | ".join(f"{v}/{n} ({v/n:.1%})" for v in counts)+
                         f" | {r['all']['median_error']:.2f}° | {r['best_error_median']:.2f}° |")
    historical=read(G0)["results"]
    lines+=["",f"Historical B2-native runs without E3 exploration reached {historical['mixed']['terminal']}/512 mixed goals "
                 f"and {historical['half-turn']['terminal']}/256 half turns. Those historical reset seeds differ from E4.","",
             "| Locked arm and group | Terminal success |","|---|---:|"]
    for a,d in final.items():
        for g,r in d["groups"].items():
            lines.append(f"| E4-{a} {g} | {round(r['success']['rate']*r['n'])}/{r['n']} ({r['success']['rate']:.1%}) |")
    lines+=["","## Estimation and handoff","","![Estimation and handoff](figures/estimation.png)","",
            "![Representative accumulated rotations](figures/representative-rotations.png)","",
            "| Locked arm | Handoff accumulated median | Final accumulated median | Median first reach (decision) | Terminal among episodes that reached |",
            "|---|---:|---:|---:|---:|"]
    for a,r in final.items():
        h=diagnostics["locked"][a]["horizon"]
        first=r["first_reach_median"]
        lines.append(f"| E4-{a} | {h.get('32',{}).get('accum',{}).get('median',float('nan')):.2f}° | "
                     f"{h['final']['accum']['median']:.2f}° | {first if first is not None else '—'} | "
                     f"{r['terminal_after_reach']}/{r['reached']} |")
    o,r,f,h=[final[a]["all"]["success"]["rate"] for a in ARMS]
    lines+=["","## Interpretation","",
            f"Oracle terminal success was {o:.1%}. Rotation substitution changed it by {(r-o)*100:+.1f} percentage points. "
            f"Full substitution changed it by {(f-r)*100:+.1f} points relative to rotation substitution, and learned "
            f"exploration changed it by {(f-h)*100:+.1f} points relative to holding.",
            "The oracle measures the compatibility of the physical handoff and shortened control budget. Rotation substitution "
            "then tests sensitivity to goal-relative rotation errors while retaining true absolute orientation. Full substitution "
            "also changes the position, velocity, absolute orientation and task-state channels, so the combined contrast "
            "cannot isolate a single channel. The native actor’s sensitivity to the estimated cube-symmetry representative "
            "remains part of the full-system result.","",
            "The trajectory footprint records contact changes, estimated and actual motion, per-horizon eligibility, and "
            "errors conditioned on movement magnitude. The F-versus-H comparison changes both the sensory history and "
            "the physical handoff configuration. Temporary reach and terminal success are reported separately.","",
            "[Observation mapping](observation-mapping.md) · [Pilot checks](pilot-checks.json) · "
            "[Estimation diagnostics](estimation-diagnostics.json) · [Locked data](locked/)",""]
    probe=root/"cube-symmetry-policy-probe.json"
    if probe.exists():
        d=read(probe)
        lines+=["The synthetic cube-symmetry probe held relative orientation fixed and jointly changed the absolute object "
                f"and goal representatives. Maximum change in a bounded joint command was {d['max_abs_bounded_action_change']:.3f}. "
                "This tests observation sensitivity at the probe input. [Cube-symmetry probe](cube-symmetry-policy-probe.json)",""]
    (root/"report.md").write_text("\n".join(lines))
