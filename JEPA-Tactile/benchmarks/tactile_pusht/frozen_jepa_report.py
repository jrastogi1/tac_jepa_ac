"""Matched-policy learning curves and held-out comparisons."""

from collections import Counter
import math

import numpy as np

from .followup import read
from .generalization_report import bootstrap
from .generalization_rollout import errors
from .planning_expanded_report import plot
from .source import save_json


def describe(rows):
    counts=Counter(r["failure_mode"] for r in rows)
    unsolved=[r for r in rows if r["initially_unsolved"]]
    mean=lambda key:float(np.mean([r[key] for r in rows]))
    return {"n":len(rows),"official":mean("success"),"object_only":mean("object_only_success"),
            "initially_unsolved_n":len(unsolved),
            "initially_unsolved_success":float(np.mean([r["success"] for r in unsolved])) if unsolved else None,
            "block_error":mean("final_block_position_error"),"angle_error":mean("final_block_orientation_error_rad"),
            "pusher_error":mean("final_pusher_position_error"),"contact_fraction":mean("contact_fraction"),
            "inference_seconds":mean("inference_seconds"),"failure_counts":dict(counts)}


def cem_reference(path,bank):
    measured=read(path)["episodes"]
    if [(r["episode"],r["start_step"],r["goal_row"]) for r in measured]!=[
        (r["episode"],r["step"],r["goal_row"]) for r in bank]:
        return None
    rows=[]
    for row in measured:
        target=np.asarray(row["goal_state"])
        initial=errors(np.asarray(row["initial_state"]),target)
        trajectory=[errors(np.asarray(s),target) for s,_,_ in row["trace"]]
        good=[i for i,x in enumerate(trajectory) if x[1]<20 and x[2]<math.pi/9]
        official=[i for i,(_,_,success) in enumerate(row["trace"]) if success]
        if official:
            failure="left-official-success" if any(not x[-1] for x in row["trace"][official[0]+1:]) else "success"
        elif not good:
            failure="no-object-success"
        elif any(step[0]<trajectory[good[0]][0] and (step[1]>=20 or step[2]>=math.pi/9)
                 for step in trajectory[good[0]+1:]):
            failure="pusher-closer-object-success-lost"
        else:
            failure="object-success-no-official-success"
        rows.append({**row,"object_only_success":bool(good),"initially_unsolved":initial[1]>=20 or initial[2]>=math.pi/9,
                     "final_pusher_position_error":trajectory[-1][0],"failure_mode":failure,
                     "inference_seconds":sum(row["planning_latency_seconds"])})
    return describe(rows)


def render(out,root):
    locked=read(out/"manifests/locked.json")
    choices=locked["selected"]
    ends=locked["final-steps"]
    comparison=out/"comparison"
    plots=out/"plots"
    comparison.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    results={}
    raw={}
    for split in ("validation","final"):
        results[split]={}
        raw[split]={}
        for name in choices:
            results[split][name]={}
            raw[split][name]={}
            for path in (out/"evaluation"/split/name).glob("*/measurements.json"):
                value=read(path)
                key=f"{value['step']}/{value['execute']}"
                raw[split][name][key]=value["episodes"]
                results[split][name][key]=describe(value["episodes"])
    save_json(comparison/"rollup.json",results)

    def key(c):
        return f"{c['step']}/{c['execute']}"
    endpoint={name:results["final"][name][key(c)] for name,c in ends.items()}
    selected={name:results["final"][name][key(c)] for name,c in choices.items()}
    paired={}
    for mode,settings in (("validation-selected",choices),("endpoints",ends)):
        bc=raw["final"]["standard-bc"][key(settings["standard-bc"])]
        paired[mode]={}
        for name,c in settings.items():
            if name=="standard-bc":
                continue
            rows=raw["final"][name][key(c)]
            assert [(r["episode"],r["initial_row"],r["goal_row"]) for r in bc]==[
                    (r["episode"],r["initial_row"],r["goal_row"]) for r in rows]
            paired[mode][name]=bootstrap([100*(x["success"]-y["success"]) for x,y in zip(rows,bc)])
    for execute in (10,25):
        standard=raw["final"]["standard-bc"][f"{ends['standard-bc']['step']}/{execute}"]
        paired[f"endpoint-matched-e{execute}"]={}
        for name,c in ends.items():
            if name!="standard-bc":
                values=raw["final"][name][f"{c['step']}/{execute}"]
                paired[f"endpoint-matched-e{execute}"][name]=bootstrap(
                    [100*(a["success"]-b["success"]) for a,b in zip(values,standard)])
    save_json(comparison/"paired.json",paired)
    banks=read(out/"manifests/provenance.json")["banks"]
    refs={}
    for name,path in (("Curriculum 12k + CEM",root/"baseline-comparison/shared-evaluation/final/curriculum/measurements.json"),
                      ("Curriculum 21k + CEM",root/"followup/shared_bank/final/curriculum-21k/measurements.json")):
        ref=cem_reference(path,banks["final"])
        if ref is not None:
            refs[name]=ref
    save_json(comparison/"cem-reference.json",refs)

    train={}
    base=root/"baseline-comparison/behavioral-cloning"
    for name in choices:
        folder=base if name=="standard-bc" else out/"training"/name
        train[name]=[read(p) for p in sorted((folder/"metrics").glob("*.json"))]
    def learning(ax):
        for name,results_by_step in results["validation"].items():
            for e,style in ((10,".-"),(25,".--")):
                xy=sorted((int(k.split("/")[0]),100*v["official"]) for k,v in results_by_step.items() if k.endswith(f"/{e}"))
                if xy:
                    ax.plot(*zip(*xy),style,label=f"{name} E={e}")
    plot(plots,"validation-success",learning,"Training updates","Official success (%)")
    def mse(ax):
        for name,rows in train.items():
            ax.plot([row.get("step",row.get("update")) for row in rows],[row["validation_mse"] for row in rows],label=name)
    plot(plots,"validation-mse",mse,"Training updates","Validation action MSE")
    for metric in ("official","object_only"):
        def bars(ax):
            values={**endpoint,**refs}
            ax.bar(range(len(values)),[100*r[metric] for r in values.values()])
            ax.set_xticks(range(len(values)),values,rotation=40,ha="right",fontsize=7)
        plot(plots,f"held-out-{metric}",bars,"Controller","Success (%)")
    def failures(ax):
        values={**endpoint,**refs}
        labels=sorted({k for r in values.values() for k in r["failure_counts"]})
        bottom=np.zeros(len(values))
        for label in labels:
            counts=np.asarray([v["failure_counts"].get(label,0)/v["n"] for v in values.values()])
            ax.bar(range(len(values)),counts,bottom=bottom,label=label)
            bottom+=counts
        ax.set_xticks(range(len(values)),values,rotation=40,ha="right",fontsize=7)
    plot(plots,"failure-modes",failures,"Controller","Fraction of episodes")

    lines=["# Frozen JEPA encoders versus behavioral cloning","",
           "Only policy heads were trained for the JEPA and random-encoder variants. The original matching standard BC checkpoint is reused. "
           "The blind encoder state includes the tactile and proprioceptive encoders, temporal history, fusion, and missing-vision representation. "
           "No visual backbone, dynamics predictor, analytical controller or CEM is instantiated in the new policies.",
           "", "The held-out bank is the existing 100-episode benchmark. It has been used in previous experiments. "
           "All checkpoint and execution choices for this experiment were locked on validation before scoring it.",
           "", "## Final training endpoints", "",
           "| Controller | Step/E | Official | Object-only | Initially unsolved | Block error | Angle rad | Pusher error | Contact | Inference s |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def row(name,setting,s):
        unsolved=s["initially_unsolved_success"]
        u=f"{unsolved:.0%} (n={s['initially_unsolved_n']})" if unsolved is not None else "—"
        return (f"| {name} | {setting} | {s['official']:.0%} | {s['object_only']:.0%} | {u} | "
                f"{s['block_error']:.2f} | {s['angle_error']:.3f} | {s['pusher_error']:.2f} | "
                f"{s['contact_fraction']:.0%} | {s['inference_seconds']:.3f} |")
    lines.extend(row(name,key(ends[name]),s) for name,s in endpoint.items())
    lines.extend(row(name,"historical, E=25",s) for name,s in refs.items())
    lines+=["","CEM references are prior measurements on the matching bank. Their inference column contains CEM solve time. "
             "The BC column contains sensory encoding and action-head inference per episode.",
             "","## Validation-selected configurations","",
             "| Controller | Step/E | Held-out official | Difference from BC | Paired 95% CI | Wins/losses |",
             "|---|---|---:|---:|---:|---:|"]
    for name,s in selected.items():
        p=paired["validation-selected"].get(name)
        tail=f"{p['mean']:+.1f} pp | {p['ci95'][0]:+.1f} to {p['ci95'][1]:+.1f} | {p['wins']}/{p['losses']}" if p else "— | — | —"
        lines.append(f"| {name} | {key(choices[name])} | {s['official']:.0%} | {tail} |")
    cost=read(root/"followup/teacher-target-cache/compute-report.json")["variants"]
    lines+=["","## Training and upstream compute","",
             "| Controller | Policy training GPU h | Policy training wall min | Frozen latent cache s | Upstream student/world-model GPU h |",
             "|---|---:|---:|---:|---:|"]
    for name,rows in train.items():
        last=rows[-1]
        cache=out/"encoder-cache"/name/"timing.json"
        cache_seconds=f"{read(cache)['wall_seconds']:.1f}" if cache.exists() else "—"
        upstream=0.
        if name.startswith(("curriculum","abrupt")):
            ledger=cost[name.split("-")[0]]
            upstream=ledger["original_12k"]["gpu_hours"]
            if "21k" in name:
                upstream+=ledger["original_continuation"]["allocated_gpu_hours"]+ledger["optimized_continuation"]["allocated_gpu_hours"]
        if name=="scratch":
            import json
            upstream=json.loads((root/"scratch-42/metrics.jsonl").read_text().splitlines()[-1])["gpu_hours"]
        lines.append(f"| {name} | {last['gpu_hours']:.3f} | {last['wall_seconds']/60:.2f} | {cache_seconds} | {upstream:.3f} |")
    lines+=["","The shared teacher and visual pretraining costs are separate from student training. Fast-LeWM visual pretraining compute is unavailable. "
             "The standard BC checkpoints available for its learning curve begin at 1,000 updates.",
             "","## Interpretation",""]
    standard=endpoint["standard-bc"]
    for name,s in endpoint.items():
        if name=="standard-bc":
            continue
        p=paired["endpoints"][name]
        lines.append(f"- {name} changed endpoint official success by {p['mean']:+.1f} points "
                     f"(95% paired interval {p['ci95'][0]:+.1f} to {p['ci95'][1]:+.1f}). "
                     f"Object-only success changed by {100*(s['object_only']-standard['object_only']):+.1f} points. "
                     f"Pusher error changed by {s['pusher_error']-standard['pusher_error']:+.2f} units.")
    for a,b in (("curriculum-21k","curriculum-12k"),("abrupt-21k","abrupt-12k"),
                ("curriculum-12k","abrupt-12k"),("curriculum-21k","abrupt-21k"),("curriculum-12k","random")):
        if a in endpoint and b in endpoint:
            lines.append(f"- {a} versus {b} differed by {100*(endpoint[a]['official']-endpoint[b]['official']):+.1f} "
                         "points at their final policy endpoints.")
    lines+=["","The learning curves show validation success and action MSE at matched available update counts. "
             "The paired intervals measure episode variation for one training seed.",
             "", "[All checkpoint results](comparison/rollup.json) · [Paired comparisons](comparison/paired.json) · "
             "[Locked choices](manifests/locked.json)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
