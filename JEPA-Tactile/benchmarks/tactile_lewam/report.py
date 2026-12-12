"""Measured LeWAM comparisons, provenance, diagnostics and learning curves."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization_report import bootstrap
from benchmarks.tactile_pusht.generalization_rollout import errors
from benchmarks.tactile_pusht.planning_expanded_report import plot
from benchmarks.tactile_pusht.source import save_json

CORE=("curriculum","abrupt","action-focused")
CONTROLS=("scratch","blind-self","flow-scratch","action-only-transfer")


def add_priors(root,bank,records):
    frozen=root/"frozen-jepa-policy"
    if not (frozen/"manifests/locked.json").exists():
        return
    def accept(rows):
        return [(row["episode"],row["start_step"],row["goal_row"]) for row in rows]==[
            (row["episode"],row["step"],row["goal_row"]) for row in bank]
    manifest=read(frozen/"manifests/locked.json")["final-steps"]
    for name in ("standard-bc","curriculum-12k","curriculum-21k"):
        cfg=manifest[name]
        path=frozen/"evaluation/final"/name/f"step-{cfg['step']}-e{cfg['execute']}"/"measurements.json"
        rows=read(path)["episodes"]
        if accept(rows):
            records[f"prior/{name}-{cfg['step']}-e{cfg['execute']}"]=rows
    references={
        "prior/curriculum-12k-CEM":root/"baseline-comparison/shared-evaluation/final/curriculum/measurements.json",
        "prior/curriculum-21k-CEM":root/"followup/shared_bank/final/curriculum-21k/measurements.json"}
    for label,path in references.items():
        if not path.exists():
            continue
        rows=read(path)["episodes"]
        if not accept(rows):
            continue
        adjusted=[]
        for row in rows:
            goal=np.asarray(row["goal_state"])
            first=errors(np.asarray(row["initial_state"]),goal)
            trace=[errors(np.asarray(state),goal) for state,_,_ in row["trace"]]
            object_steps=[i for i,x in enumerate(trace) if x[1]<20 and x[2]<np.pi/9]
            final=trace[-1]
            failure=("success" if row["success"] else "lost-object-success" if
                (object_steps or (first[1]<20 and first[2]<np.pi/9)) and (final[1]>=20 or final[2]>=np.pi/9) else
                "block-farther-away" if final[1]>first[1]+1 else "position-without-orientation" if
                any(x[1]<20 for x in trace) and not object_steps else "no-contact" if not
                any(row["contact_trace"]) else "incomplete-manipulation")
            adjusted.append({**row,"object_only_success":bool(object_steps),
                 "initially_unsolved":first[1]>=20 or first[2]>=np.pi/9,"final_pusher_position_error":final[0],
                 "inference_seconds":sum(row["planning_latency_seconds"]),"failure_mode":failure})
        records[label]=adjusted


def details(rows):
    unsolved=[r for r in rows if r["initially_unsolved"]]
    mean=lambda key:float(np.mean([r[key] for r in rows]))
    from collections import Counter
    return {"n":len(rows),"success":mean("success"),"object_success":mean("object_only_success"),
            "unsolved_n":len(unsolved),"unsolved_success":float(np.mean([r["success"] for r in unsolved])) if unsolved else None,
            "unsolved_object_success":float(np.mean([r["object_only_success"] for r in unsolved])) if unsolved else None,
            "block_error":mean("final_block_position_error"),"pusher_error":mean("final_pusher_position_error"),
            "angle_error":mean("final_block_orientation_error_rad"),"contact_fraction":mean("contact_fraction"),
            "inference_seconds":mean("inference_seconds"),
            "failure_modes":dict(Counter(r["failure_mode"] for r in rows))}


def main(root,out):
    base=out/"comparison"
    plots=out/"plots"
    base.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    bank=read(out/"configs/banks.json")["final"]
    measurements={}
    for phase in ("final","final-selected","reference"):
        folder=out/"evaluations"/phase
        for file in sorted(folder.glob("*/final/*/measurements.json")):
            name,_,mode=file.relative_to(folder).parts[:3]
            measurements[f"{phase}/{name}/{mode}"]=read(file)["episodes"]
    add_priors(root,bank,measurements)
    metrics={key:details(rows) for key,rows in measurements.items()}
    save_json(base/"rollup.json",metrics)
    comparisons={}
    curriculum="final/curriculum/direct-e5"
    for a,b in ((curriculum,"final/abrupt/direct-e5"),(curriculum,"final/action-focused/direct-e5"),
                ("final/curriculum/best_of_k-e5",curriculum),("final/curriculum/grad-e5","final/curriculum/best_of_k-e5"),
                ("final/curriculum/grad-e5",curriculum)):
        if a in measurements and b in measurements:
            comparisons[f"{a} minus {b}"]=(a,b)
    for key in measurements:
        if key.startswith(("prior/","reference/")):
            for mode in ("direct-e5","best_of_k-e5","grad-e5"):
                candidate=f"final/curriculum/{mode}"
                if candidate in measurements:
                    comparisons[f"{candidate} minus {key}"]=(candidate,key)
    paired={}
    for key,(a,b) in comparisons.items():
        aa,bb=measurements[a],measurements[b]
        assert [(x["episode"],x["start_step"],x["goal_row"]) for x in aa]==[
                (x["episode"],x["start_step"],x["goal_row"]) for x in bb]
        paired[key]={field:bootstrap([multiplier*(x[field]-y[field]) for x,y in zip(aa,bb)]) for field,multiplier in (
                     ("success",100),("object_only_success",100),("final_block_position_error",1),
                     ("final_pusher_position_error",1),("final_block_orientation_error_rad",1),
                     ("inference_seconds",1),("contacts_recovered",1))}
    save_json(base/"paired.json",paired)
    train={str(folder.relative_to(out/"checkpoints")):[read(p) for p in sorted(folder.glob("metrics/*.json"))]
           for folder in (out/"checkpoints").glob("*/*") if (folder/"metrics").exists()}
    visual=read(out/"evaluations/visual/qualification.json")
    teacher=read(out/"evaluations/teacher/qualification.json")
    train_compute={k:{"updates":rows[-1]["step"],"gpu_hours":rows[-1]["allocated_gpu_hours"],
                      "wall_seconds":rows[-1]["wall_seconds"],"peak_gpu_bytes":rows[-1]["peak_gpu_bytes"]}
                   for k,rows in train.items() if rows}
    save_json(base/"compute.json",{"train":train_compute,
              "cache":{p.parent.name:read(p) for p in (out/"teacher_cache").glob("*/complete.json")},
              "profiles":{str(p.parent.relative_to(out/"checkpoints")):read(p)
                          for p in (out/"checkpoints").rglob("profile.json")},
              "verification":{str(p.parent.relative_to(out/"checkpoints")):read(p)
                               for p in (out/"checkpoints").rglob("cache-equivalence.json")}})
    for field in ("dynamics","flow","alignment","effective_rank","validation_latent_variance","samples_per_second","allocated_gpu_hours"):
        def draw(ax):
            for name,rows in train.items():
                if name.startswith("student/"):
                    ax.plot([r["step"] for r in rows],[r[field] for r in rows],label=name.split("/")[-1])
        plot(plots,field,draw,"Student updates",field)
    def learning(ax):
        for name in (*CORE,*CONTROLS):
            points=[]
            for file in (out/"evaluations/learning").glob(f"{name}-*/validation/direct-e5/measurements.json"):
                step=int(file.parents[2].name.rsplit("-",1)[1])
                points.append((step,read(file)["summary"]["success"]*100))
            if points:
                ax.plot(*zip(*sorted(points)),".-",label=name)
    plot(plots,"validation-success",learning,"Student updates","Official success (%)")
    for field in ("success","object_success"):
        def draw(ax):
            values=list(metrics.items())
            ax.bar(range(len(values)),[100*x[1][field] for x in values])
            ax.set_xticks(range(len(values)),[x[0].replace("final/","") for x in values],rotation=70,ha="right",fontsize=5)
        plot(plots,f"held-out-{field}",draw,"Controller","Success (%)")
    def fail(ax):
        ordered=list(metrics)
        bottom=np.zeros(len(ordered))
        flags=sorted({key for x in metrics.values() for key in x["failure_modes"]})
        for key in flags:
            value=np.asarray([metrics[k]["failure_modes"].get(key,0)/metrics[k]["n"] for k in ordered])
            ax.bar(range(len(ordered)),value,bottom=bottom,label=key)
            bottom+=value
        ax.set_xticks(range(len(ordered)),ordered,rotation=70,ha="right",fontsize=5)
    plot(plots,"failures",fail,"Controller","Fraction of rollouts")
    def mode_comparison(ax):
        series=[(name,metrics[f"final/curriculum/{name}-e5"]["success"]*100)
                for name in ("direct","best_of_k","grad") if f"final/curriculum/{name}-e5" in metrics]
        if series:
            ax.bar([x[0] for x in series],[x[1] for x in series])
    plot(plots,"curriculum-policy-vs-planning",mode_comparison,"Native mode","Held-out success (%)")
    overlap=read(out/"diagnostics/pretraining-overlap.json")["exact_matches"]
    counter=read(out/"diagnostics/counterfactual.json")["rows"] if (out/"diagnostics/counterfactual.json").exists() else []
    lines=["# LeWAM visual-to-tactile transfer","",
           "Official LeWAM checkpoint weights and native MoT, flow and planning procedures were retained. "
           "The deterministic frozen visual path uses centered ResNet crops. Multimodal adaptation uses the original instrumented Push-T simulator.",
           "", "## Qualification", "",
           "| Mode | Native seed 42 | Instrumented visual | Multimodal teacher |",
           "|---|---:|---:|---:|"]
    for mode,v in visual["modes"].items():
        lines.append(f"| {mode} | {v['official']:.0%} | {v['local_validation']:.0%} | {teacher['modalities'][mode]['teacher']:.0%} |")
    lines+=["","Official evaluation used memory-bounded native batches. The native policy RNG restarts for each batch. "
              "The matched bank uses episode-dependent seeds. The upstream hash audit found "
              f"{len(overlap.get('train',[]))} exact training and {len(overlap.get('final_bank',[]))} exact held-out-bank trajectory matches. "
              "Exact matching cannot establish independence from modified upstream trajectories.",
              "", "## Matched held-out results", "",
              "| Model and mode | N | Official | Object-only | Initially unsolved official | Block error | Angle rad | Pusher error | Contact | Inference s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,s in metrics.items():
        unsolved=f"{s['unsolved_success']:.0%} (n={s['unsolved_n']})" if s["unsolved_success"] is not None else "—"
        lines.append(f"| {name} | {s['n']} | {s['success']:.0%} | {s['object_success']:.0%} | {unsolved} | "
                     f"{s['block_error']:.2f} | {s['angle_error']:.3f} | {s['pusher_error']:.2f} | "
                     f"{s['contact_fraction']:.0%} | {s['inference_seconds']:.3f} |")
    lines+=["","## Validation selections",""]
    for path in sorted((out/"configs/selected").glob("*.json")):
        choice=read(path)
        lines.append(f"- {path.stem} selected {Path(choice['checkpoint']).stem}, {choice['mode']}, E={choice['execute']}.")
    lines+=["","## Paired comparisons","",
             "| Difference | Official pp | 95% CI | Object-only pp | Wins/losses |",
             "|---|---:|---:|---:|---:|"]
    for key,score in paired.items():
        p=score["success"]
        lines.append(f"| {key} | {p['mean']:+.1f} | {p['ci95'][0]:+.1f} to {p['ci95'][1]:+.1f} | "
                     f"{score['object_only_success']['mean']:+.1f} | {p['wins']}/{p['losses']} |")
    lines+=["","## Counterfactual dynamics and failure modes",""]
    if counter:
        valid=[r["rank_correlation"] for r in counter if r["rank_correlation"] is not None]
        rho=f"{np.mean(valid):.3f}" if valid else "undefined"
        lines.append(f"Across {len(counter)} contact-start states, mean within-state rank correlation was {rho} "
                     f"and mean selection regret was {np.mean([r['regret'] for r in counter]):.2f} simulator units.")
    lines+=["","The outcome table and paired deltas distinguish changes in object manipulation from pusher positioning. "
             "The saved traces, failure distributions and paired wins/losses show where planning helps or hurts the same policy. "
             "The action-focused ablation inherits upstream dynamics supervision and changes only the student objective.",
             "","## Compute and limitations","",
             "| Stage | Updates | Allocated GPU h | Training wall min | Peak GiB |","|---|---:|---:|---:|---:|"]
    for key,r in train_compute.items():
        lines.append(f"| {key} | {r['updates']} | {r['gpu_hours']:.3f} | {r['wall_seconds']/60:.2f} | {r['peak_gpu_bytes']/1024**3:.2f} |")
    for control in (*CORE[1:],*CONTROLS):
        status="completed" if (out/"checkpoints/student"/control/"complete.json").exists() else "deferred (curriculum-only pilot)"
        lines.append(f"\n- {control}: {status}.")
    lines+=["","End-to-end rollout inference includes observed-state encoding. Per-invocation native planner timings and historical CEM solve times have separate scopes. "
             "Teacher targets and unmasked visual embeddings were cached in FP32. Masked visual examples used their own image forward pass. "
             "The compute ledger includes measured cache timings and separates teacher adaptation from student updates. "
             "The experiment uses a single training seed. Episode-level intervals do not establish robustness across seeds.",
             "", "[Complete metrics](comparison/rollup.json) · [Paired comparisons](comparison/paired.json) · "
             "[Training and cache compute](comparison/compute.json) · [Counterfactual states](diagnostics/counterfactual.json)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.root,a.out)
    if (a.out/"checkpoints/student/curriculum/rgb-handoff.json").exists():
        from .rgb_report import main as report_rgb
        report_rgb(a.out)
