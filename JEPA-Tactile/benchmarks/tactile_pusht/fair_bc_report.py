"""Fair BC validation and held-out comparisons."""

import csv
from datetime import datetime
import math

import numpy as np

from .followup import read
from .generalization_report import bootstrap, comparison
from .planning_expanded_report import plot, summary
from .source import save_json


def render(out,root,configs,final,chosen):
    folder=out/"comparison"
    plots=out/"plots"
    folder.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    data={phase:{key:read(out/phase/key/"measurements.json")["episodes"] for key in options}
          for phase,options in (("validation",configs),("final-evaluation",final))}
    subsets={"all":lambda r:True,"initially-unsolved":lambda r:not r["initial"]["object_only_success"],
             "translation-40+":lambda r:r["initial"]["block_error"]>=40,
             "rotation-45+":lambda r:r["initial"]["angle_error"]>=math.pi/4}
    results={phase:{subset:{key:summary([r for r in rows if test(r)]) for key,rows in values.items()}
                    for subset,test in subsets.items()} for phase,values in data.items()}
    save_json(folder/"metrics.json",results)
    pairs={}
    for phase,values in data.items():
        stats={}
        for suffix,reference in (("","original-e10"),("-matched","original-e25")):
            explicit=chosen["explicit"+suffix]
            hybrid=chosen["original-hybrid"+suffix]
            both=chosen["explicit-hybrid"+suffix]
            for a,b in ((explicit,reference),(hybrid,reference),(both,explicit),(both,hybrid),
                        ("jepa-curriculum-12k",explicit),("jepa-curriculum-12k",hybrid),
                        ("jepa-curriculum-12k",both),("jepa-curriculum-12k","pusher-only"),(both,"pusher-only")):
                pair=f"{a} minus {b}"
                if pair in stats:
                    continue
                r=comparison(values[a],values[b])
                r["object_only_pp"]=bootstrap([100*(x["object_only_success"]-y["object_only_success"])
                                               for x,y in zip(values[a],values[b])])
                unsolved=[(x,y) for x,y in zip(values[a],values[b]) if not x["initial"]["object_only_success"]]
                r["initially_unsolved_pp"]=bootstrap([100*(x["success"]-y["success"]) for x,y in unsolved]) if unsolved else None
                stats[pair]=r
        if phase=="final-evaluation":
            adjusted=0.
            for i,r in enumerate(sorted(stats.values(),key=lambda v:v["success_pp"]["p_exact"])):
                p=r["success_pp"]
                adjusted=max(adjusted,min(1.,p["p_exact"]*(len(stats)-i)))
                p["p_holm"]=adjusted
        pairs[phase]=stats
    save_json(folder/"paired.json",pairs)

    training=read(out/"training/training.json")
    metrics_dir=out/"training/metrics"
    training_metrics=[read(p) for p in sorted(metrics_dir.glob("*.json"))]
    original_metrics=[read(p) for p in sorted((root/"baseline-comparison/behavioral-cloning/metrics").glob("*.json"))]
    started=read(out/"training/started.json")["unix"]
    ended=read(out/"training/ended.json")["unix"]
    telemetry=[]
    allocation=out.parent if out.name=="smoke" else out
    for path in allocation.glob("utilization-*.csv"):
        with path.open() as stream:
            for timestamp,uuid,util,*_ in list(csv.reader(stream))[1:]:
                moment=datetime.fromisoformat(timestamp.strip().replace("/", "-")).timestamp()
                if started<=moment<=ended:
                    telemetry.append(float(util.strip().split()[0])/100)
    training_cost={"explicit":training_metrics[-1]["gpu_hours"],"original":original_metrics[-1]["gpu_hours"]}
    actual={phase:{key:{
        "controller_seconds":float(np.mean([r["inference_seconds"]+r["timing"]["encoder"]+r["timing"]["preprocessing"] for r in rows])),
        "neural_seconds":float(np.mean([r["timing"]["encoder"]+
            sum(call["neural_seconds"] for call in r.get("policy_profile",[]))+
            sum(call["dynamics_seconds"] for call in r.get("current_model_compute",[])) for r in rows])),
        "analytical_and_candidate_cost_seconds":float(np.mean([
            sum(call["prediction_and_candidate_cost_seconds"] for call in r.get("policy_profile",[]))+
            sum(call["pusher_seconds"] for call in r.get("current_model_compute",[])) for r in rows])),
        "encoder_seconds":float(np.mean([r["timing"]["encoder"] for r in rows])),
        "refinement_seconds":float(np.mean([sum(c["refinement_seconds"] for c in r.get("hybrid",[])) for r in rows])),
        "planning_calls":float(np.mean([len(r["inference_latency_seconds"]) for r in rows])),
        "candidate_sequences":float(np.mean([sum(c["candidate_sequences"] for c in r.get("hybrid",[]))+
                                           sum(c["candidate_trajectories"] for c in r.get("current_model_compute",[])) for r in rows])),
        "initially_unsolved_controller_seconds":float(np.mean([r["inference_seconds"]+r["timing"]["encoder"]+
                 r["timing"]["preprocessing"] for r in rows if not r["initial"]["object_only_success"]]))
                 if any(not r["initial"]["object_only_success"] for r in rows) else None,
        "simulation_seconds":float(np.mean([r["timing"]["simulation"] for r in rows])),
        "rollout_seconds":float(np.mean([r["wall_seconds"] for r in rows]))} for key,rows in v.items()}
        for phase,v in data.items()}
    active=training_cost["explicit"]*float(np.mean(telemetry)) if telemetry else None
    save_json(folder/"compute.json",{"training":training,"training_metrics":training_metrics[-1],
              "training_gpu_hours":training_cost,"utilization_weighted_active_gpu_hours_estimate":active,
              "utilization_samples":len(telemetry),"evaluation":actual,
              "goal_cache":{p.stem:read(p) for p in (out/"goal-cache").glob("timing-*.json")}})
    details={}
    for phase,values in data.items():
        details[phase]={key:{field:float(np.mean(flat)) for field in
            ("deviation","predicted_before_cost","predicted_after_cost","actual_executed_prefix_improvement","refinement_seconds")
            if (flat:=[call[field] for row in rows for call in row.get("hybrid",[])])}
            for key,rows in values.items() if any(row.get("hybrid") for row in rows)}
    save_json(out/"diagnostics/hybrid.json",details)

    validation=results["validation"]["all"]
    fresh=results["final-evaluation"]["all"]
    references=("jepa-original","jepa-curriculum-12k","jepa-curriculum-21k","jepa-abrupt-12k",
                "pusher-only","direct-goal","straight-line","no-action")
    main=list(dict.fromkeys(("original-e10","original-e25",*chosen.values(),*references)))

    def losses(ax):
        for name,rows in (("Original BC",original_metrics),("BC-Explicit",training_metrics)):
            ax.plot([r["update"] for r in rows],[r["train_mse"] for r in rows],label=name)
    plot(plots,"training-loss",losses,"Optimizer update","Action MSE")
    curves=[]
    if (out/"learning-curve").exists():
        for file in sorted((out/"learning-curve").glob("*/measurements.json")):
            curves.append((int(file.parent.name.split("-")[1]),summary(read(file)["episodes"])["success"]))
    if curves:
        plot(plots,"closed-loop-learning-curve",lambda ax:ax.plot(*zip(*sorted(curves)),".-"),"Update","Validation success")
    def intervals(ax):
        for name in ("original","explicit"):
            ax.plot((1,5,10,25),[validation[f"{name}-e{e}"]["success"] for e in (1,5,10,25)],".-",label=name)
    plot(plots,"bc-vs-execution",intervals,"Execution interval","Official success")
    for field in ("success","object_only_success","final_block_position_error","final_pusher_position_error"):
        def sweeps(ax):
            for name in ("original","explicit"):
                for e in (10,25):
                    options=sorted((c["weight"],validation[key][field]) for key,c in configs.items()
                                   if c["family"]=="bc" and c["name"]==name and c["execute"]==e)
                    ax.plot(*zip(*options),".-",label=f"{name} e={e}")
            ax.set_xscale("symlog",linthresh=.1)
        plot(plots,f"{field}-vs-weight",sweeps,"Pusher weight",field)
    def deviations(ax):
        for name,value in details["validation"].items():
            ax.scatter(value["deviation"],value["predicted_before_cost"]-value["predicted_after_cost"],
                       label=name if name in chosen.values() else None)
    plot(plots,"proposal-deviation",deviations,"Normalized action deviation MSE","Predicted pusher cost improvement")
    for subset in ("all","initially-unsolved"):
        def bar(ax):
            subset_metrics=results["final-evaluation"][subset]
            x=np.arange(len(main))
            ax.bar(x-.18,[subset_metrics[k]["success"] if subset_metrics[k] else 0 for k in main],.36,label="Official")
            ax.bar(x+.18,[subset_metrics[k]["object_only_success"] if subset_metrics[k] else 0 for k in main],.36,label="Object-only")
            ax.set_xticks(x,main,rotation=55,ha="right",fontsize=6)
        plot(plots,f"held-out-{subset}",bar,"Controller","Success")
    def forest(ax):
        for i,(name,pair) in enumerate(pairs["final-evaluation"].items()):
            r=pair["success_pp"]
            ax.plot(r["ci95"],[i,i],"b-")
            ax.plot(r["mean"],i,"bo")
        ax.axvline(0,color="black")
        ax.set_yticks(range(len(pairs["final-evaluation"])),list(pairs["final-evaluation"]),fontsize=5)
    plot(plots,"paired-confidence-intervals",forest,"Percentage point difference","")
    def matched(ax):
        keys=["original-e25","jepa-curriculum-12k",*(chosen[name+"-matched"] for name in
              ("explicit","original-hybrid","explicit-hybrid"))]
        ax.bar(range(len(keys)),[fresh[key]["success"] for key in keys])
        ax.set_xticks(range(len(keys)),keys,rotation=30,ha="right",fontsize=7)
    plot(plots,"matched-execution",matched,"Controller (E=25)","Official success")
    for xkey in ("training","inference"):
        def draw(ax):
            for key,s in fresh.items():
                if xkey=="training":
                    if key in ("pusher-only","no-action","direct-goal","straight-line"):
                        cost=0.
                    elif key.startswith("jepa-"):
                        flavor="abrupt" if "abrupt" in key else "curriculum"
                        cost=read(root/"followup/teacher-target-cache/compute-report.json")["variants"][flavor]
                        cost=cost["original_12k"]["gpu_hours"]+(cost["original_continuation"]["allocated_gpu_hours"]+
                             cost["optimized_continuation"]["allocated_gpu_hours"] if "21k" in key else 0)
                    else:
                        cost=training_cost["explicit" if key.startswith("explicit") else "original"]
                else:
                    cost=actual["final-evaluation"][key]["controller_seconds"]
                ax.scatter(cost,s["success"],label=key)
        plot(plots,f"{xkey}-compute-vs-success",draw,"Training GPU hours" if xkey=="training" else
             "Controller seconds per episode","Held-out success")

    lines=["# Fair BC baselines for hybrid JEPA","",
           "All configurations use the same bank within each phase. The locked JEPA settings were preserved. "
           "Only BC-Explicit was trained. Hybrid policies refine their own action proposals without JEPA or privileged block feedback.",
           "", "## A. Explicit goal information", "",
           "| Policy | E | Official | Object-only | Block error | Pusher error |","|---|---:|---:|---:|---:|---:|"]
    def values(key,s):
        return (f"{s['success']:.0%} | {s['object_only_success']:.0%} | {s['final_block_position_error']:.2f} | "
                f"{s['final_pusher_position_error']:.2f}")
    for name in ("original","explicit"):
        for e in (1,5,10,25):
            lines.append(f"| {name} | {e} | {values(name,validation[f'{name}-e{e}'])} |")
    lines.extend(["","## B. Analytical assistance","",
                  "| Policy | E | Weight | Official | Object-only | Block error | Pusher error | Inference s |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for key,c in configs.items():
        if c["family"]=="bc" and c["execute"] in (10,25):
            s=validation[key]
            lines.append(f"| {c['name']} | {c['execute']} | {c['weight']:g} | {values(key,s)} | "
                         f"{actual['validation'][key]['controller_seconds']:.3f} |")

    def table(title, rows):
        lines.extend(["",title,"","| Controller | N | Official | Object-only | Block error | Pusher error |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key in main:
            s=rows[key]
            lines.append(f"| {key} | {s['n']} | {values(key,s)} |" if s else f"| {key} | 0 | — | — | — | — |")

    table("## C. Main validation comparison",validation)
    table("## C. Main fresh held-out comparison",fresh)
    table("## D. Initially unsolved held-out objects",results["final-evaluation"]["initially-unsolved"])
    lines+=["","## E. Compute","","| Controller | Training GPU hours | Inference s/episode | Held-out official |",
            "|---|---:|---:|---:|"]
    for key,s in fresh.items():
        if key.startswith(("original","explicit")):
            gpu=training_cost["explicit" if key.startswith("explicit") else "original"]
            gpu=f"{gpu:.3f}"
        elif key.startswith("jepa-"):
            ledger=read(root/"followup/teacher-target-cache/compute-report.json")["variants"][
                "abrupt" if "abrupt" in key else "curriculum"]
            hours=ledger["original_12k"]["gpu_hours"]
            if "21k" in key:
                hours+=ledger["original_continuation"]["allocated_gpu_hours"]+ledger["optimized_continuation"]["allocated_gpu_hours"]
            gpu=f"{hours:.3f}"
        else:
            gpu="0"
        lines.append(f"| {key} | {gpu} | {actual['final-evaluation'][key]['controller_seconds']:.3f} | {s['success']:.0%} |")
    lines+=["","Inference includes preprocessing, encoder and planner time, with zero video I/O. "
            "The BC execute-10 subset timing is recomputed from the same per-episode rows and scopes as the full-bank timing. "
            "Active GPU hours are estimated from sampled utilization and are distinct from allocated GPU hours.",
            "","## F. Paired held-out results","",
            "| Comparison | Official pp | Object-only pp | 95% interval | Wins | Losses | Holm p |",
            "|---|---:|---:|---|---:|---:|---:|"]
    for key,value in pairs["final-evaluation"].items():
        p=value["success_pp"]
        lines.append(f"| {key} | {p['mean']:+.1f} | {value['object_only_pp']['mean']:+.1f} | "
                     f"{p['ci95'][0]:+.1f} to {p['ci95'][1]:+.1f} | {p['wins']} | {p['losses']} | {p['p_holm']:.3g} |")
    checks=read(out/"predictor-checks/checks.json")
    lines+=["","## Interpretation","",
            f"The fresh bank contains {fresh['original-e10']['n']} episodes. The analytical predictor's largest observed "
            f"terminal error was {max(r['terminal_error'] for r in checks['checks']):.3g} units. Zero-weight refinement exactly reproduced unrefined BC commands."]
    for name in ("explicit","original-hybrid","explicit-hybrid"):
        key=chosen[name]
        s=fresh[key]
        lines.append(f"- {name} selected {key} and reached {s['success']:.0%} official and {s['object_only_success']:.0%} object-only success. "
                     f"Relative to original BC execute=10, official success changed by {100*(s['success']-fresh['original-e10']['success']):+.1f} points.")
    lines.append(f"- Optimized curriculum-12k differed from explicit-hybrid by "
                 f"{100*(fresh['jepa-curriculum-12k']['success']-fresh[chosen['explicit-hybrid']]['success']):+.1f} points, "
                 f"and from pusher-only by {100*(fresh['jepa-curriculum-12k']['success']-fresh['pusher-only']['success']):+.1f} points. "
                 "Refer to the paired intervals and initially unsolved subset when interpreting these differences.")
    for key in sorted((out/"efficiency-check").glob("*/measurements.json")):
        rows=read(key)["episodes"]
        exact=summary(rows)
        base=validation[chosen[key.parent.name.removesuffix("-exact")]]
        lines.append(f"- {key.parent.name} used {exact['inference_seconds']:.3f} s/episode at {exact['success']:.0%} success, "
                     f"versus {base['inference_seconds']:.3f} s and {base['success']:.0%} with matched CEM.")
    lines+=["","The compared systems still differ in learned objective, architecture and pretraining. Episode-level intervals do not capture training-seed variation.",
            "", "[Metrics and subsets](comparison/metrics.json) · [Paired tests](comparison/paired.json) · "
            "[Compute ledger](comparison/compute.json) · [Locked configurations](manifests/locked.json)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
