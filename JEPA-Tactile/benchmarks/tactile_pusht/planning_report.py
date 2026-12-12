"""Measured validation sweeps, paired final comparisons and planning diagnostics."""

from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from .followup import read
from .generalization_report import bootstrap, comparison
from .source import save_json


def cells(path):
    return [(p, read(p.parent/"resolved.json"), read(p)) for p in sorted(path.rglob("measurements.json"))]


def render(root, out):
    folder=out/"comparison"
    folder.mkdir(exist_ok=True)
    selected=read(out/"manifests/final-configurations.json")
    results={}
    for path,definition,result in cells(out/"final-evaluation"):
        variant,name,*_=path.relative_to(out/"final-evaluation").parts
        results[name,variant]=result
    paired={}
    estimates=[]
    for name in selected:
        for a,b in (("horizon-optimized","original"),("cost-optimized","original"),("combined","original"),
                    ("combined","horizon-optimized"),("combined","cost-optimized")):
            pair=comparison(results[name,a]["episodes"],results[name,b]["episodes"])
            episodes_a,episodes_b=(results[name,v]["episodes"] for v in (a,b))
            pair["object_only_pp"]=bootstrap([100*(x["object_only_success"]-y["object_only_success"])
                                             for x,y in zip(episodes_a,episodes_b)])
            key=f"{name}: {a} minus {b}"
            paired[key]=pair
            estimates.append((pair["success_pp"]["p_exact"],key))
        for reference in ("bc-12k-10","bc-12k-25"):
            if (reference,"bc") in results:
                a,b=results[name,"combined"]["episodes"],results[reference,"bc"]["episodes"]
                pair=comparison(a,b)
                pair["object_only_pp"]=bootstrap([100*(x["object_only_success"]-y["object_only_success"])
                                                 for x,y in zip(a,b)])
                key=f"{name}: combined minus {reference}"
                paired[key]=pair
                estimates.append((pair["success_pp"]["p_exact"],key))
    adjusted=0.
    for i,(p,key) in enumerate(sorted(estimates)):
        adjusted=max(adjusted,min(1.,p*(len(estimates)-i)))
        paired[key]["success_pp"]["holm_p"]=adjusted
    save_json(folder/"paired-final.json",paired)

    shifts={}
    for path,definition,result in cells(out/"generalization"):
        parts=path.relative_to(out/"generalization").parts
        group,condition,variant,name=parts[:4]
        if variant!="combined":
            continue
        historical=root/"generalization"/group/condition/name/"measurements.json"
        smoke_path=path.parents[3]/"original"/name
        candidates=list(smoke_path.glob("*/measurements.json"))
        ref=read(candidates[0]) if candidates else (read(historical) if historical.exists() else None)
        if ref is None or len(ref["episodes"])!=len(result["episodes"]):
            continue
        estimates_by_goal=comparison(result["episodes"],ref["episodes"])
        shifts[f"{group}/{condition}/{name}"]=estimates_by_goal
    save_json(folder/"paired-retrospective.json",shifts)
    fresh_shifts={}
    for path,definition,result in cells(out/"fresh-shifts"):
        tag,variant,name,*_=path.relative_to(out/"fresh-shifts").parts
        if variant=="combined":
            base=next((out/"fresh-shifts"/tag/"original"/name).glob("*/measurements.json"))
            fresh_shifts[f"{tag}/{name}"]=comparison(result["episodes"],read(base)["episodes"])
    save_json(folder/"paired-fresh-shifts.json",fresh_shifts)
    timing={}
    for file in out.glob("job-*-start.txt"):
        job=file.name.split("-")[1]
        started=datetime.fromisoformat(file.read_text().strip())
        end_file=out/f"job-{job}-end.txt"
        ended=datetime.fromisoformat(end_file.read_text().strip()) if end_file.exists() else datetime.now(started.tzinfo)
        timing[job]={"allocated_gpu_hours":2*(ended-started).total_seconds()/3600,
                     "wall_seconds":(ended-started).total_seconds()}
    save_json(folder/"compute.json",{"allocation_at_report":timing,"auxiliary_predictor_training_gpu_hours":0,
                    "goal_cache":{p.stem:read(p) for p in (out/"goal-cache").glob("timing-*.json")},
                    "model_load":{p.stem:read(p) for p in (out/"model-loading").glob("*.json")},
                    "final":{f"{name}/{variant}":result["summary"] for (name,variant),result in results.items()}})
    save_json(folder/"validation-sweeps.json",{
        phase:[{"path":str(path.relative_to(out)),"controller":definition["controller"],
                "planner":definition["planner"],"summary":result["summary"]}
                for path,definition,result in cells(out/phase)]
        for phase in ("horizon-sweep","pusher-cost-sweep")})
    heatmap_metrics=("success","object_only_success","final_block_position_error","final_pusher_position_error",
                     "final_block_orientation_error_rad","contact_recovery_rate","inference_seconds")
    horizon_cells=cells(out/"horizon-sweep/screen")
    x=(1,5,10,15,20,25)
    y=(5,10,15,20,25)
    for name in selected:
        for field in heatmap_metrics:
            matrix=np.full((len(y),len(x)),np.nan)
            for _,definition,result in horizon_cells:
                if definition["controller"]==name:
                    config=definition["planner"]
                    value=result["summary"][field]
                    if value is not None:
                        matrix[y.index(config["horizon"]),x.index(config["execute"])]=value
            fig,ax=plt.subplots(figsize=(6,4))
            image=ax.imshow(matrix,aspect="auto")
            ax.set(xticks=range(len(x)),xticklabels=x,yticks=range(len(y)),yticklabels=y,
                   xlabel="Execute (raw actions)",ylabel="Prediction horizon",title=f"{name} · {field}")
            fig.colorbar(image)
            fig.tight_layout()
            fig.savefig(folder/f"{name}-{field}.png",dpi=125)
            plt.close(fig)
    def plot(name,xlabel,ylabel):
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        if plt.gca().has_data():
            plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(folder/f"{name}.png",dpi=125)
        plt.close()
    for path in sorted((out/"diagnostics").glob("*-prediction.json")):
        diagnostic=read(path)
        plt.plot(diagnostic["horizons"],diagnostic["mse"]["recorded/all"],".-",label=path.stem)
    plot("prediction-error","Raw action horizon","Teacher-latent prediction MSE")
    for name in selected:
        points=[(r["summary"]["inference_seconds"],100*r["summary"]["success"]) for (n,_),r in results.items() if n==name]
        if points:
            plt.scatter(*zip(*points),label=name)
    for name in ("bc-12k-10","bc-12k-25"):
        if (name,"bc") in results:
            s=results[name,"bc"]["summary"]
            plt.scatter(s["inference_seconds"],s["success"]*100,label=name)
    plot("success-versus-inference","Inference seconds per episode","Official success (%)")
    for name in selected:
        points=[(d["planner"]["weight"],r["summary"]["success"]*100) for _,d,r in cells(out/"pusher-cost-sweep/screen")
                if d["controller"]==name and d["planner"]["horizon"]==25 and d["planner"]["execute"]==25]
        if points:
            plt.plot(*zip(*sorted(points)),".-",label=name)
    plt.xscale("symlog",linthresh=.01)
    plot("cost-weight","Pusher cost weight","Screening success (%)")
    lines=["# Push-T planning optimization","",
           "## A. Implementation audit","",
           "Commands are relative target coordinates for a kinematic PD-controlled pusher. The planner inverse-normalizes once. "
           "The simulator then adds 100 times the raw command to the current pusher position. The original Gaussian CEM and simulator do not clip "
           "actions to the nominal Box. Original rows preserve this behavior. The workspace-cost condition is a separately identified variant.",
           "", "| Controller | Mean final pusher error, 100-step goals | Fraction outside workspace | OOD command fraction |",
           "|---|---:|---:|---:|"]
    for _,d,r in cells(out/"diagnostics/long-horizon-audit"):
        s=r["summary"]
        lines.append(f"| {d['controller']} | {s['final_pusher_position_error']:.2f} | {s['workspace_violation_fraction']:.1%} | {s['action_ood_fraction']:.1%} |")
    lines += ["","## B. Planning horizon sweep","",
              "Screening heatmaps cover the H/E grid. The full validation finalists and their episode records are retained in the sweep directories.",
              "","| Controller | Selected H/E | Validation official success at 25/25 | Selected success | Pusher error change |","|---|---:|---:|---:|---:|"]
    full=cells(out/"horizon-sweep/validation")
    for name,variants in selected.items():
        before=next(r["summary"] for _,d,r in full if d["controller"]==name and d["planner"]==variants["original"])
        after=next(r["summary"] for _,d,r in full if d["controller"]==name and d["planner"]==variants["horizon-optimized"])
        c=variants["horizon-optimized"]
        lines.append(f"| {name} | {c['horizon']}/{c['execute']} | {before['success']:.0%} | {after['success']:.0%} | "
                     f"{after['final_pusher_position_error']-before['final_pusher_position_error']:+.2f} |")
    pred=read(out/"pusher-predictor/analytical-validation.json")
    lines += ["","## C. Pusher prediction","",
              "The analytical pusher model integrates the pinned simulator's kinematic PD response as a vectorized linear map. It has zero trainable parameters.",
              "","| Source | 25-action mean error | P90 | Max |",
              "|---|---:|---:|---:|"]
    for split,values in pred["errors"].items():
        v=values["25"]["all"]
        lines.append(f"| {split} | {v['mean']:.5g} | {v['p90']:.5g} | {v['max']:.5g} |")
    lines += ["","## D. Explicit pusher cost","",
              "The latent scale is the training-only median candidate terminal squared latent distance per controller and horizon. "
              "The pusher scale is 400 simulator units squared. A zero pusher weight uses the original latent objective unchanged.",
              "","| Controller | Weight at H/E=25/25 | Weight at selected H/E |","|---|---:|---:|"]
    for name,variants in selected.items():
        lines.append(f"| {name} | {variants['cost-optimized']['weight']:g} | {variants['combined']['weight']:g} |")
    lines+=["","## E. Fresh final factorial comparison","",
            "| Controller | Variant | N | Official | Object-only | Block error | Pusher error | Angle rad | Inference s/episode |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (name,variant),data in results.items():
        s=data["summary"]
        lines.append(f"| {name} | {variant} | {s['n']} | {s['success']:.0%} | {s['object_only_success']:.0%} | "
                     f"{s['final_block_position_error']:.2f} | {s['final_pusher_position_error']:.2f} | "
                     f"{s['final_block_orientation_error_rad']:.3f} | {s['inference_seconds']:.3f} |")
    lines+=["","## F. Targeted generalization","",
            "These are retrospective comparisons on the previously inspected generalization banks.",
            "","| Condition and controller | Combined minus original (pp) | 95% paired interval | Pusher error change |",
            "|---|---:|---:|---:|"]
    for key,v in shifts.items():
        estimation=v["success_pp"]
        lines.append(f"| {key} | {estimation['mean']:+.1f} | "
                     f"{estimation['ci95'][0]:+.1f} to {estimation['ci95'][1]:+.1f} | {v['final_pusher_position_error']['mean']:+.2f} |")
    if fresh_shifts:
        lines+=["","### Fresh 20-episode controls","",
                "The fresh-bank subset tests fixed translation and friction shifts with paired nominal controls and frozen planner choices.",
                "","| Condition and controller | Combined minus original (pp) | 95% interval |",
                "|---|---:|---:|"]
        for key,result in fresh_shifts.items():
            r=result["success_pp"]
            lines.append(f"| {key} | {r['mean']:+.1f} | {r['ci95'][0]:+.1f} to {r['ci95'][1]:+.1f} |")
    lines+=["","## G. Failure decomposition","",
            "| Controller | Original object-to-official conversion | Combined conversion | Left official success, original → combined |",
            "|---|---:|---:|---:|"]
    def percent(value):
        return f"{value:.0%}" if value is not None else "—"
    for name in selected:
        a,b=(results[name,v]["summary"] for v in ("original","combined"))
        lines.append(f"| {name} | {percent(a['object_to_official_conversion'])} | "
                     f"{percent(b['object_to_official_conversion'])} | "
                     f"{a['left_official_success']:.0%} → {b['left_official_success']:.0%} |")
    lines+=["","## H. Compute","",
            "Per-episode records include planner calls, candidate trajectories, predicted blocks, encoder and simulator timing, and pusher and latent prediction timing. "
            "Planner timings include CEM; component timings are reported separately. The analytical pusher model adds no training cost. "
            "The GPU allocation and timestamps are recorded alongside the Slurm logs.","","## I. Interpretation",""]
    for name in selected:
        v=paired[f"{name}: combined minus original"]["success_pp"]
        text=f"{v['ci95'][0]:+.1f} to {v['ci95'][1]:+.1f}"
        lines.append(f"- {name} changed official success by {v['mean']:+.1f} points on the fresh bank "
                     f"(95% paired interval {text}). The separately fitted pusher objective is part of the modified control system.")
    lines += ["","Bootstrap intervals describe episode variability for one training seed. "
              "The machine-readable final comparisons include object-only, position and angle changes and Holm-adjusted paired tests.",
              "", "[Final comparisons](comparison/paired-final.json) · [Retrospective comparisons](comparison/paired-retrospective.json) · "
              "[Frozen configurations](manifests/final-configurations.json)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
