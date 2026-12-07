"""Validation tables, paired comparisons, and shortcut diagnostics."""

from datetime import datetime
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .followup import read
from .generalization_report import bootstrap, comparison, summarize
from .source import save_json

STUDENTS=("curriculum-12k","curriculum-21k","abrupt-12k")


def summary(rows):
    if not rows:
        return None
    s=summarize(rows)
    for key in ("actual_block_displacement","actual_block_rotation","workspace_violation_fraction",
                "action_ood_fraction","later_object_success_lost","actual_initial_to_final_block_error_change"):
        s[key]=float(np.mean([r[key] for r in rows]))
    s["initial_official_success"]=float(np.mean([r["initial"]["official_success"] for r in rows]))
    s["initial_object_only_success"]=float(np.mean([r["initial"]["object_only_success"] for r in rows]))
    s["pusher_target_object_incorrect"]=float(np.mean([r["pusher_target_reached"] and not r["object_only_success"] for r in rows]))
    errors=[r["pusher_at_object_success"] for r in rows if r["pusher_at_object_success"] is not None]
    s["pusher_at_first_object_success"]=float(np.mean(errors)) if errors else None
    s["conversion"]=s["success"]/s["object_only_success"] if s["object_only_success"] else None
    return s


def plot(folder,name,draw,xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(8,4))
    draw(ax)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder/f"{name}.png",dpi=135)
    plt.close(fig)


def figures(folder, configs, metrics, main, data, paired, predictor, choices, strata):
    for field,title in (("success","Official success"),("object_only_success","Object-only success"),
                        ("final_block_position_error","Block error"),("final_pusher_position_error","Pusher error")):
        def draw(ax):
            for name in STUDENTS:
                series=sorted((c["weight"],metrics[key][field]) for key,(s,c) in configs.items()
                              if s==name and c["horizon"]==25)
                ax.plot(*zip(*series),".-",label=name)
            ax.set_xscale("symlog",linthresh=.1)
        plot(folder,f"{field}-vs-weight",draw,"Pusher weight",title)

    def bars(ax, source, fields):
        x=np.arange(len(main))
        for i,field in enumerate(fields):
            ax.bar(x+(i-(len(fields)-1)/2)*.36,
                   [source[k][field] if source[k] else np.nan for k in main.values()],.36,label=field)
        ax.set_xticks(x,list(main),rotation=45,ha="right",fontsize=7)
    plot(folder,"official-vs-object-only",lambda ax:bars(ax,metrics,("success","object_only_success")),"Controller","Success")
    plot(folder,"initially-unsolved",lambda ax:bars(ax,strata["initially-unsolved"]["controllers"],("success",)),
         "Controller","Official success")
    for name,bins in (("translation",("translation-0-20","translation-20-40","translation-40+")),
                      ("rotation",("rotation-0-20","rotation-20-45","rotation-45+"))):
        def draw(ax):
            for title,key in main.items():
                values=[strata[b]["controllers"][key] for b in bins]
                ax.plot(bins,[p["success"] if p else np.nan for p in values],".-",label=title)
        plot(folder,f"success-vs-{name}",draw,f"Initial block {name} error","Official success")

    def intervals(ax):
        entries=[(key,r["success_pp"]) for key,r in paired.items() if "minus pusher-only" in key]
        for i,(key,r) in enumerate(entries):
            ax.plot(r["ci95"],[i,i],"b-")
            ax.plot(r["mean"],i,"bo")
        ax.set_yticks(range(len(entries)),[key for key,_ in entries],fontsize=7)
        ax.axvline(0,color="black",lw=.5)
    plot(folder,"jepa-minus-pusher-only",intervals,"Percentage point difference","")

    def compute(ax):
        for title,key in main.items():
            ax.scatter(metrics[key]["inference_seconds"],metrics[key]["success"],label=title)
    plot(folder,"success-vs-compute",compute,"Inference seconds per episode","Official success")
    def prediction(ax):
        for key in ("mean","p95","max"):
            ax.plot(list(predictor["all"]),[s[key] for s in predictor["all"].values()],".-",label=key)
    plot(folder,"predictor-error",prediction,"Raw action horizon","Position error")
    for topic,choice in choices.items():
        def traces(ax):
            for key in choice["controllers"]:
                row=next(r for r in data[key] if r["episode"]==choice["episode"])
                pusher=np.asarray([x["pusher"] for x in row["audit"]])
                block=np.asarray([x["block"][:2] for x in row["audit"]])
                ax.plot(*pusher.T,label=key)
                ax.plot(*block.T,"--")
            ax.set_aspect("equal")
        plot(folder,f"trajectory-{topic}",traces,"X coordinate","Y coordinate")


def render(out,configs,difficulty):
    data={key:read(out/"validation"/key/"measurements.json")["episodes"] for key in configs}
    metrics={key:summary(rows) for key,rows in data.items()}
    def order(s):
        return (-s["success"],-s["object_only_success"],s["final_combined_error"],s["inference_seconds"])
    selected={student:min((k for k,(s,c) in configs.items() if s==student and c["weight"]>0),
                          key=lambda k:order(metrics[k])) for student in STUDENTS}
    folder=out/"comparison"
    folder.mkdir(exist_ok=True)
    save_json(out/"manifests/selected.json",{student:{"key":key,"configuration":configs[key][1]}
                                           for student,key in selected.items()})
    baseline={name:f"{name}/h25-e25-w0" for name in STUDENTS}
    main={"BC execute=10":"bc-12k-10","BC execute=25":"bc-12k-25"}
    for student in STUDENTS:
        main[f"Original {student}"]=baseline[student]
        main[f"Optimized {student}"]=selected[student]
    main.update({key:key for key in ("pusher-only","direct-goal","straight-line","no-action")})
    paired={}
    for a,b in (
        *[(selected[s],baseline[s]) for s in STUDENTS],*[(selected[s],"pusher-only") for s in STUDENTS],
        (selected["curriculum-12k"],"bc-12k-10"),(selected["curriculum-12k"],"bc-12k-25"),
        (selected["curriculum-21k"],selected["curriculum-12k"]),("pusher-only","direct-goal"),
        ("pusher-only","straight-line"),("direct-goal","no-action"),
        (selected["curriculum-12k"],selected["abrupt-12k"]),
    ):
        result=comparison(data[a],data[b])
        result["object_only_pp"]=bootstrap([100*(x["object_only_success"]-y["object_only_success"])
                                           for x,y in zip(data[a],data[b])])
        paired[f"{a} minus {b}"]=result
    save_json(folder/"paired.json",paired)
    subsets={"initially-unsolved":lambda d:not d["object_only_success"],
             "initially-solved":lambda d:d["object_only_success"],
             "translation-0-20":lambda d:d["block_error"]<20,
             "translation-20-40":lambda d:20<=d["block_error"]<40,
             "translation-40+":lambda d:d["block_error"]>=40,
             "rotation-0-20":lambda d:d["angle_error"]<math.pi/9,
             "rotation-20-45":lambda d:math.pi/9<=d["angle_error"]<math.pi/4,
             "rotation-45+":lambda d:d["angle_error"]>=math.pi/4,
             "initially-noncontact":lambda d:not d["contact"]}
    strata={name:{"n":sum(predicate(d) for d in difficulty.values()),
                 "controllers":{key:summary([r for r in data[key] if predicate(r["initial"])]) for key in data}}
            for name,predicate in subsets.items()}
    save_json(out/"shortcut-diagnostics/stratified.json",strata)
    save_json(folder/"metrics.json",metrics)
    samples=read(out/"predictor-validation/samples.json")
    predictor={}
    for kind,predicate in (("all",lambda r:True),("expert",lambda r:r["kind"]=="expert"),
                           ("demonstrated-range",lambda r:r["kind"]=="demonstrated-range"),
                           ("cem-initial-gaussian",lambda r:r["kind"]=="cem-initial-gaussian"),
                           ("contact",lambda r:r["initial_contact"]),("no-contact",lambda r:not r["initial_contact"]),
                           ("ood",lambda r:r["ood"]),("large-displacement",lambda r:r["actual_displacement"]>=40),
                           ("small-displacement",lambda r:r["actual_displacement"]<40)):
        by={}
        for h in (5,10,15,20,25):
            v=[r["error"] for r in samples if r["horizon"]==h and predicate(r)]
            by[h]={"n":len(v),"mean":float(np.mean(v)),"median":float(np.median(v)),
                   "p95":float(np.quantile(v,.95)),"max":max(v)} if v else {"n":0}
        predictor[kind]=by
    save_json(out/"predictor-validation/summary.json",predictor)
    optimized=selected["curriculum-12k"]
    index={key:{r["episode"]:r for r in rows} for key,rows in data.items()}
    def win(key,e):
        return index[key][e]["success"]
    cases=(
        ("both-jepa-and-pusher",("pusher-only",optimized),lambda e:win(optimized,e) and win("pusher-only",e)),
        ("jepa-only",("pusher-only",optimized),lambda e:win(optimized,e) and not win("pusher-only",e)),
        ("pusher-only-win",("pusher-only",optimized),lambda e:win("pusher-only",e) and not win(optimized,e)),
        ("bc-only-win",("bc-12k-10",optimized),lambda e:win("bc-12k-10",e) and not win(optimized,e)),
        ("jepa-over-bc",("bc-12k-10",optimized),lambda e:win(optimized,e) and not win("bc-12k-10",e)),
        ("direct-success",("direct-goal",optimized),lambda e:win("direct-goal",e)),
        ("no-action-object-success",("no-action",optimized),lambda e:index["no-action"][e]["object_only_success"]),
    )
    choices={}
    missing=[]
    for title,controllers,predicate in cases:
        eligible=[int(e) for e in difficulty if predicate(int(e))]
        if eligible:
            e=max(eligible,key=lambda e:(not difficulty[str(e)]["object_only_success"],difficulty[str(e)]["block_error"]))
            choices[title]={"episode":e,"controllers":controllers}
        else:
            missing.append(title)
    figures(folder,configs,metrics,main,data,paired,predictor,choices,strata)

    lines=["# Expanded Push-T proprioceptive planning evaluation","",
           "All comparisons use the same 50 validation episodes and one training seed. Weights are selected here, so the intervals are exploratory. "
           "BC receives a teacher goal embedding. The modified JEPA system additionally receives explicit target pusher coordinates in its cost.","",
           "## A. Full JEPA sweep","",
           "| Checkpoint | H/E | Weight | Official | Object-only | Block error | Pusher error | Angle rad | Inference s/episode |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,(name,c) in configs.items():
        if name in STUDENTS:
            s=metrics[key]
            lines.append(f"| {name} | {c['horizon']}/{c['execute']} | {c['weight']:g} | {s['success']:.0%} | "
                         f"{s['object_only_success']:.0%} | {s['final_block_position_error']:.2f} | "
                         f"{s['final_pusher_position_error']:.2f} | {s['final_block_orientation_error_rad']:.3f} | {s['inference_seconds']:.3f} |")
    def main_table(title,source):
        lines.extend(["",title,"",
                      "| Controller | N | Official | Object-only | Block error | Pusher error | Conversion | Inference s/episode |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name,key in main.items():
            s=source[key]
            if not s:
                lines.append(f"| {name} | 0 | — | — | — | — | — | — |")
                continue
            conversion=f"{s['conversion']:.0%}" if s["conversion"] is not None else "—"
            lines.append(f"| {name} | {s['n']} | {s['success']:.0%} | {s['object_only_success']:.0%} | "
                         f"{s['final_block_position_error']:.2f} | {s['final_pusher_position_error']:.2f} | "
                         f"{conversion} | {s['inference_seconds']:.3f} |")
    main_table("## B. Main comparison",metrics)
    main_table("## C. Initially unsolved objects",strata["initially-unsolved"]["controllers"])
    groups=("translation-40+","rotation-45+","initially-noncontact")
    lines+=["","## D. Difficult subsets","","Cells give official / object-only success and sample count.","",
            "| Controller | Translation ≥40 | Rotation ≥45° | Initially noncontact |","|---|---:|---:|---:|"]
    for title,key in main.items():
        values=[strata[group]["controllers"][key] for group in groups]
        lines.append(f"| {title} | "+" | ".join(
            f"{s['success']:.0%} / {s['object_only_success']:.0%} (n={s['n']})" if s else "— (n=0)" for s in values)+" |")
    lines+=["","## E. Analytical predictor validation","",
            "| Horizon | Mean error | P95 | Maximum |","|---|---:|---:|---:|"]
    for h,r in predictor["all"].items():
        lines.append(f"| {h} | {r['mean']:.3g} | {r['p95']:.3g} | {r['max']:.3g} |")
    lines+=["","Expert, demonstrated-range, and initial CEM samples were evaluated separately. The validation artifact also gives "
            "contact, out-of-distribution and displacement strata.","",
            "## F. Paired comparisons","",
            "| Comparison | Official pp | Object-only pp | 95% official CI | Wins | Losses | Exact paired p |",
            "|---|---:|---:|---|---:|---:|---:|"]
    for name,r in paired.items():
        p=r["success_pp"]
        lines.append(f"| {name} | {p['mean']:+.1f} | {r['object_only_pp']['mean']:+.1f} | "
                     f"{p['ci95'][0]:+.1f} to {p['ci95'][1]:+.1f} | {p['wins']} | {p['losses']} | {p['p_exact']:.3g} |")
    lines+=["","## Interpretation",""]
    for student,key in selected.items():
        s=metrics[key]
        c=configs[key][1]
        lines.append(f"- {student} selected {c['horizon']}/{c['execute']} and weight {c['weight']:g}. "
                     f"Official success changed from {metrics[baseline[student]]['success']:.0%} to {s['success']:.0%}. "
                     f"The optimized result differed from pusher-only by {100*(s['success']-metrics['pusher-only']['success']):+.1f} points.")
    c=metrics[optimized]["success"]
    lines += [f"- Direct-goal achieved {metrics['direct-goal']['success']:.0%}, straight-line {metrics['straight-line']['success']:.0%}, "
              f"and pusher-only CEM {metrics['pusher-only']['success']:.0%}. At initialization {strata['initially-solved']['n']}/50 "
              f"objects already met the object-only criterion. No-action achieved {metrics['no-action']['success']:.0%} official success.",
              f"- Optimized curriculum-12k differed from BC execute=10 by {100*(c-metrics['bc-12k-10']['success']):+.1f} points "
              f"and from BC execute=25 by {100*(c-metrics['bc-12k-25']['success']):+.1f}. Optimized curriculum-21k differed from "
              f"optimized curriculum-12k by {100*(metrics[selected['curriculum-21k']]['success']-c):+.1f}, while optimized curriculum-12k "
              f"differed from optimized abrupt-12k by {100*(c-metrics[selected['abrupt-12k']]['success']):+.1f}.",
              "- Success by analytical controls measures how much the expert-derived endpoint can solve without a learned predictor. "
              "The difficult-subset counts and paired intervals constrain what can be concluded about added predictive value."]
    for title in missing:
        lines.append(f"- No observed episode met the {title} video criterion.")
    reused=sum("reused_from" in row for rows in data.values() for row in rows)
    elapsed=0.
    for path in out.glob("job-*-start.txt"):
        start=datetime.fromisoformat(path.read_text().strip())
        end=path.with_name(path.name.replace("-start","-end"))
        stop=datetime.fromisoformat(end.read_text().strip()) if end.exists() else datetime.now(start.tzinfo)
        elapsed+=(stop-start).total_seconds()
    lines+=["","## Compute and provenance","",
            f"Reused {reused} compatible trajectory records. Pilot rows lacking absolute state and action traces were reproduced with instrumentation. "
            f"The allocations used approximately {2*elapsed/3600:.3f} GPU hours through report generation, before final video rendering. "
            "No checkpoints were retrained.","",
            "[Checkpoint hashes](manifests/checkpoints.json) · [Selected configurations](manifests/selected.json) · "
            "[Full metrics](comparison/metrics.json) · [Paired results](comparison/paired.json) · "
            "[Difficulty strata](shortcut-diagnostics/stratified.json) · [Predictor validation](predictor-validation/summary.json)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    return choices
