"""Aggregate the completed curriculum DAgger run and its paired comparisons."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.source import save_json


METRICS = ("success","object_only_success","final_block_position_error","final_block_orientation_error_rad",
           "final_pusher_position_error","contact_fraction","inference_seconds")
MODES = ("direct","best_of_k","grad")
LABELS = {"direct":"Direct","best_of_k":"Best-of-K","grad":"Gradient"}


def episodes(folder):
    if (folder/"measurements.json").exists():
        rows = read(folder/"measurements.json")["episodes"]
    else:
        rows = [read(p) for p in sorted(folder.glob("episode-*.json"))]
    return {(r["episode"],r["start_step"],r["goal_row"]):r for r in rows}


def average(values):
    return float(np.mean(values)) if len(values) else None


def summarize(rows):
    out = {k:average([r[k] for r in rows]) for k in METRICS}
    eligible = [r for r in rows if r.get("initially_unsolved")]
    losses = sum(r["contact_losses"] for r in rows)
    out.update(n=len(rows), initially_unsolved_n=len(eligible),
               initially_unsolved_success=average([r["success"] for r in eligible]),
               initially_unsolved_object_success=average([r["object_only_success"] for r in eligible]),
               first_contact_actions=average([r["time_to_first_contact"] for r in rows if r["time_to_first_contact"] is not None]),
               contact_reacquisition_rate=sum(r["contacts_recovered"] for r in rows)/losses if losses else None,
               no_contact=average([r["time_to_first_contact"] is None for r in rows]),
               inference_latency_ms=1000*average([t for r in rows for t in r["inference_latency_seconds"]]))
    return out


def paired(new, old):
    keys = sorted(new)
    assert len(keys) == 100 and set(keys) == set(old)
    assert all(new[k].get("seed",42+k[0]) == old[k].get("seed",42+k[0]) for k in keys)
    resample = np.random.default_rng(42).integers(len(keys),size=(5000,len(keys)))
    output = {}
    for metric in METRICS:
        delta = np.array([float(new[k][metric])-float(old[k][metric]) for k in keys])
        output[metric] = {"difference":float(delta.mean()),
                          "ci95":np.percentile(delta[resample].mean(axis=1),[2.5,97.5]).tolist()}
    return output


def plot(out,name,fig):
    fig.savefig(out/"figures"/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(out/"figures"/f"{name}.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


def report(root,out):
    expert = root/"pusht-expert-heldout/evaluations/expert"
    ood = root/"truly-heldout-eval/results"
    flow = root/"pusht-flow-imitation-baselines/evaluations"
    results = {}
    for bank, base in (("expert",expert),("ood",ood)):
        bank_results = {}
        for mode in MODES:
            bank_results[f"DAgger {LABELS[mode]}"] = episodes(out/"evaluations"/bank/f"{mode}-e5")
            bank_results[f"Original {LABELS[mode]}"] = episodes(base/f"lewam-{mode}-e5")
        bank_results["Standard BC"] = episodes(base/"standard-bc-e10")
        if bank == "expert":
            for label, path in (("BC-Flow","bc-flow"),("DAgger-Flow 12k","dagger-flow"),("DAgger-Flow 17k","dagger-flow")):
                step = 12000 if label.endswith("12k") else 17000
                bank_results[label] = episodes(flow/path/f"step-{step}")
        results[bank] = bank_results
    for bank_results in results.values():
        common = next(iter(bank_results.values()))
        for rows in bank_results.values():
            assert set(rows) == set(common) and len(rows) == 100
    summaries = {bank:{name:summarize(list(rows.values())) for name,rows in entries.items()} for bank,entries in results.items()}
    comparisons = {}
    for bank, entries in results.items():
        comparisons[bank] = {}
        for label in LABELS.values():
            new = "DAgger "+label
            controls = ["Original "+label,"Standard BC"]
            if label != "Direct":
                controls.append("DAgger Direct")
            if bank == "expert":
                controls += ["DAgger-Flow 12k","DAgger-Flow 17k"]
            for old in controls:
                comparisons[bank][f"{new} vs {old}"] = paired(entries[new],entries[old])
    metrics = [read(p) for p in sorted((out/"metrics").glob("*.json"))]
    manifests = [read(out/"dataset"/f"stage-{i}/manifest.json")["episodes"] for i in range(1,7)]
    counts = {key:sum(r[key] for stage in manifests for r in stage) for key in
              ("interactions","queries","expert_simulator_actions","learner_seconds","expert_seconds",
               "terminal_cache_seconds","collection_seconds")}
    counts["episodes"] = sum(map(len,manifests))
    allocations = [read(p) for p in (out/"profiling").glob("allocation-*.json")]
    world = read(out/"profiling/training-gpus.json")["gpus"]
    training = read(out/"training-complete.json")
    optimization_seconds = training["optimization_seconds"]
    updates = training["step"]
    config = read(out/"configs/resolved.json")
    integration_start = updates == 15000
    gpu_hours = {"optimization":optimization_seconds*world/3600,
                 "collection":counts["learner_seconds"]/3600,"expert_labeling_with_shared_teacher_cache":counts["expert_seconds"]/3600,
                 "separately_timed_teacher_cache":counts["terminal_cache_seconds"]/3600,
                 "evaluation":sum(read(p)["gpu_seconds"] for p in (out/"profiling").glob("eval-*.json"))/3600,
                 "allocated_through_evaluation":sum(a["seconds"]*a["gpus"] for a in allocations)/3600}
    save_json(out/"statistics.json",{"summaries":summaries,"paired":comparisons,"collection":counts,
              "gpu_hours":gpu_hours,"bootstrap_resamples":5000,"student_updates":updates,
              "initial_checkpoint":config.get("initial",config["original"]["initial"])})
    (out/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    for bank, entries in summaries.items():
        fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True,layout="constrained")
        for ax,key,title in zip(axes,("success","object_only_success"),("Official success","Object-only success")):
            ax.bar(np.arange(len(entries)),[100*v[key] for v in entries.values()],
                   color=["#206a80" if k.startswith("DAgger ") else "#aab6be" for k in entries])
            ax.set_ylabel(title+" (%)")
            ax.set_ylim(0,100)
        axes[-1].set_xticks(np.arange(len(entries)),entries,rotation=35,ha="right")
        plot(out,f"{bank}-success",fig)
    fig,axes=plt.subplots(2,1,figsize=(7,5),sharex=True,layout="constrained")
    for ax,key,title in zip(axes,("total","dynamics"),("Blind validation loss","Dynamics loss")):
        for split,label in (("offline_validation","Expert replay"),("learner_validation","Learner states")):
            ax.plot([m["step"] for m in metrics],[m[f"{split}_{key}"] for m in metrics],label=label)
        ax.set_ylabel(title)
        ax.legend(frameon=False)
    axes[-1].set_xlabel("Student updates")
    plot(out,"validation",fig)
    fig,axes=plt.subplots(2,1,figsize=(7,5),layout="constrained")
    cumulative=np.cumsum([sum(r["queries"] for r in stage) for stage in manifests])
    axes[0].plot(cumulative,[100*average([r["success"] for r in stage]) for stage in manifests],"o-")
    axes[0].set(ylabel="Collection success (%)")
    for key,label in (("contact","Acquired contact"),("recover","Recovered after loss")):
        values=[(average([r["first_contact"] is not None for r in stage]) if key=="contact" else
                 sum(r["contacts_recovered"] for r in stage)/max(1,sum(r["contact_losses"] for r in stage))) for stage in manifests]
        axes[1].plot(cumulative,100*np.array(values),"o-",label=label)
    axes[1].set(xlabel="Cumulative expert queries",ylabel="Contact rate (%)")
    axes[1].legend(frameon=False)
    plot(out,"collection",fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    for ax,(bank,entries) in zip(axes,comparisons.items()):
        for i,label in enumerate(LABELS.values()):
            result=entries[f"DAgger {label} vs Original {label}"]["success"]
            ax.plot(100*np.array(result["ci95"]),[i,i],color="#206a80",lw=2)
            ax.scatter(result["difference"]*100,i,color="#206a80")
        ax.axvline(0,color="#aab6be")
        ax.set(yticks=range(3),yticklabels=list(LABELS.values()),xlabel="Official success difference (pp)",title=bank.upper())
    plot(out,"paired-confidence-intervals",fig)
    start = ("the 2,000-update sensory-integration checkpoint" if integration_start else
             "the original frozen multimodal teacher initialization")
    lines=["# Curriculum LeWAM with DAgger","",f"The student completed {updates:,} updates from {start}. "
           "The frozen supervision teacher was adapted for 5,000 updates. Student optimization mixes offline and aggregated online samples equally.",
           "",f"Collection produced {counts['episodes']:,} learner episodes, {counts['interactions']:,} environment actions, "
           f"{counts['queries']:,} expert queries and {counts['expert_simulator_actions']:,} expert-labeled actions. "
           "The collector used the visual multimodal LeWAM best-of-K expert, qualified at 95% official success on 20 training windows. "
           "Dynamics targets used actual learner controls and frozen targets from their successors.",
           "", "## Held-out results"]
    for bank, entries in summaries.items():
        lines += ["",f"### {bank.upper()}","",
                  "| Policy | Official | Object only | Initially unsolved official | Final block error | Contact | Reacquisition | No contact | Inference ms/query | Inference s/episode |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        pct=lambda x:"—" if x is None else f"{100*x:.1f}%"
        num=lambda x:"—" if x is None else f"{x:.2f}"
        for name,r in entries.items():
            fields=[pct(r[k]) for k in ("success","object_only_success","initially_unsolved_success")]
            fields += [num(r["final_block_position_error"])]+[pct(r[k]) for k in ("contact_fraction","contact_reacquisition_rate","no_contact")]
            fields += [num(r[k]) for k in ("inference_latency_ms","inference_seconds")]
            lines.append("| "+" | ".join([name,*fields])+" |")
        lines += ["","Matched original curriculum comparisons with paired 95% bootstrap intervals.",""]
        for label in LABELS.values():
            c=comparisons[bank][f"DAgger {label} vs Original {label}"]
            def interval(k):
                value=c[k]
                lo,hi=100*np.array(value["ci95"])
                return f"{100*value['difference']:+.1f} pp [{lo:+.1f}, {hi:+.1f}]"
            lines.append(f"- {label} official success {interval('success')}. Object-only success {interval('object_only_success')}.")
    lines += ["","## Compute and limitations","",
              *[f"- {key.replace('_',' ').capitalize()} {value:.2f} GPU-hours." for key,value in gpu_hours.items()],
              "",
              "Allocation timing includes idle time through evaluation. Collection timers measure GPU-assigned wall time, including simulator work and synchronization. "
              "Teacher latents computed during expert labeling are included in the expert timer. "
              "The comparison uses one training seed, partial observations at deployment, privileged supervision during collection, and reused evaluation banks. "
              "Upstream pretraining can overlap the generated expert bank. "
              + ("Student initialization, optimizer budget, and expert interactions differ from the original curriculum. "
                 if integration_start else "Optimizer budgets match the original curriculum, and expert interactions and training data budgets differ. ")
              +
              "The experiment measures the combined effect of expert correction and learner-transition dynamics supervision.",
              "",
              "[Episode results](evaluations/) · [Full statistics](statistics.json) · [Figures](figures/) · [Training metrics](metrics/)", ""]
    (out/"REPORT.md").write_text("\n".join(lines))


def report_continuation(out, prior):
    lines = [
        "# Curriculum LeWAM + DAgger at 27k updates", "",
        "The final blind stage continued from 17,000 to 27,000 updates on four GPUs. "
        "Each global batch contained 32 offline samples and 32 samples from the existing six DAgger rounds. "
        "Both checkpoints used the same episodes and 50-action evaluation budget.", "",
        "| Bank | Inference mode | 17k official | 27k official | Change (95% CI) | 17k object-only | 27k object-only | Change (95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    stats = {}
    for bank in ("expert","ood"):
        stats[bank] = {}
        for mode in MODES:
            relative = Path("evaluations") / bank / f"{mode}-e5"
            new, old = episodes(out/relative), episodes(prior/relative)
            assert all(len(row["trace"]) == 50 for row in (*new.values(), *old.values()))
            current, previous = summarize(list(new.values())), summarize(list(old.values()))
            differences = paired(new,old)
            stats[bank][mode] = {"27k":current,"17k":previous,"paired":differences}
            fields = []
            for key in ("success","object_only_success"):
                delta = differences[key]
                low, high = (100*v for v in delta["ci95"])
                fields.extend((f"{previous[key]:.0%}",f"{current[key]:.0%}",
                               f"{100*delta['difference']:+.0f} pp [{low:+.0f}, {high:+.0f}]"))
            lines.append("| " + " | ".join((bank, LABELS[mode], *fields)) + " |")
    save_json(out/"statistics.json",{"student_updates":27000,"bootstrap_resamples":5000,"banks":stats})
    lines += ["", "[Episode results](evaluations/) · [Full statistics](statistics.json) · [Training metrics](metrics/)", ""]
    (out/"REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--compare-continuation",type=Path)
    args=parser.parse_args()
    if args.compare_continuation:
        report_continuation(args.output,args.compare_continuation)
    else:
        report(args.root,args.output)
