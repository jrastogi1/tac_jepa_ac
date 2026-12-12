"""Compare the four teachers and publish experiment plots and a paired analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from reference_model import CONDITIONS
from stage1_paths import ROOT as HISTORICAL, atomic, read
from train import stats

NEW=("T0-R","T2")
MODELS=("T0","T1",*NEW)


def bootstrap(first,second,metric):
    earlier={x["episode"]:x for x in first}
    groups={}
    per_episode=[]
    for b in second:
        a=earlier[b["episode"]]
        assert a["seed"]==b["seed"]
        difference=b[metric]-a[metric]
        groups.setdefault(b["seed"],[]).append(difference)
        per_episode.append(dict(episode=b["episode"],reset_seed=b["seed"],delta_deg=difference))
    counts=np.array([len(v) for v in groups.values()])
    sums=np.array([sum(v) for v in groups.values()])
    draws=np.random.default_rng(19843).integers(len(groups),size=(5000,len(groups)))
    mean=sums[draws].sum(1)/counts[draws].sum(1)
    deltas=[r["delta_deg"] for r in per_episode]
    return dict(mean=float(np.mean(deltas)),ci95=np.quantile(mean,[.025,.975]).tolist(),
                episodes=len(deltas),reset_groups=len(groups),improved=int(np.sum(np.array(deltas)<0)),
                regressed=int(np.sum(np.array(deltas)>0)),distribution=stats(deltas),per_episode=per_episode)


def error_mechanisms(tracks):
    actual=[]
    predicted=[]
    for row in tracks:
        actual.extend(Rotation.from_matrix(np.array(row["true_increment"])[1:33]).as_rotvec())
        predicted.extend(Rotation.from_matrix(np.array(row["predicted_increment"])[1:33]).as_rotvec())
    a,p=np.asarray(actual),np.asarray(predicted)
    am,pm=np.linalg.norm(a,axis=1),np.linalg.norm(p,axis=1)
    threshold=np.deg2rad(.5)
    visible=(am>=threshold)&(pm>=threshold)
    dot=(a[visible]*p[visible]).sum(1)/(am[visible]*pm[visible])
    return dict(decisions=len(am),missed_motion=int(((am>=threshold)&(pm<threshold)).sum()),
                false_motion=int(((am<threshold)&(pm>=threshold)).sum()),
                mean_magnitude_bias_deg=float(np.rad2deg((pm-am).mean())),
                axis_error=stats(np.rad2deg(np.arccos(dot.clip(-1,1)))))


def plots(root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors=dict(zip(MODELS,("#555555","#a45b26","#146bc0","#348766")))
    fig, axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for model in MODELS:
        path=(root/model/"production" if model in NEW else HISTORICAL/model)
        series=[(int(f.stem.split("-")[-1]),read(f)["groups"]["all"]["accum"]["mean"])
                for f in sorted(path.glob("validation-*.json"))]
        axes[0].plot(*zip(*series),color=colors[model],label=model)
        horizon=results[model]["horizon"]
        for i, labels in ((1,[str(k) for k in range(33)]),(2,[str(k) for k in (0,16,32,64,128,256,512)]+["final"])):
            points=[(key,horizon[key]["median"]) for key in labels if key in horizon]
            for_plot=[(int(key) if i==1 else labels.index(key),value) for key,value in points]
            axes[i].plot(*zip(*for_plot),color=colors[model],label=model)
            if i==2: axes[i].set_xticks(range(len(labels)),labels)
    for ax,title,xlabel,ylabel in zip(axes,("Checkpoint validation","Early held-out tracking","Full held-out tracking"),
        ("Update","Decision","Decision"),("Mean rotation error (°)","Median rotation error (°)","Median rotation error (°)")):
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
    fig.savefig(root/"rotation-curves.png",dpi=150)
    plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for model in NEW:
        a=[json.loads(l) for l in (root/model/"production/training.jsonl").read_text().splitlines()]
        for k in a[0]["losses"]:
            ax=axes[1 if k.startswith("jepa_") else 0]
            ax.plot([v["update"] for v in a],[v["losses"][k] for v in a],
                    alpha=.75,label=f"{model} {k}")
    for ax,title in zip(axes,("Physical supervision","Predictive terms")):
        ax.set(title=title,xlabel="Update",ylabel="Unweighted loss",yscale="log")
        ax.legend(fontsize="x-small",ncols=2)
    fig.savefig(root/"training-losses.png",dpi=150)
    plt.close(fig)


def report(root):
    evaluation={m:root/m/"evaluation" for m in MODELS}
    original={m:read(HISTORICAL/m/"evaluation/heldout.json") for m in ("T0","T1")}
    results={m:read(p/("heldout.json" if m in NEW else "reset-corrected.json")) for m,p in evaluation.items()}
    probes={m:read((evaluation[m] if m in NEW else HISTORICAL/m/"evaluation")/"probes.json") for m in MODELS}
    pair={}
    for earlier,later in (("T0","T0-R"),("T0-R","T2"),("T0","T2"),("T1","T2")):
        pair[f"{later} minus {earlier}"]={key:bootstrap(results[earlier]["episode_scores"],results[later]["episode_scores"],key)
                                        for key in ("accum","final")}
    mechanisms={m:error_mechanisms(results[m]["trajectory_diagnostics"]) for m in NEW}
    atomic(root/"paired-analysis.json",dict(comparisons=pair,early_trajectory_diagnostics=mechanisms))
    plots(root,results)
    lines=["# T2 predictive multimodal teacher", "",
           "T2 and T0-R use the same causal reference-conditioned online encoder and matched initial weights. "
           "T2 adds same-time masked prediction of the EMA shared latent, dense visual features and tactile features. "
           "It is a small causal adaptation inspired by V-JEPA 2.1. The historical T1 uses raw reconstruction.", "",
           "[V-JEPA 2.1 paper](https://arxiv.org/abs/2603.14482) · "
           "[Official implementation](https://github.com/facebookresearch/vjepa2/tree/main/app/vjepa_2_1)", "",
           "## Clean held-out tracking", "",
           "All rows score the original 208 episodes. Historical rows have the known reset output clamped to identity "
           "for comparison. The original numbers are cited separately below. This bank informed the experiment design, "
           "so the results are descriptive. No independent confirmatory bank was used.", "",
           "| Model | Mean | Median | P90 | Within 5° | Final median | Mean without reset | Qualified |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for m in MODELS:
        r=results[m]
        a=r["groups"]["all"]["accum"]
        gate="yes" if r.get("qualified") else "no"
        lines.append(f"| {m} | {a['mean']:.2f}° | {a['median']:.2f}° | {a['p90']:.2f}° | {a['within']['5']:.1%} "
                     f"| {r['horizon']['final']['median']:.2f}° | {r['groups']['all']['accum_no_reset']['mean']:.2f}° | {gate} |")
    lines+=["",f"Original mean errors were {original['T0']['groups']['all']['accum']['mean']:.2f}° for T0 and "
             f"{original['T1']['groups']['all']['accum']['mean']:.2f}° for T1. "
             "Reset correction removes the scoring difference at decision zero. The T0-to-T0-R comparison still includes "
             "reference conditioning, the change to reset supervision, and a newly trained run. "
             "T2 versus T0-R is the matched objective comparison.", "",
             "![Validation and held-out error curves](rotation-curves.png)", "",
             "## Paired episode differences", "",
             "Negative values favor the later model. Intervals resample complete reset-seed groups with replacement.", "",
             "| Comparison | Mean per-episode difference | 95% interval | Episodes improved | Episodes regressed |",
             "|---|---:|---:|---:|---:|"]
    for name,metrics in pair.items():
        d=metrics["accum"]
        lo,hi=d["ci95"]
        lines.append(f"| {name} | {d['mean']:+.2f}° | [{lo:+.2f}°, {hi:+.2f}°] | {d['improved']} | {d['regressed']} |")
    lines+=["","## Early, long-horizon and motion diagnostics","",
            "| Model | Median at 8 | At 16 | At 32 | At 512 | Integrated mean | Adjacent consistency mean | Increment mean |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in NEW:
        r=results[m]
        h=r["horizon"]
        d=r["motion_intervals"]
        inc=r["groups"]["all"]["increment"]["mean"]
        lines.append(f"| {m} | {h['8']['median']:.2f}° | {h['16']['median']:.2f}° | {h['32']['median']:.2f}° | "
                     f"{h['512']['median']:.2f}° | {d['integrated_absolute']['mean']:.2f}° | "
                     f"{d['adjacent_consistency']['mean']:.2f}° | {inc:.3f}° |")
    lines+=["","The held-out zero-increment baseline was 0.829° mean. Motion-bin files include the corresponding "
            "within-bin zero-motion error and both interval estimators at 4, 8 and 16 decisions. "
            "Early trajectory checks use the first 12 saved histories per model. A missed or false motion uses 0.5° "
            "as the boundary. These counts describe the sample and cannot recover a causal attribution.",""]
    for m, d in mechanisms.items():
        axis=d["axis_error"].get("median")
        axis_text=f"{axis:.1f}°" if axis is not None else "unavailable"
        lines.append(f"- {m} had {d['missed_motion']} missed motions and {d['false_motion']} false motions across "
                     f"{d['decisions']} decisions. Median axis error when both magnitudes exceeded the threshold "
                     f"was {axis_text}. Mean signed magnitude bias was {d['mean_magnitude_bias_deg']:+.3f}°.")
    lines+=["","## Masked inputs","","The same seeded causal masks apply to both new models. Entries are mean "
            "accumulated rotation error, with the change from each model's own clean result in parentheses.","",
            "| Condition | T0-R | T2 |","|---|---:|---:|"]
    for c in CONDITIONS[1:]:
        row=[]
        for m in NEW:
            d=read(evaluation[m]/f"masked-{c}.json")["groups"]["all"]["accum"]["mean"]
            clean=results[m]["groups"]["all"]["accum"]["mean"]
            row.append(f"{d:.2f}° ({d-clean:+.2f}°)")
        lines.append(f"| {c} | {' | '.join(row)} |")
    lines+=["","## Frozen readouts and feature diagnostics","","| Model | Linear accumulated mean | MLP accumulated mean | Increment mean | Position RMSE | Geometric mean |",
            "|---|---:|---:|---:|---:|---:|"]
    for m,q in probes.items():
        x=q["metrics"]
        geometry = f"{x['geometric']['mean']:.2f}°" if "geometric" in x else "—"
        lines.append(f"| {m} | {x['accum_linear']['mean']:.2f}° | {x['accum_mlp']['mean']:.2f}° | "
                     f"{x['increment']['mean']:.3f}° | {q['position_rmse_cm']:.3f} cm | {geometry} |")
    collapse=read(evaluation["T2"]/"collapse.json")
    lines+=["","| T2 feature | Matched normalized L1 | Shuffled L1 | Mean-target L1 | Target effective rank |",
            "|---|---:|---:|---:|---:|"]
    for k in ("state","visual","touch"):
        d=collapse[k]
        lines.append(f"| {k} | {d['matched']:.3f} | {d['shuffled']:.3f} | {d['mean_target']:.3f} | {d['target']['effective_rank']:.1f} |")
    pilot=read(root/"pilot-report.json")
    gradients=pilot["T2"]["gradients"][-1]
    lines+=["","The shuffled and constant comparisons test whether predictors use the matched history. Spatial feature "
            "prediction measures token preservation, while the physical heads and probes measure access to physical state. "
            "These quantities address different properties of the latent.","",
            "The last T2 pilot encoder gradient check measured unweighted norms of "
            +", ".join(f"{name} {value:.3f}" for name,value in gradients.items())
            +". The physical term includes its registered state weights. The loss and gradient records accompany the "
            "clean validation curves for assessing whether predictive learning helped the physical task.","",
            "![Physical and predictive objectives during training](training-losses.png)","","## Qualification","",
            "| Model | Median ≤3° | Within 5° ≥80% | P90 ≤10° | Explore median ≤5° | Final median ≤5° |",
            "|---|---|---|---|---|---|"]
    keys=("median_at_most_3","within_5_at_least_80pct","p90_at_most_10","exploratory_median_at_most_5","final_median_at_most_5")
    qualified=[m for m in NEW if results[m]["qualified"]]
    for m in NEW:
        lines.append(f"| {m} | "+" | ".join("pass" if results[m]["qualification"][k] else "fail" for k in keys)+" |")
    choice=min(qualified,key=lambda m:read(root/m/"production/complete.json")["best_deg"]) if qualified else None
    lines+=["",f"Candidate for independent confirmation is {choice}." if choice else "Neither new teacher qualifies for distillation.",
            "","[Paired and early-error analysis](paired-analysis.json) · [Pilot resource report](pilot-report.json) · "
            "[T0-R evaluation](T0-R/evaluation/) · [T2 evaluation](T2/evaluation/) · [Resolved configuration](resolved-config.json)",""]
    path=root/"report.md"
    pending=path.with_suffix(".pending")
    pending.write_text("\n".join(lines))
    pending.replace(path)
    atomic(root/"complete.json",dict(reported=True,qualified=qualified,recommended_for_independent_confirmation=choice))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    report(p.parse_args().output)
