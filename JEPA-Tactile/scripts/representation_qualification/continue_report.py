"""Report corrected masking and blind rotation diagnostics."""
import sys
from pathlib import Path

from scripts.progressive_masking_lewm.offline import atomic, read
from .continue_campaign import ARMS, STEPS
from .report import compare


def main(source,root):
    for arm in ARMS:
        for path in [*(source/arm).glob("validation-*.json"),
                     *(source/arm/k for k in ("train.jsonl","config.json","complete.json"))]:
            target=root/arm/path.name
            if not target.exists():
                target.symlink_to(path)
        dest=root/"integration"/arm
        dest.mkdir(parents=True,exist_ok=True)
        target=dest/"config.json"
        if not target.exists():
            target.symlink_to(source/"integration"/arm/"config.json")
    compare(root)
    general=(root/"report.md").read_text()
    values=[read(root/f"role-{i}.json") for i in range(3)]
    lines=["", "## Protocol correction and execution", "",
           "All three original encoders reached 5,000 updates. The legacy evaluation sent fractions to an integer-quarter mask and labeled a 25% mask as blind. Training supplied integer quarters. The corrected pipeline rejects incompatible input types and archives prior evaluations as invalid. CPU tests checked both cameras, fresh blind history, RGB invariance, noncommuting rotations, half-turns and pre-action labels.",
           "",
           "The 32 previously studied recordings are development episodes. A distinct 32-episode group from the AP-JEPA offline recordings provides an additional holdout for final readout comparisons. The two groups use separate reset seeds. Native heads and the frozen probe share inputs and histories for the controlled comparison.",
           "", "## Strict blind accumulated rotation", "",
           "| Arm | Bank | R0 absolute | R1 causal symmetry | R2 increment integration | R3 direct probe | Identity |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        for bank in ("dev","holdout"):
            d=values[1][a]["4"][bank]["all"]
            lines.append(f"| {a} | {bank} | "+" | ".join(f"{d[k]['median']:.2f}°" for k in ("R0","R1","R2","R3","identity"))+" |")
    lines.extend(["","The rotation data includes time-specific identity, activity-conditioned metrics, jump and representative-switch rates, and privileged oracle variants. Oracle alignment uses simulator labels for localization only.",
                  "", "## Initial-state recovery and modality ablations", "",
                  "| Arm | Initial geometry at reset | At decision 16 | At decision 256 | Initial position RMSE at reset | At decision 256 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for a in ARMS:
        d=values[2][a]["4"]["holdout"]["matched_through_256"]
        if d["0"]["initial_geometry"] is not None:
            lines.append(f"| {a} | "+" | ".join(f"{d[t][k][m]:.2f}" for t,k,m in
              (("0","initial_geometry","median"),("16","initial_geometry","median"),("256","initial_geometry","median"),
               ("0","initial_position","rmse"),("256","initial_position","rmse")))+" |")
    lines.extend(["","Geometry is in degrees and position in millimetres. This table holds the episode population fixed through decision 256. The diagnostic JSON also includes the full survivor curves, contact-aligned values, cohort breakdowns and modality ablations.",
                  "", "## Probe adequacy and statistical comparisons", "",
                  "| Arm | Clean geometry median at 200 updates | At 800 updates | Native head |",
                  "|---|---:|---:|---:|"])
    for a in ARMS:
        d=values[0][a]["0"]
        nat=f"{d['native']['holdout']['all']['geometry']['median']:.2f}°" if "native" in d else "—"
        lines.append(f"| {a} | {d['200']['holdout']['all']['geometry']['median']:.2f}° | {d['800']['holdout']['all']['geometry']['median']:.2f}° | {nat} |")
    lines += ["","The bootstrap uses 10,000 paired resamples of episode means. It describes variation across episodes for these fitted models. The main tables use pooled-frame medians. Comparisons across masks and readouts are exploratory.","",
              "| Mask | J1 minus S0 accumulated mean, development | Holdout |","|---|---|---|"]
    boot=read(root/"bootstrap.json")
    for k,v in boot.items():
        parts=[]
        for b in ("dev","holdout"):
            d=v[b]["accumulated"]
            parts.append(f"{d['difference']:+.2f}° [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]")
        lines.append(f"| {int(k)*25}% | {' | '.join(parts)} |")
    candidates=[(values[1][a]["4"]["dev"]["all"][k]["median"],a,k) for a in ARMS for k in ("R0","R1","R2","R3")]
    _,a,k=min(candidates)
    best=values[1][a]["4"]["holdout"]["all"][k]["median"]
    lines.extend(["","## Stopping decision","",f"The leading development readout, {a} with {k}, recorded a holdout blind accumulated median of {best:.2f}°. "
              "Use the qualified AP-JEPA orientation reference and neural representations as separate experimental conditions in any later masking work. "
              "A future S1 control should expose supervised training to the same masks as J1 to distinguish masking exposure from JEPA. "
              "Retrospective estimation along replay is a diagnostic of information availability. An embodied intervention is required to test learned information acquisition.",
              "", "[Matched probes and convergence](role-0.json) · [Rotation diagnostics](role-1.json) · "
              "[Retrospective, temporal, ablation and gradient diagnostics](role-2.json) · [Bootstrap](bootstrap.json) · "
              "[Invalid historical results](invalid-mask-evaluations/INVALID.md) · [Numerical tests](numerical-tests.json)",""])
    lines.extend(["## Blind latent geometry and temporal discrimination", "",
                  "| Arm | Geometry median | Position RMSE | Matched normalized L1 | Within episode | Across episodes |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        d=values[2][arm]["4"]
        m=d.get("temporal_holdout",{})
        losses=[f"{m[key]['mean']:.4f}" if key in m else "—"
                for key in ("matched","within_episode","cross_episode")]
        lines.append(f"| {arm} | {d['holdout']['all']['geometry']['median']:.2f}° | "
                     f"{d['holdout']['all']['position']['rmse']:.2f} mm | "+" | ".join(losses)+" |")
    lines.append("")
    g=values[2]["J1"]["gradients"]
    lines.extend(["| J1 gradient group | Mean weighted JEPA / physical norm | Mean cosine | Samples |",
                  "|---|---:|---:|---:|"])
    for key,rows in g.items():
        ratio=sum(d["ratio"] for d in rows)/len(rows)
        cosine=sum(d["cosine"] for d in rows)/len(rows)
        lines.append(f"| {key.replace('_',' ')} | {ratio:.3f} | {cosine:+.3f} | {len(rows)} |")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained",sharey=True)
    horizons=("0","8","16","32","64","128","256","final")
    for ax,arm in zip(axes,ARMS):
        d=values[1][arm]["4"]["holdout"]
        for key in ("R0","R1","R2","R3","identity"):
            ax.plot(horizons,[d[t][key]["median"] for t in horizons],marker=".",label=key)
        ax.set(title=arm,xlabel="Decision",ylabel="Strict accumulated median error (°)")
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.savefig(root/"blind-rotation-readouts.png",dpi=150)
    plt.close(fig)
    lines.extend(["","[Blind rotation readout curves](blind-rotation-readouts.png)",""])
    if all((root/"reliability"/a/"complete.json").exists() for a in ("S0","J1")):
        from .reliability_report import summarize
        from .reliability import SEEDS
        lines.extend(summarize(root))
        folder=root/"reliability"/"J1"/"5000-4"
        small=read(folder/f"fit-48-{SEEDS[0]}.json")
        large=read(folder/f"fit-256-{SEEDS[0]}.json")
        def geo(fit): return fit["final"]["all"]["geometry"]["median"]
        r=values[1]["J1"]["4"]["holdout"]
        contact=values[2]["J1"]["4"]
        early_failures=[row for row in r["failure_onset"] if row["first_over_100_deg"] is not None
                        and row["first_over_100_deg"]<=8]
        switches=sum(row["symmetry_switched_at_failure"] for row in early_failures)
        lines.extend(["## Bottleneck assessment", "",
                      f"At fixed data size, extending J1's blind probe fit from 200 to 2,000 updates changed final geometry "
                      f"from {geo(small['fixed']['200']):.2f}° to {geo(small['fixed']['2000']):.2f}°. "
                      f"Growing the fit set from 48 to 256 episodes changed validation-selected final geometry from "
                      f"{geo(small['early_selected']):.2f}° to {geo(large['early_selected']):.2f}°.",
                      "",
                      f"The blind J1 development probe measured {contact['dev']['all']['geometry']['median']:.2f}° current geometry "
                      f"with tactile input and {contact['ablations']['removed']['all']['geometry']['median']:.2f}° with tactile removed. "
                      f"On the final bank, strict accumulated rotation error at decision 8 was {r['8']['R0']['median']:.2f}° using "
                      f"absolute composition, {r['8']['R1']['median']:.2f}° with causal symmetry tracking, and {r['8']['R3']['median']:.2f}° "
                      f"using the direct probe. Actual rotation from reset "
                      f"had a median of {r['8']['true_displacement']['median']:.2f}°. Of {len(early_failures)} episodes crossing 100° "
                      f"by decision 8, {switches} changed symmetry representative at the first crossing. The predicted incremental "
                      f"magnitude at decision 8 was {r['8']['incremental_magnitude']['median']:.2f}° against "
                      f"{r['8']['true_step']['median']:.2f}° of true motion. "
                      "These comparisons measure optimization, data-size and readout effects at fixed encoder weights. Remaining error "
                      "could reflect information lost by the encoder or physical ambiguity in the available observations.",
                      ""])
    lines.extend(["## J1 checkpoint comparison", "",
                  "Checkpoint minima below use development episodes only. The final checkpoint is included as a control.",
                  "", "| Metric | Mask | Best update | Best result | Update 5,000 |",
                  "|---|---:|---:|---:|---:|"])
    probes={step:read(root/"J1"/f"probes-{step:05}.json") for step in STEPS}
    for metric,stat in (("accumulated","median"),("geometry","median"),("position","rmse")):
        for mask in ("0","0.25","0.5","0.75","1"):
            scores={step:d["conditions"][mask]["context"]["mlp"]["all"][metric][stat] for step,d in probes.items()}
            best_step=min(scores,key=scores.get)
            unit="mm" if metric=="position" else "°"
            lines.append(f"| {metric} | {float(mask):.0%} | {best_step:,} | {scores[best_step]:.2f} {unit} | {scores[5000]:.2f} {unit} |")
    lines.extend(["", "[Reallocated Slurm job ledger](submission-ledger.txt)", ""])
    path=root/"report.md"
    tmp=path.with_suffix(".pending")
    tmp.write_text(general+"\n".join(lines))
    tmp.replace(path)
    atomic(root/"campaign-complete.json",dict(arms=list(ARMS),steps=list(STEPS),best_blind=[best,a,k]))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
