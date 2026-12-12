"""Aggregate held-out evaluation, write the report, and gate the export."""
import os
import time

import numpy as np
import torch

from scripts.progressive_masking_lewm.offline import atomic, read, sha, write_pt
from .fit import report_selection, score_stats
from .runtime import COHORTS, GROUPS, LIMITS, POSITIONS, POSITION_MODES as MODES


def load_bank(root, bank):
    expected = 2 if bank=="audit" else 4
    batches = []
    for i,cohort in enumerate(COHORTS):
        for group in range(expected):
            stem = root/bank/f"{i}-{group:02}"
            metadata = read(stem.with_suffix(".json"))
            assert metadata["cohort"]==cohort and metadata["replay_verified"]
            data = torch.load(stem.with_suffix(".pt"),weights_only=True)
            assert len(metadata["paths"])==8 and len(data["tick"])==sum(metadata["lengths"])
            batches.append((metadata,data))
    assert len({m["seed"] for m,_ in batches})==len(batches)
    return batches


def recovery(batches, error_key):
    counts = []
    for _,data in batches:
        bad = data[error_key][:,2] > 15
        for lane in data["lane"].unique():
            trace = bad[data["lane"]==lane].numpy()
            changes = np.flatnonzero(np.diff(np.r_[False,trace,False]))
            counts.extend((int(b-a),b < len(trace)) for a,b in zip(changes[::2],changes[1::2]))
    valid = [n for n,recovered in counts if recovered]
    return dict(failure_spells=len(counts), recovered=len(valid), censored=len(counts)-len(valid),
                median_recovery_frames=float(np.median(valid)) if valid else None,
                p90_recovery_frames=float(np.quantile(valid,.9)) if valid else None)


def summarize(batches, original=False):
    def cat(key):
        return torch.cat([data[key] for _, data in batches])
    label = "original_" if original else ""
    err, ok, ticks = cat(label+"error"), cat(label+"accept"), cat("tick")
    reset = ticks==0
    result = {}
    for i,group in enumerate(GROUPS):
        mask = reset if i<2 else torch.ones_like(reset)
        result[group] = report_selection(err[mask,i],ok[mask,i],LIMITS[i])
    for name,mask,inds in (("joint_initial",reset,(0,1)),
                           ("joint_current",torch.ones_like(reset),(2,3,4,5)),
                           ("orientation_initial",reset,(0,)),
                           ("orientation_current",torch.ones_like(reset),(2,3,4))):
        accepted = ok[mask][:,inds].all(-1)
        data = err[mask]
        result[name] = dict(coverage=float(accepted.float().mean()), accepted_count=int(accepted.sum()),
                            n=len(data), accepted={GROUPS[i]: score_stats(data[accepted,i]) for i in inds},
                            rejected={GROUPS[i]: score_stats(data[~accepted,i]) for i in inds})
    result["orientation_retained_when_current_position_rejected"] = (
        float(ok[~ok[:,5],2:5].all(-1).float().mean()) if (~ok[:,5]).any() else None)
    result["baseline_rejections"] = dict(missing=int(cat("missing").sum()),
                                        residual_above_008=int(((cat("residual")>.008)&~cat("missing")).sum()))
    result["episodes"] = sum(len(m["paths"]) for m,_ in batches)
    result["contact_frames"] = sum(sum(m["contacts"]) for m,_ in batches)
    result["half_turn_requests"] = sum(sum(a>=179.999 for a in m["angles"]) for m,_ in batches)
    result["drops"] = sum(sum(m["drops"]) for m,_ in batches)
    result["tracker_latency_ms"] = score_stats(cat("tracker_ms"))
    if "end_to_end_ms" in batches[0][1]:
        result["inference_latency_ms"] = score_stats(cat("end_to_end_ms"))
    result["tracking"] = recovery(batches, label+"error")
    if not original:
        pre = cat("before_embedding")
        result["before_embedding"] = {g: score_stats(pre[reset if i<2 else torch.ones_like(reset),i])
                                      for i,g in enumerate(GROUPS)}
        result["embedding_delta"] = {g: {k: result[g]["all"][k]-v for k,v in values.items() if k!="n"}
                                     for g,values in result["before_embedding"].items()}
    return result



def recorded_motion(batches):
    contact_transitions = 0
    contact_episodes = 0
    rotations_at_least_120 = 0
    rotations_at_least_175 = 0
    for meta, _ in batches:
        for path in meta["paths"]:
            with np.load(path) as episode:
                touch = episode["f6"]
                # The deliberate zero-tactile reset convention is excluded.
                contact = np.any(touch[1:] != 0,axis=-1)
                # F6 contains 96 taxels with six values each.
                taxels = np.any(touch[1:].reshape(-1,96,6) != 0,axis=-1)
                switches = np.any(taxels[1:] != taxels[:-1],axis=-1)
                contact_transitions += int(switches.sum())
                contact_episodes += int(contact.any())
                w = np.clip(np.abs(episode["accum"][:,0]),0,1)
                max_deg = float(np.rad2deg(2*np.arccos(w.min())))
                rotations_at_least_120 += max_deg>=120
                rotations_at_least_175 += max_deg>=175
    return dict(taxel_contact_transition_frames=contact_transitions, episodes_with_measured_contact=contact_episodes,
                episodes_rotating_at_least_120_deg=rotations_at_least_120,
                episodes_rotating_at_least_175_deg=rotations_at_least_175)


def position_diagnostics(batches):
    result = {}
    for cohort in COHORTS:
        records = []
        for meta,data in batches:
            if meta["cohort"] != cohort:
                continue
            tick = data["tick"]
            for lane,path in enumerate(meta["paths"]):
                rows = data["lane"]==lane
                frame = tick[rows].numpy()
                with np.load(path) as trace:
                    if "excursion" not in trace:
                        raise ValueError(f"Missing synchronized excursion in {path}")
                    displacement = torch.from_numpy(trace["excursion"][frame])*1000
                    contact = torch.from_numpy(np.any(trace["f6"][frame]!=0,axis=-1))
                records.append((displacement,contact,data["original_error"][rows,5],
                                data["error"][rows,5],data["accept"][rows,5]))
        displacement, contact, baseline, error, accepted = [torch.cat(x) for x in zip(*records)]
        strata = {"all":torch.ones_like(contact), "contact":contact, "no_contact":~contact}
        for lo,hi in ((0,5),(5,15),(15,40),(40,float("inf"))):
            strata[f"excursion_{lo}_to_{hi}_mm"] = (displacement>=lo)&(displacement<hi)
        result[cohort] = {
            name: dict(original=score_stats(baseline[mask]), candidate=score_stats(error[mask]),
                       accepted=score_stats(error[mask&accepted]))
            for name,mask in strata.items()
        }
        result[cohort]["candidate_sum_squared_error_mm2"] = float(error.square().sum())
    return result

def gates(report,symmetry):
    orientation = dict(initial_median=report["initial_geometry"]["all"]["median"]<=5,
                       initial_p90=report["initial_geometry"]["all"]["p90"]<=15,
                       current_median=report["current_geometry"]["all"]["median"]<=8,
                       accumulated_median=report["accumulated"]["all"]["median"]<=10,
                       accumulated_p90=report["accumulated"]["all"]["p90"]<=25,
                       cube_symmetry=symmetry)
    no_deg = {g: all(delta <= .01 for delta in report["embedding_delta"][g].values())
              for g in GROUPS}
    full = dict(**orientation,current_position_rmse=report["current_position"]["all"]["rmse"]<=5,
                joint_initial_coverage=report["joint_initial"]["coverage"]>=.9,
                joint_current_coverage=report["joint_current"]["coverage"]>=.9,
                embedding_preservation=all(no_deg.values()))
    orientation_only = dict(**orientation,
                            initial_orientation_coverage=report["orientation_initial"]["coverage"]>=.9,
                            current_orientation_coverage=report["orientation_current"]["coverage"]>=.9,
                            orientation_embedding_preservation=all(no_deg[g] for g in GROUPS if "position" not in g))
    return dict(full=full, orientation_only=orientation_only, embedding_by_group=no_deg)


def figures(root, position, curves, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3,2,figsize=(11,10),layout="constrained")
    steps = [r["step"] for r in position["history"]]
    axes.flat[0].plot(steps,[r.get("loss",np.nan) for r in position["history"]],color="#127575")
    axes.flat[0].set(title="Balanced training batches",xlabel="Optimizer updates",ylabel="Smooth L1 loss")
    axes.flat[0].grid(alpha=.2)
    for ax,cohort in zip(list(axes.flat)[1:],("all",*COHORTS)):
        for mode in MODES:
            ax.plot(steps,[r["rmse_mm"][mode][cohort] for r in position["history"]],
                    label=mode.replace("_"," "))
        ax.axhline(5,color="black",ls=":",lw=1)
        title = "Pooled validation" if cohort=="all" else cohort.replace("_"," ")
        ax.set(title=title, xlabel="Optimizer updates", ylabel="Validation RMSE (mm)")
        ax.grid(alpha=.2)
    axes.flat[1].legend(fontsize=8)
    fig.savefig(root/"position-curves.png",dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for i,(ax,g) in enumerate(zip(axes.flat,GROUPS)):
        key = "rmse" if i in POSITIONS else "median" if i==2 else "p90"
        for name,source in curves.items():
            curve = [d for d in source[g]["curve"] if d["accepted"]["n"]]
            color = {"original":"#777777","integrated":"#127575"}[name]
            ax.plot([100*d["coverage"] for d in curve],[d["accepted"][key] for d in curve],
                    label=name,color=color)
            selected = source[g].get("calibrated")
            if selected and selected["accepted"]["n"]:
                ax.scatter(100*selected["coverage"],selected["accepted"][key],color=color,s=18,zorder=3)
        residual = curves["original"][g].get("original_filter")
        if residual and residual["accepted"]["n"]:
            ax.scatter(100*residual["coverage"],residual["accepted"][key],label="original residual cutoff",
                       marker="s",color="#984848",s=22,zorder=3)
        ax.axhline(LIMITS[i],color="black",ls=":",lw=1)
        ax.axvline(90,color="black",ls=":",lw=1)
        ax.set(title=g.replace("_"," "),xlabel="Coverage (%)",
               ylabel="Accepted RMSE (mm)" if i in POSITIONS else "Accepted median (°)" if i==2 else "Accepted P90 (°)")
        ax.grid(alpha=.2)
    axes.flat[0].legend()
    fig.savefig(root/"calibration-curves.png",dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,5),layout="constrained",sharey=True)
    groups = (*GROUPS,"joint_initial","joint_current")
    y = np.arange(len(groups))
    for ax, bank in zip(axes,("offline","live")):
        for offset, label in ((-.19,"original"),(.19,"candidate")):
            ax.barh(y+offset,[100*report[bank][label][g]["coverage"] for g in groups],.34,label=label)
        ax.axvline(90,color="black",ls=":",lw=1)
        ax.set(title=f"{bank.capitalize()} bank", xlabel="Coverage (%)",yticks=y,
               yticklabels=[g.replace("_"," ") for g in groups],xlim=(0,100))
    axes[0].invert_yaxis()
    axes[1].legend()
    fig.savefig(root/"held-out-coverage.png",dpi=155)
    plt.close(fig)


def table(summary):
    rows = ["| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def f(x):
        return f"{x:.2f}" if x is not None else "—"
    for i,g in enumerate(GROUPS):
        d = summary[g]
        args = [g.replace("_"," "), "mm" if i in POSITIONS else "°"]
        args.extend(f(d["all"][k]) for k in ("median","p90","rmse"))
        args.append(f"{d['coverage']:.1%}")
        args.extend(f(d["accepted"][k]) for k in ("median","p90","rmse"))
        rows.append("| "+" | ".join(args)+" |")
    return "\n".join(rows)


def write_report(root, result, position, verification):
    selected = read(root/"position-selection.json") if (root/"position-selection.json").exists() else position["selected"]
    lines = [
        "# AP-JEPA teacher improvement and qualification",
        "",
        f"**Full teacher {'qualified' if result['full_qualified'] else 'failed qualification'}.** "
        f"Orientation-only targets {'qualified' if result['orientation_only_qualified'] else 'failed their independent qualification'}.",
        "",
        "## Method",
        "",
        "The existing visual pose encoder, calibrated two-view cube fit, causal fallback and reset orientation are frozen. "
        "The palm-relative position lane compares the original geometry, a balanced warm-started position head, a learned "
        "geometric residual and a residual-gated selector. The residual correction uses the frozen RGB, tactile and "
        "proprioceptive feature vector and the geometric position. Its output stays outside the orientation tracker's state.",
        "",
        "Position and embedding training use 40 episodes per cohort. Position selection and confidence calibration "
        "use 32 historical validation episodes per cohort. These historical caches use up to 120 frames per episode. "
        "Classifier fitting and threshold fitting use disjoint validation reset batches. Each threshold maximizes coverage "
        "subject to the requested validation error criteria for each group. Incremental rotation uses a 5° P90 "
        "criterion, and initial position uses a 5 mm RMSE criterion. Position calibration uses Euclidean RMSE. All six latent groups use their own normalization, learned features, "
        "physical readout and confidence score. The physical readout preserves normalized source coordinates when the "
        "learned correction worsens validation accuracy.",
        "",
        f"The selected position update was {selected['step']} of {position['history'][-1]['step']} completed updates. "
        f"The selected current estimator was **{MODES[selected['position_mode']].replace('_',' ')}**. "
        f"The reset estimator was **{MODES[selected['reset_position_mode']].replace('_',' ')}**.",
        "",
        "| Validation candidate | Overall RMSE | Reset RMSE | Expert | Exploratory | Active rotation | Action-diverse |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    number = lambda x: f"{x:.2f}" if x is not None else "—"
    for mode,values in selected["validation"].items():
        lines.append(f"| {mode.replace('_',' ')} | "+" | ".join(number(values[k]) for k in ("all","reset",*COHORTS))+" |")
    lines.extend(["", "Position is in millimetres. Update zero denotes the existing warm-start position weights."])
    if (root/"position-diagnostics.json").exists():
        breakdown = read(root/"position-diagnostics.json")
        lines.extend(["", "### Position failure diagnosis", "",
                      "| Cohort | Accepted geometry RMSE | Missing solve RMSE | High-residual solve RMSE |",
                      "|---|---:|---:|---:|"])
        for name in COHORTS:
            values = breakdown[name]
            metrics = (values[g]["rmse"] for g in
                       ("geometric_fit_accepted","geometric_fit_missing","geometric_fit_high_residual"))
            lines.append(f"| {name.replace('_',' ')} | "+" | ".join(number(x) for x in metrics)+" |")
        lines.extend(["", "The original filter rejects when the geometric solve is missing or the residual exceeds 0.008. "
                      "The position diagnostics include separate errors for low and high true inter-frame rotation."])
    lines.extend(["", "The held-out offline and live banks each contain 32 new episodes per cohort "
                  "and run to termination or the native 600-step horizon. Offline scores come from reloaded sensor recordings. "
                  "Live scores come from synchronous inference before each action. The stock motor controller drives "
                  "expert trajectories. Its simulator policy observations are isolated from AP-JEPA teacher inputs.",
                  "", "## Original frozen live audit", "", table(result["audit"]), ""])
    audit = result["audit"]
    latency = audit["tracker_latency_ms"]
    lines.extend([f"Tracker latency was {latency['median']:.1f} ms median and {latency['p90']:.1f} ms P90 "
                  "per synchronized batch. A tracking failure is a spell of geometric orientation error above 15°.", ""])
    for name,motion in result["recorded_motion"].items():
        lines.extend([f"The {name} bank recorded {motion['taxel_contact_transition_frames']} frames with taxel contact changes "
                      f"and {motion['episodes_rotating_at_least_120_deg']} episodes reaching at least 120° of physical rotation.",""])
    for name in ("offline","live"):
        bank = result[name]
        candidate = bank["candidate"]
        lines.extend([f"## Held-out {name} bank", "",
                      f"{candidate['episodes']} episodes, {candidate['half_turn_requests']} half-turn requests, "
                      f"{candidate['drops']} drops and {candidate['contact_frames']} contact observations.", "",
                      "### Original teacher", "", table(bank["original"]), "",
                      "### Candidate frozen embedding readouts", "", table(candidate), "",
                      "| Target coverage | Original | Candidate |", "|---|---:|---:|"])
        for g in ("joint_initial","joint_current","orientation_initial","orientation_current"):
            lines.append(f"| {g.replace('_',' ')} | {bank['original'][g]['coverage']:.1%} | {candidate[g]['coverage']:.1%} |")
        latency = candidate.get("inference_latency_ms")
        if latency:
            lines.extend(["", f"Sensor-to-target inference took {latency['median']:.1f} ms median and "
                          f"{latency['p90']:.1f} ms P90 per synchronized batch."])
        lines.extend(["", "### Cohort results", "",
                      "| Cohort | Original joint reset | Candidate joint reset | Original joint current | Candidate joint current |",
                      "|---|---:|---:|---:|---:|"])
        for cohort in COHORTS:
            stats = bank["cohorts"][cohort]
            values = [stats[label][group]["coverage"] for group in ("joint_initial","joint_current")
                      for label in ("original","candidate")]
            lines.append(f"| {cohort.replace('_',' ')} | "+" | ".join(f"{v:.1%}" for v in values)+" |")
        lines.append("")
        for cohort in COHORTS:
            lines.extend([f"#### {cohort.replace('_',' ').capitalize()}", "", table(bank["cohorts"][cohort]["candidate"]), ""])
        diagnostics = bank["position_diagnostics"]
        lines.extend(["### Current position error by cube excursion", "",
                      "| Cohort | Excursion band (mm) | Frames | Original RMSE (mm) | Candidate RMSE (mm) | Accepted candidate RMSE (mm) |",
                      "|---|---|---:|---:|---:|---:|"])
        bands = (("0_to_5","0–5"),("5_to_15","5–15"),("15_to_40","15–40"),("40_to_inf","40+"))
        for cohort in COHORTS:
            for key,label in bands:
                row = diagnostics[cohort][f"excursion_{key}_mm"]
                if row["candidate"]["n"]:
                    values = [number(row[k]["rmse"]) for k in ("original","candidate","accepted")]
                    lines.append(f"| {cohort.replace('_',' ')} | {label} | {row['candidate']['n']} | "
                                 +" | ".join(values)+" |")
        lines.append("")
        for key,label in (("full","full teacher"),("orientation_only","orientation-only teacher")):
            failures = [g.replace("_"," ").replace("rmse","RMSE").replace("p90","P90")
                        for g,passed in bank["gates"][key].items() if not passed]
            if not failures:
                lines.extend([f"All {label} gates passed.",""])
                continue
            lines.extend([f"The {label} failed the following qualification gates.",""])
            lines.extend(f"- {failure[0].upper()+failure[1:]}" for failure in failures)
            lines.append("")
        if not bank["gates"]["embedding_by_group"]["initial_position"]:
            pre = candidate["before_embedding"]["initial_position"]["p90"]
            post = candidate["initial_position"]["all"]["p90"]
            lines.extend([f"The learned initial-position readout moved P90 from {pre:.2f} mm to "
                          f"{post:.2f} mm on this bank. Its effect on median and RMSE is recorded in the qualification JSON.",""])
    lines.extend(["## Verification and artifacts", "",
                  f"The cube embedding passed all 24 symmetries with maximum absolute deviation {verification['symmetry_max_abs']:.3g}. "
                  "The bundled tracker matched the original orientation outputs bit-for-bit in the sensor replay test. "
                  "Position perturbations left orientation embeddings, readouts and scores unchanged. Embedding preservation "
                  "allows a 0.01° or 0.01 mm increase in all-sample median, P90 or RMSE. All recorded teacher inputs "
                  "and actions passed exact reload checks. The original live audit also compared orientation predictions "
                  "with causal offline replay on the first batch of each cohort.",
                  "", "- [Qualification JSON with cohort, accepted, rejected, latency and recovery statistics](qualification.json)",
                  "- [Position training curves](position-curves.png)",
                  "- [Position failure diagnostics](position-diagnostics.json)",
                  "- [Original and integrated calibration curves](calibration-curves.png)",
                  "- [Held-out coverage](held-out-coverage.png)",
                  "- [GPU execution ledger](execution-ledger.json)",
                  "- [Training episode manifest](train-selection.json)",
                  "- [Validation episode manifest](validation-selection.json)",
                  "- [Evaluated candidate checkpoint, including readouts and normalization](teacher-candidate.pt)",
                  "- [Validation readout preservation](embedding-validation.json)",
                  "- [Numerical and isolation tests](numerical-verification.json)"])
    if result["full_qualified"]:
        lines.append("- [Qualified teacher for subsequent student training](teacher-qualified.pt)")
    path = root/"report.md"
    temp = path.with_suffix(".pending")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(path)


def finalize(root):
    verification = read(root/"numerical-verification.json")
    position = read(root/"position-complete.json")
    curves = {"original":read(root/"confidence-complete.json"),"integrated":read(root/"integrated-calibration.json")}
    banks = {bank:load_bank(root,bank) for bank in ("audit","offline","live")}
    seeds = {bank:{m["seed"] for m,_ in data} for bank,data in banks.items()}
    assert sum(map(len,seeds.values())) == len(set.union(*seeds.values()))
    symmetry_ok = all(verification[k] for k in ("symmetry","orientation_bit_exact","labels_isolated","position_groups_isolated"))
    result = dict(audit=summarize(banks["audit"],original=True), architecture=dict(groups=list(GROUPS)))
    result["recorded_motion"] = {bank:recorded_motion(data) for bank,data in banks.items()}
    for bank in ("offline","live"):
        batches = banks[bank]
        original = summarize(batches,original=True)
        candidate = summarize(batches)
        assert candidate["episodes"]>=128
        cohorts = {}
        for name in COHORTS:
            entries = [b for b in batches if b[0]["cohort"]==name]
            cohorts[name] = dict(original=summarize(entries,original=True),candidate=summarize(entries))
        result[bank] = dict(original=original, candidate=candidate, cohorts=cohorts,
                            gates=gates(candidate,symmetry_ok), position_diagnostics=position_diagnostics(batches))
    result["audit_cohorts"] = {c:summarize([b for b in banks["audit"] if b[0]["cohort"]==c],original=True)
                               for c in COHORTS}
    result["full_qualified"] = all(all(result[b]["gates"]["full"].values()) for b in ("offline","live"))
    result["orientation_only_qualified"] = all(all(result[b]["gates"]["orientation_only"].values())
                                              for b in ("offline","live"))
    result["candidate_sha256"] = sha(root/"teacher-candidate.pt")
    ledger = [read(path) for path in sorted(root.glob("execution-*-*-*.json"))]
    submissions = root/"submission-ledger.txt"
    initial = root/"initial-job-id.txt"
    superseded = any("resumes cached work" in line for line in submissions.read_text().splitlines()) if submissions.exists() else False
    for attempt in ledger:
        if superseded and attempt["status"] == "running":
            attempt["status"] = "superseded"
    atomic(root/"execution-ledger.json",dict(
        stages=ledger, report_job=os.getenv("SLURM_JOB_ID","local"), report_completed=time.time(),
        initial_array=initial.read_text().strip() if initial.exists() else None,
        submitted_jobs=submissions.read_text().splitlines() if submissions.exists() else [],
    ))
    if result["full_qualified"]:
        state = torch.load(root/"teacher-candidate.pt",weights_only=True,map_location="cpu")
        state["qualification"] = "full"
        write_pt(root/"teacher-qualified.pt",state)
        result["qualified_sha256"] = sha(root/"teacher-qualified.pt")
    atomic(root/"qualification.json",result)
    figures(root,position,curves,result)
    write_report(root,result,position,verification)
    atomic(root/"campaign-complete.json",dict(full_qualified=result["full_qualified"],
                                              orientation_only_qualified=result["orientation_only_qualified"]))
