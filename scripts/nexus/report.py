#!/usr/bin/env python3
"""Summarise one experiment of the valve pipeline (data, latent, predictor, online, eval, videos).

    python scripts/nexus/report.py                 # EXP=v1, production names
    python scripts/nexus/report.py --exp mini --eval_prefix mini_ --video_prefix mini_
    python scripts/nexus/report.py --md report.md  # also write the markdown to a file

Reads only the JSON/markdown files the stages write under $TACJEPA_WORK
(default /fs/gamma-scratch/glcai/tac_jepa_ac); pure python 3, no torch needed.
"""
import argparse
import glob
import json
import os
import sys

WORK = os.environ.get("TACJEPA_WORK", "/fs/gamma-scratch/glcai/tac_jepa_ac")
REPO = os.environ.get("TACJEPA_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int,)):
        return str(v)
    try:
        return "{:.{}f}".format(float(v), nd)
    except (TypeError, ValueError):
        return str(v)


PLACEMENT_KEY = "task.env.valvePlacementSeed="


def scene_of(d):
    """Scene of an eval JSON: (sorted overrides without the placement seed, placement seed or None)."""
    ov = list((d or {}).get("overrides") or [])
    seed = next((o[len(PLACEMENT_KEY):] for o in ov if o.startswith(PLACEMENT_KEY)), None)
    return tuple(sorted(o for o in ov if not o.startswith(PLACEMENT_KEY))), seed


def scene_text(scene):
    ov, seed = scene
    return "{}; valve placements: {}".format(" ".join(ov) if ov else "task defaults",
                                             "seed {} (held out from the data)".format(seed) if seed is not None else "default seed")


def ppo_training_scene(ckpt):
    """Scene overrides a PPO checkpoint was trained with: ``<run dir>/scene_overrides.json`` (written by
    stage_ppo_baseline); runs without the file predate scene profiles and were trained on the task defaults."""
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ckpt)))
    rec = load(os.path.join(run_dir, "scene_overrides.json"))
    ov = (rec or {}).get("overrides") or []
    return tuple(sorted(o for o in ov if not o.startswith(PLACEMENT_KEY))), os.path.basename(run_dir)


def section(lines, title):
    lines.append("")
    lines.append("## " + title)
    lines.append("")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default=os.environ.get("EXP", "v1"))
    p.add_argument("--work_dir", default=WORK)
    p.add_argument("--data_dir", default=os.environ.get("DATA_DIR"), help="default $DATA_DIR, else <work_dir>/data/valve")
    p.add_argument("--eval_prefix", default=os.environ.get("EVAL_PREFIX", ""))
    p.add_argument("--video_prefix", default=os.environ.get("VIDEO_PREFIX", ""))
    p.add_argument("--eval_dir", default=os.environ.get("EVAL_DIR"), help="default <work_dir>/runs/eval")
    p.add_argument("--md", default=None, help="also write the report to this markdown file")
    a = p.parse_args()
    w, exp = a.work_dir, a.exp
    data_dir = a.data_dir or os.path.join(w, "data", "valve")
    eval_dir = a.eval_dir
    if not eval_dir:        # experiments with a scene profile keep their evals in runs/eval_<exp>
        per_exp = os.path.join(w, "runs", "eval_{}".format(exp))
        has_runs = glob.glob(os.path.join(per_exp, "{}cem_{}*.json".format(a.eval_prefix, exp)))
        eval_dir = per_exp if has_runs else os.path.join(w, "runs", "eval")
    lines = ["# Valve pipeline report (EXP={})".format(exp)]

    # ---- data
    section(lines, "Replay buffer")
    meta = load(os.path.join(data_dir, "meta.json"))
    if meta:
        tok = meta.get("tokenizer") or {"kind": "jepa", "input_scale": meta.get("encoder_input_scale")}
        lines.append("- {}: {} envs x {} shard steps x {} shards = {} transitions, policy {}, complete {}".format(
            data_dir, meta.get("num_envs"), meta.get("shard_steps"), meta.get("num_shards"), meta.get("total_transitions"),
            meta.get("policy"), meta.get("complete")))
        lines.append("- z_tac written by encoder '{}' (gain {}); scene overrides: {}".format(
            tok.get("kind"), tok.get("input_scale"), " ".join(meta.get("overrides") or []) or "none (task defaults)"))
    else:
        lines.append("- no meta.json in {}".format(data_dir))

    # ---- valve-trained tactile encoder (ENCODER_KIND=force_jepa)
    em = load(os.path.join(w, "runs", "encoder", exp, "metrics.json"))
    if em:
        section(lines, "Tactile encoder trained on the valve shards (runs/encoder/{})".format(exp))
        fin, pr = em.get("final") or {}, em.get("probes") or {}
        lines.append("- status {} | {} steps ({:.0f} s, amp {}) | gates {}".format(
            em.get("status"), em.get("steps"), em.get("time_s") or 0, em.get("amp"), em.get("gates")))
        lines.append("- masked-prediction error on active taxels: {} with the visible context, {} with a zeroed context "
                     "(gain {}), {} with another sample's context | pooled effective rank {}".format(
                         fmt(fin.get("masked_mse_active"), 4), fmt(fin.get("zero_context_mse_active"), 4),
                         fmt(fin.get("context_gain_active"), 2), fmt(fin.get("shuffled_context_mse_active"), 4),
                         fmt(fin.get("pooled_effective_rank"), 2)))
        feats = [k for k in ("encoder", "encoder_patch_pool", "z_tac", "raw_patch") if "r2_contact__" + k in pr]
        if feats:
            lines.append("")
            lines.append("| held-out linear probe (R2) | " + " | ".join(feats) + " |")
            lines.append("|---|" + "---|" * len(feats))
            for t in ("contact", "patch_load", "valve_rot_delta"):
                lines.append("| {} | ".format(t) + " | ".join(fmt(pr.get("r2_{}__{}".format(t, k))) for k in feats) + " |")
            lines.append("")
            lines.append("(`z_tac` = the encoder that ran at collection time, absent with `--encoder none`; "
                         "`raw_patch` = raw linear baseline, not an upper bound)")

    # ---- latent
    section(lines, "Latent encoder (runs/latent/{})".format(exp))
    lm = load(os.path.join(w, "runs", "latent", exp, "metrics.json"))
    if lm:
        v = lm.get("val") or {}
        bs = (lm.get("args") or {}).get("batch_size")
        spec = lm.get("tokenizer_spec") or {"kind": "jepa", "input_scale": lm.get("encoder_input_scale")}
        lines.append("- steps {} of {} ({:.0f} s); tactile encoder '{}' (gain {}{})".format(
            lm.get("step"), lm.get("steps_scheduled"), lm.get("time_s") or 0, spec.get("kind"), spec.get("input_scale"),
            ", " + str(spec.get("ckpt")) if spec.get("ckpt") else ""))
        lines.append("- val: nce {} | nce_acc {} (chance {}) | r2_proprio {} | r2_tac {} | r2_contact {}".format(
            fmt(v.get("nce")), fmt(v.get("nce_acc")), fmt(1.0 / bs if bs else None, 4), fmt(v.get("r2_proprio")), fmt(v.get("r2_tac")), fmt(v.get("r2_contact"))))
        hist = lm.get("val_history") or []
        if len(hist) > 1:
            lines.append("- val nce_acc over training: " + ", ".join("{}:{}".format(h.get("step"), fmt(h.get("nce_acc"))) for h in hist))
    else:
        lines.append("- not trained yet")

    # ---- predictor
    section(lines, "Latent predictor (runs/predictor/{})".format(exp))
    pm = load(os.path.join(w, "runs", "predictor", exp, "metrics.json"))
    if pm:
        v = pm.get("val") or {}
        lines.append("- steps {} of {} ({:.0f} s); beats_copy_last {}".format(pm.get("step"), pm.get("steps_scheduled"), pm.get("time_s") or 0, fmt(pm.get("beats_copy_last"))))
        lines.append("")
        lines.append("| horizon k | rollout L1 | copy-last L1 |")
        lines.append("|---|---|---|")
        for k in (pm.get("horizons") or [1, 4, 8, 12]):
            lines.append("| {} | {} | {} |".format(k, fmt(v.get("roll_l1_k{}".format(k)), 5), fmt(v.get("copy_l1_k{}".format(k)), 5)))
    else:
        lines.append("- not trained yet")

    # ---- online
    section(lines, "Online fine-tuning (runs/predictor/{}/online)".format(exp))
    om = load(os.path.join(w, "runs", "predictor", exp, "online", "metrics.json"))
    if om:
        init = (om.get("initial_eval") or {})
        lines.append("")
        lines.append("| round | success | rotation deg | contact rate | exploration steps | train roll_l1 | beats copy-last |")
        lines.append("|---|---|---|---|---|---|---|")

        def ev_row(label, ev, tr):
            ev = ev or {}
            trv = (tr or {}).get("val") or {}
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                label, fmt(ev.get("success_rate")), fmt(ev.get("mean_rotation_deg"), 1), fmt(ev.get("contact_rate")),
                fmt(ev.get("mean_exploration_steps"), 1), fmt(trv.get("roll_l1"), 5), fmt((tr or {}).get("beats_copy_last"))))

        ev_row("init (offline predictor)", init.get("metrics") if isinstance(init, dict) and "metrics" in init else init, None)
        for r in om.get("rounds") or []:
            ev = r.get("eval") or {}
            ev_row(r.get("round"), ev.get("metrics") if isinstance(ev, dict) and "metrics" in ev else ev, r.get("train"))
    else:
        lines.append("- not run")

    # ---- eval table
    section(lines, "Evaluation ({}, ? envs)".format(eval_dir))
    names = ["cem_{}".format(exp), "scripted", "random", "cem_{}_zero_taxels".format(exp), "cem_{}_offline".format(exp),
             "cem_{}_noapproach".format(exp), "ppo"]
    # rotation-head planner rows (rot_head.sbatch): listed when present
    for extra in ("cem_{}_rot", "cem_{}_rot_graspho", "cem_{}_rot_zero_taxels", "cem_{}_rot_truepose"):
        if os.path.isfile(os.path.join(eval_dir, a.eval_prefix + extra.format(exp) + ".json")):
            names.append(extra.format(exp))
    lines.append("")
    lines.append("| policy | success rate | mean rotation deg | contact rate | exploration steps (first contact, successes) | steps to success | successes w/o contact | contact persistence | closed before contact | envs x steps |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    found = 0
    ref = next((x for x in (load(os.path.join(eval_dir, a.eval_prefix + n + ".json")) for n in names) if x), None)
    ref_scene = scene_of(ref)
    notes = []
    for n in names:
        d = load(os.path.join(eval_dir, a.eval_prefix + n + ".json"))
        if not d:
            lines.append("| {} | - | - | - | - | - | - | - | - | (missing) |".format(a.eval_prefix + n))
            continue
        found += 1
        mark = ""
        if scene_of(d) != ref_scene:
            mark = " (!)"
            notes.append("- (!) {} was measured on ANOTHER scene than {}: {}".format(
                a.eval_prefix + n, ref.get("name"), scene_text(scene_of(d))))
        elif (d.get("num_envs"), d.get("max_steps"), d.get("seed")) != (ref.get("num_envs"), ref.get("max_steps"), ref.get("seed")):
            mark = " (!)"
            notes.append("- (!) {} used {} envs x {} steps, seed {} ({}: {} x {}, seed {})".format(
                a.eval_prefix + n, d.get("num_envs"), d.get("max_steps"), d.get("seed"), ref.get("name"),
                ref.get("num_envs"), ref.get("max_steps"), ref.get("seed")))
        if d.get("policy") == "ppo" and d.get("ppo_checkpoint"):
            trained, run = ppo_training_scene(d["ppo_checkpoint"])
            if trained != scene_of(d)[0]:
                notes.append("- ppo: checkpoint {} was trained on {} and is evaluated here on the evaluation scene "
                             "(transfer, not a baseline trained for this scene)".format(run, " ".join(trained) if trained else "the task defaults"))
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {}x{} |".format(
            a.eval_prefix + n + mark, fmt(d.get("success_rate")), fmt(d.get("mean_rotation_deg"), 1), fmt(d.get("contact_rate")),
            fmt(d.get("mean_exploration_steps"), 1), fmt(d.get("mean_steps_to_success"), 1), fmt(d.get("successes_without_contact")),
            fmt(d.get("contact_persistence")), fmt(d.get("closed_before_contact_frac")), d.get("num_envs"), d.get("max_steps")))
    lines[lines.index("## Evaluation ({}, ? envs)".format(eval_dir))] = "## Evaluation ({}; {} of {} runs present)".format(eval_dir, found, len(names))
    for n in names[:1] + names[3:5]:
        d = load(os.path.join(eval_dir, a.eval_prefix + n + ".json"))
        if d and d.get("objective_terms"):
            t = d["objective_terms"]
            lines.append("- {} objective terms (mean of executed plans): {}".format(
                a.eval_prefix + n, ", ".join("{} {}".format(k, fmt(t[k])) for k in sorted(t))))

    if ref:
        lines.append("- scene of the evaluation ({}): {}".format(ref.get("name"), scene_text(ref_scene)))
    lines.extend(notes)

    # ---- commanded rotation (stage_eval_target)
    tfiles = sorted(glob.glob(os.path.join(eval_dir, a.eval_prefix + "cem_{}_target*.json".format(exp))))
    if tfiles:
        section(lines, "Commanded rotation: turn by X and hold ({} runs)".format(len(tfiles)))
        lines.append("| run | target deg | tol | within tol at end | reached | |err| mean / median deg | signed err deg | overshoot | undershoot | planner estimate |err| deg | estimate from | hold | held / wheel travel after hold began deg | approach pose | hand-over |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        est_seen = set()
        for f in tfiles:
            d = load(f) or {}
            # which estimator fed the planner's rot_est in THIS run (runs before 14.14 used the plan head)
            est = d.get("rot_est_source") or (d.get("policy_config") or {}).get("rot_est_source") or "head (pre-14.14)"
            hold = d.get("hold_mode") or ((d.get("policy_config") or {}).get("obj_cfg") or {}).get("hold_mode") or "plan (pre-14.14)"
            est_seen.add(est)
            lines.append("| {} | {} | {} | {} | {} | {} / {} | {} | {} | {} | {} | {} | {} | {} / {} | {} | {} |".format(
                d.get("name", os.path.basename(f)), fmt(d.get("target_angle_deg"), 0), fmt(d.get("target_tol_deg"), 0),
                fmt(d.get("target_within_tol_rate")), fmt(d.get("target_reached_rate")),
                fmt(d.get("target_abs_err_deg_mean"), 1), fmt(d.get("target_abs_err_deg_median"), 1),
                fmt(d.get("target_signed_err_deg_mean"), 1), fmt(d.get("target_overshoot_rate")),
                fmt(d.get("target_undershoot_rate")), fmt(d.get("rot_est_abs_err_deg_mean"), 1), est, hold,
                fmt(d.get("hold_rate"), 2), fmt(d.get("hold_travel_deg_median"), 1),
                d.get("approach_pose") or "-", d.get("handover") or "-"))
        if len(est_seen) > 1:
            lines.append("")
            lines.append("(!) these runs did not all use the same rotation estimate: {}".format(", ".join(sorted(est_seen))))
        lines.append("")
        lines.append("(`success rate` in the table above means \"ever turned >= 45 deg\" and does not describe these runs)")
    rm = load(os.path.join(w, "runs", "latent", exp, "latent_rot_rot_head_metrics.json"))
    if rm:
        section(lines, "Rotation head (accumulated estimate vs true wheel rotation, held-out data)")
        for key in sorted(k for k in rm if k.startswith("val_")):
            integ = (rm[key] or {}).get("integral") or {}
            if not integ:           # metrics from before the accumulated-estimate validation: per-step numbers only
                lines.append("- {}: rotation-term head per-step R2 {} | {}-step rollout R2 {} (no accumulated-estimate validation in this file)".format(
                    key[4:], fmt((rm[key] or {}).get("r2_step")), (rm[key] or {}).get("horizon", "?"), fmt((rm[key] or {}).get("r2_rollout"))))
                continue
            parts = []
            for tk in sorted((k for k in integ if k.startswith("target")), key=lambda x: float(x[6:])):
                t = integ[tk]
                if "est_never_latches" in t:    # 14.14: "never" is judged at the point where the brake hold begins
                    parts.append("{} deg: never gets to the brake point {} / true > tol past {} / short {} (n={})".format(
                        tk[6:], fmt(t.get("est_never_latches"), 2), fmt(t.get("true_past_tol_when_est_reaches"), 2),
                        fmt(t.get("true_short_tol_when_est_reaches"), 2), t.get("true_crosses_n")))
                    continue
                parts.append("{} deg: never reaches {} / true > tol past {} (n={})".format(
                    tk[6:], fmt(t.get("est_never_reaches"), 2), fmt(t.get("true_past_tol_when_est_reaches"), 2), t.get("true_crosses_n")))
            # r2_step is the head of the ROTATION TERM; the accumulated numbers belong to the estimator in use,
            # which since 14.14 can be a different head (its R2 is in r2_step_by_inputs)
            used_k = (rm.get("odometer") or {}).get("in_use") or (rm.get("odometer") or {}).get("inputs")
            r2_used = ((rm[key] or {}).get("r2_step_by_inputs") or {}).get(used_k)
            lines.append("- {}{}: rotation-term head per-step R2 {} | estimator in use{}: |err| over {} steps {} deg | {}".format(
                key[4:], " (IN-SAMPLE)" if (rm[key] or {}).get("in_sample") else "", fmt((rm[key] or {}).get("r2_step")),
                " ({}, per-step R2 {})".format(used_k, fmt(r2_used)) if r2_used is not None else "",
                integ.get("integral_steps"), fmt(integ.get("integral_abs_err_deg_mean"), 1), "; ".join(parts)))
        # 14.14: which estimator feeds the planner's rot_est, and what each input variant would give
        odo = rm.get("odometer") or {}
        groups = [k for k in sorted(rm) if k.startswith("val_") and (rm[k] or {}).get("integral_by_inputs")]
        if groups:
            used = odo.get("in_use") or (odo.get("inputs") if odo.get("inputs") not in (None, "none") else "plan_head")
            okey = "true_within_tol_when_est_reaches"
            first = next((v for k, v in rm[groups[0]]["integral_by_inputs"][used].items() if k.startswith("target")), {})
            what = ("the true wheel is within the tolerance when the estimate says \"target\"" if okey in first else
                    "the estimate enters the tolerance band while the true wheel is inside it (first 14.14 draft: favours under-reading)")
            lines.append("")
            lines.append("Estimator the rot-head stage wrote for the planner's running rotation estimate: **{}** (z = latent pair, "
                         "q = proprio pair; plan_head = the head of the rotation term).  Per target: share of the held-out "
                         "episodes crossing it in which {} (n = crossing episodes); `read` = share of the wheel motion the "
                         "estimator reads per step (fast = steps >= 6.9 deg; `-` = fewer than 50 such steps):".format(used, what))
            lines.append("")
            tks = sorted((k for k in rm[groups[0]]["integral_by_inputs"][used] if k.startswith("target")), key=lambda x: float(x[6:]))
            lines.append("| held-out data | estimator | per-step R2 | read (fast) | " + " | ".join("{} deg".format(t[6:]) for t in tks) + " | final abs err deg (median) |")
            lines.append("|---|---|---|---|" + "---|" * (len(tks) + 1))
            for g in groups:
                by = rm[g]["integral_by_inputs"]
                r2s = dict(rm[g].get("r2_step_by_inputs") or {}, plan_head=rm[g].get("r2_step"))
                for inp in ("plan_head", "z", "zq", "q"):
                    if inp not in by:
                        continue
                    lines.append("| {}{} | {}{} | {} | {} ({}) | {} | {} |".format(
                        g[4:], " (IN-SAMPLE)" if rm[g].get("in_sample") else "", inp, " (in use)" if inp == used else "", fmt(r2s.get(inp)),
                        fmt(by[inp].get("gain_moving"), 2), fmt(by[inp].get("gain_fast"), 2),
                        " | ".join("{} (n={})".format(fmt((by[inp].get(t) or {}).get(okey, (by[inp].get(t) or {}).get("stops_within_tol")), 2),
                                                      (by[inp].get(t) or {}).get("true_crosses_n")) for t in tks),
                        fmt(by[inp].get("integral_abs_err_deg_end_moved_median"), 1)))
            tr = (rm.get("val_online_all") or {}).get("train_envs")
            if tr:
                ho = rm["val_online_all"]["integral"]
                lines.append("")
                lines.append("- the estimator in use reads {} of the motion on held-out envs ({} on fast steps) but {} ({}) on the envs "
                             "it was trained on: expect the closed loop to look like the held-out numbers".format(
                                 fmt(ho.get("gain_moving"), 2), fmt(ho.get("gain_fast"), 2), fmt(tr.get("gain_moving"), 2), fmt(tr.get("gain_fast"), 2)))

    # ---- videos
    section(lines, "Videos")
    for name in ("{}cem_{}".format(a.video_prefix, exp), "{}scripted".format(a.video_prefix)):
        d = os.path.join(w, "videos", name)
        s = load(os.path.join(d, "summary.json")) or {}
        m = s.get("metrics") or {}
        mp4 = sorted(glob.glob(os.path.join(d, "*.mp4")))
        if mp4:
            lines.append("- {}: {} ({} mp4s; success {} rotation {} deg)".format(
                name, d, len(mp4), fmt(m.get("success_rate")), fmt(m.get("mean_rotation_deg"), 1)))
        else:
            lines.append("- {}: no videos yet".format(name))
    demos = sorted(glob.glob(os.path.join(REPO, "demo_videos", "*.mp4")))
    lines.append("- repo demo_videos/: " + (", ".join("{} ({:.1f} MB)".format(os.path.basename(x), os.path.getsize(x) / 1048576) for x in demos) if demos else "none"))

    text = "\n".join(lines) + "\n"
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
        print("written to", a.md, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
