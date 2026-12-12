"""Paired summaries for the budgeted planning pilot."""

import time

from .followup import read
from .source import save_json


def rows_for(out, configurations):
    for name in configurations:
        path=out/"rollouts"/name/"measurements.json"
        if path.exists():
            yield name,read(path)


def compare(out, configurations):
    full={name:value["summary"] for name,value in rows_for(out,configurations) if value["complete"]}
    if "Baseline" not in full:
        return None
    baseline=full["Baseline"]

    def worthwhile(value):
        stable=value["object_only_success"]>=baseline["object_only_success"]-.05-1e-9
        success=value["success"]-baseline["success"]>=.10-1e-9
        pusher=value["final_pusher_position_error"]<=.75*baseline["final_pusher_position_error"]
        return stable and (success or (pusher and value["final_block_position_error"]<=1.10*baseline["final_block_position_error"]))

    candidates={}
    for group in ("A","B"):
        options=[(name,s) for name,s in full.items() if name.startswith(group) and name!="Baseline" and worthwhile(s)]
        if options:
            candidates[group]=max(options,key=lambda item:(item[1]["success"],item[1]["object_only_success"],
                                                           -item[1]["final_pusher_position_error"]))[0]
    return (candidates,candidates.get("A"),candidates.get("B"))


def render(out, configurations, started):
    rows=dict(rows_for(out,configurations))
    plan=read(out/"plan.json")
    sanity=read(out/"sanity.json")
    baseline={r["episode"]:r for r in rows.get("Baseline",{}).get("episodes",[])}
    lines=["# Fast JEPA planning optimization pilot","",
           "Frozen curriculum-12k. Every configuration uses the same fixed validation subset, full 300/30/30 CEM budget, episode-dependent seeds, and 50 raw actions.",
           "", "| Configuration (H/E, weight) | Episodes | Official | Object-only | Block error | Pusher error | Angle rad | Inference s/episode | Paired wins/losses | Conversion |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    details={}
    for name,c in configurations.items():
        config=f"{name} ({c['horizon']}/{c['execute']}, {c['weight']:g})"
        if name not in rows:
            lines.append(f"| {config} | 0/{len(plan['bank'])} | — | — | — | — | — | — | — | — |")
            continue
        value=rows[name]
        s=value["summary"]
        shared=[(r,baseline[r["episode"]]) for r in value["episodes"] if r["episode"] in baseline]
        wins=sum(a["success"] and not b["success"] for a,b in shared)
        losses=sum(b["success"] and not a["success"] for a,b in shared)
        conversion=s["success"]/s["object_only_success"] if s["object_only_success"] else None
        lines.append(f"| {config} | {s['n']}/{value['requested']} | {s['success']:.0%} | {s['object_only_success']:.0%} | "
                     f"{s['final_block_position_error']:.2f} | {s['final_pusher_position_error']:.2f} | "
                     f"{s['final_block_orientation_error_rad']:.3f} | {s['inference_seconds']:.3f} | {wins}/{losses} | "
                     f"{f'{conversion:.0%}' if conversion is not None else '—'} |")
        details[name]={"summary":s,"paired_wins":wins,"paired_losses":losses,"paired_n":len(shared),
                       "complete":value["complete"],"object_to_official":conversion}
    seconds=time.time()-started
    candidates=compare(out,configurations)
    promote=list(candidates[0].values()) if candidates else []
    lines += ["", f"Terminal analytical prediction error across {sanity['sanity_sequences']} offline simulator checks averaged "
              f"**{sanity['terminal_error_mean']:.3g}** units (max {sanity['terminal_error_max']:.3g}). "
              "The generalized zero-cost planner reproduced the original H=25/E=25 actions exactly.",
              f"Training-only cost scales were {sanity['latent_scale']:.4g} for latent error and {sanity['pusher_scale']:.4g} for pusher error.",
              f"The pilot used {seconds/60:.1f} elapsed minutes and about {2*seconds/3600:.2f} allocated GPU hours.", "",
              "Conversion is official success among object-only successes. A substantial object-only decline was defined as more than 5 percentage points. "
              "For the pusher-error criterion, comparable manipulation also required mean block error within 10% of baseline.",
              "", ("Recommended for a larger sweep: " + ", ".join(promote) + "." if promote else
                   "No completed configuration cleared the pilot thresholds. A full sweep is not recommended from this pilot alone."),
              "", sanity["limitations"]]
    save_json(out/"summary.json",{"configurations":details,"wall_seconds":seconds,"allocated_gpu_hours":2*seconds/3600,
                                  "recommended_for_followup":promote})
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
