"""Aggregate matched rollout differences without counting resets as training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def outcomes(path):
    e=json.loads(path.read_text())["episodes"]
    def coarse(row,t):
        return not row["dropped"] and row["final_active_error_deg"]<=t
    progress=[1-r["final_active_error_deg"]/abs(r["angle"]) for r in e if abs(r["angle"])>=5]
    return dict(n=len(e),terminal={str(t):sum(coarse(r,t) for r in e) for t in (5,10,20,30)},
                retained=sum(not r["dropped"] for r in e), strict=sum(r["strict"] for r in e),
                median_progress=float(np.median(progress)) if progress else None),e


def run(a):
    root=a.root
    output={}
    total=0
    by_arm={}
    for name in a.names:
        score, episodes=outcomes(root/"evaluation/stock"/name/"complete.json")
        output[name]=score
        if name.startswith("C7-robust"):
            arm,seed,shift=name.removeprefix("C7-robust-").split("-")
            by_arm.setdefault((arm,seed),{})[shift]=episodes
        total+=score["n"]
    contrasts={}
    rng=np.random.default_rng(984571)
    for (arm,seed), shifts in by_arm.items():
        ref=shifts["clean"]
        for key, entries in shifts.items():
            if key=="clean":
                continue
            if [r["reset_sha256"] for r in entries]!=[r["reset_sha256"] for r in ref]:
                raise RuntimeError(f"Mismatched sensor intervention resets: {arm}-{seed}-{key}")
            for label,fun in (("retention",lambda e:not e["dropped"]),
                              ("terminal_20",lambda e:not e["dropped"] and e["final_active_error_deg"]<=20)):
                delta=np.array([int(fun(y))-int(fun(x)) for x,y in zip(ref,entries)])
                draws=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
                contrasts[f"{arm}-{seed}-{key}-{label}"]=dict(change=float(delta.mean()), ci=np.quantile(draws,[.025,.975]).tolist())
    representation={}
    for seed in sorted({seed for arm,seed in by_arm}):
        base=by_arm[("acted",seed)]
        for comparison in ("shuffled","masked","scratch"):
            paired=by_arm[(comparison,seed)]
            for label in sorted(base):
                x,y=base[label],paired[label]
                if [v["reset_sha256"] for v in x]!=[v["reset_sha256"] for v in y]:
                    raise RuntimeError(f"Representation trials were not matched: {seed} {label}")
                pairs=(("terminal5",lambda e:e["terminal"]),
                       ("terminal20",lambda e:not e["dropped"] and e["final_active_error_deg"]<=20),
                       ("retained",lambda e:not e["dropped"]),
                       ("progress",lambda e:1-e["final_active_error_deg"]/e["angle"]))
                for metric,score in pairs:
                    d=np.array([float(score(a))-float(score(b)) for a,b in zip(x,y)])
                    ii=rng.integers(len(d),size=(2000,len(d)))
                    key=f"{comparison}-{label}-{metric}"
                    representation.setdefault(key,{})[seed]=dict(
                        change=float(d.mean()),ci=np.quantile(d[ii].mean(1),[.025,.975]).tolist())
    by_seed={key:dict(training_seeds=sorted(rows),mean=float(np.mean([r["change"] for r in rows.values()])),
                      seed_sd=float(np.std([r["change"] for r in rows.values()],ddof=1)),per_seed=rows)
             for key,rows in representation.items()}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_suffix(".pending")
    temp.write_text(json.dumps(dict(n=total,panels=output,paired=contrasts,acted_minus_other=by_seed),indent=2,allow_nan=False))
    temp.replace(a.output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("names",nargs="+")
    run(p.parse_args())
