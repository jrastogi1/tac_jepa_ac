"""Matched budget gates and control report."""
import argparse
import json
from pathlib import Path
import statistics

from scripts.progressive_masking_lewm.offline import atomic,read

ARMS=("S0_PPO_SINGLE","J1_PPO_DDP2")
GOALS=("mixed","half-turn","haar")


def runs(root,arm):
    return {int(p.stem.split("-")[-1]):read(p) for p in sorted((root/arm/"development").glob("update-[0-9][0-9][0-9][0-9].json"))}


def skills(d):
    groups=d["summary"]["groups"]
    return {
        "terminal":statistics.mean(groups[k]["success"]["rate"] for k in GOALS),
        "reach":statistics.mean(groups[k]["strict"]["rate"] for k in GOALS),
        "error":statistics.mean(groups[k]["median_error"] for k in GOALS),
        "retention":d["summary"]["all"]["retention"]["rate"],
        "progress":statistics.mean([row["progress"] for row in d["rows"] if row["kind"] in GOALS]),
        "best":statistics.mean(row["minimum_error"] for row in d["rows"] if row["kind"] in GOALS),
        "drop":1-d["summary"]["all"]["retention"]["rate"],
        "half-turn":groups["half-turn"]["success"]["rate"],
        "haar":groups["haar"]["success"]["rate"],
    }


def qualified(d):
    g=d["summary"]["groups"]
    return all(g[name]["success"]["rate"]>=cutoff for name,cutoff in zip(GOALS,(.8,.7,.7))) and skills(d)["retention"]>=.9


def gate(root,end):
    if end==320 and not (root/"continue-320").exists():
        return
    flags={}
    for arm in ARMS:
        data=runs(root,arm)
        assert end in data and end-20 in data
        first,previous,last=[skills(data[s]) for s in (max(0,end//2),end-20,end)]
        stable=qualified(data[end-20]) and qualified(data[end])
        credible=(last["progress"]>=5 and last["retention"]>=.5 and
                  (last["progress"]-first["progress"]>=5 or first["error"]-last["error"]>=5 or
                   last["reach"]-first["reach"]>=.025 or last["terminal"]-first["terminal"]>=.02))
        if end==320:
            credible &= (previous["progress"]-first["progress"]>=3 or
                         first["error"]-previous["error"]>=3 or previous["reach"]-first["reach"]>=.02)
        flags[arm]=dict(credible=credible,stable_qualification=stable,first=first,previous=previous,last=last)
    advance=not all(x["stable_qualification"] for x in flags.values()) and any(x["credible"] for x in flags.values())
    atomic(root/f"gate-{end}.json",dict(advance=advance,arms=flags,policy="At least one arm shows credible improving manipulation. For the 640 stage the preceding evaluation also shows a trend. Stop when both arms qualify."))
    if advance:
        (root/f"continue-{end*2}").touch()


def select(root):
    for arm in ARMS:
        data=runs(root,arm)
        assert len(data)>1
        def score(step):
            m=skills(data[step])
            return qualified(data[step]),m["terminal"],m["reach"],-m["error"],m["retention"]
        best=max((s for s in data if s>0),key=score)
        atomic(root/arm/"selected.json",dict(update=best,highest=max(data),qualified_development=qualified(data[best]),
                                             stable_dev=any(qualified(data[i]) and qualified(data[j])
                                                   for i,j in zip(sorted(data),sorted(data)[1:]))))


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reference=read(root/ARMS[0]/"locked"/"privileged.json")
    rows=[("Privileged B2/G0",reference,None)]
    for arm in ARMS:
        rows.append((arm,read(root/arm/"locked"/"selected.json"),read(root/arm/"selected.json")))
    fig,axes=plt.subplots(2,4,figsize=(16,7),layout="constrained")
    keys=("terminal","reach","error","best","retention","drop","half-turn","haar")
    for arm in ARMS:
        data=runs(root,arm)
        for k,ax in zip(keys,axes.flat):
            ax.plot([s*32768 for s in data],[skills(d)[k] for d in data.values()],marker=".",label=arm)
            ax.set(title=k.replace("-"," ").capitalize(),xlabel="Global interactions")
            ax.grid(alpha=.2)
    axes.flat[0].legend()
    fig.savefig(root/"learning.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(16,7),layout="constrained")
    keys=("policy_loss","value_loss","kl","actor_grad","critic_grad","transitions_per_second","peak_cuda_bytes","explained_variance")
    for arm in ARMS:
        hist=[json.loads(l) for l in (root/arm/"training.jsonl").read_text().splitlines()]
        for k,ax in zip(keys,axes.flat):
            ax.plot([v["interactions"] for v in hist],[v[k] for v in hist],label=arm)
            ax.set(title=k.replace("_"," "),xlabel="Global interactions")
    axes.flat[0].legend()
    fig.savefig(root/"optimization.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for arm in ARMS:
        history=[json.loads(l) for l in (root/arm/"training.jsonl").read_text().splitlines()]
        elapsed=[]
        wall=0
        for row in history:
            wall+=row["collection_seconds"]+row["optimization_seconds"]
            elapsed.append(wall/3600)
        data=runs(root,arm)
        axes[0].plot([0 if s==0 else elapsed[s-1] for s in data],[skills(r)["terminal"] for r in data.values()],label=arm)
        for i,field in enumerate(("absolute_deg","geometry_deg","accumulated_deg")):
            diagnostics=sorted((root/arm/"development").glob("*.physical.json"))
            axes[1].plot([int(x.name.split("-")[1].split(".")[0])*32768 for x in diagnostics],
                         [read(x)["median"][i] for x in diagnostics],label=f"{arm} {field.removesuffix('_deg')}")
    axes[0].set(xlabel="Training hours",ylabel="Terminal success",title="Learning versus wall time")
    axes[1].set(xlabel="Global interactions",ylabel="Median angular error (°)",title="On-policy frozen readouts")
    for ax in axes: ax.legend(fontsize=6)
    fig.savefig(root/"runtime-and-representation.png",dpi=150)
    plt.close(fig)
    lines=["# Full-vision representation control qualification","",
           "Both learned arms used a frozen 5,000-update context encoder and identical global PPO batch budgets. "
           "J1 used synchronous gradient reductions across separate simulator and encoder ranks. "
           "The asymmetric critic received the native 146-dimensional observations. The actor received the latent, "
           "measured hand input, requested reset-relative rotation and elapsed time.","",
           "| Policy | Selected update | Mixed terminal | Exact half-turn terminal | Haar terminal | Hold terminal | Retention | Qualification |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm,d,selection in rows:
        m=d["summary"]["groups"]
        def rate(v,n): return f"{round(v['rate']*n)}/{n} ({v['rate']:.1%})"
        values=[rate(m[k]["success"],m[k]["n"]) for k in (*GOALS,"hold")]
        pass_all=qualified(d) and (selection is None or selection["stable_dev"])
        lines.append(f"| {arm} | {selection['update'] if selection else '—'} | "+" | ".join(values)+
                    f" | {rate(d['summary']['all']['retention'],d['summary']['all']['n'])} | {'Pass' if pass_all else 'Fail'} |")
    if not qualified(reference):
        lines.extend(["","The evaluation-only B2/G0 reference missed a manipulation gate on the locked bank. Interpret the learned-policy comparison in light of that environment reproduction result."])
    lines.extend(["","The episode JSON includes Wilson intervals, deterministic reset seeds and full per-episode metrics. "
                  "Aggregate success across arbitrary rotations does not establish per-axis or per-angle guarantees. There is one policy seed per arm. "
                  "S0 and J1 differ in representation-training mask exposure. Main-policy learning used the stock reward and finite horizon. "
                  "Simulator state and recurrent histories restart at separate Slurm training stages. Rollout boundaries within a stage preserve them.",
                  "", "[Development learning curves](learning.png) · [PPO and throughput plots](optimization.png) · "
                  "[Wall time and representation plots](runtime-and-representation.png) · [Slurm job ledger](jobs.txt)",""])
    (root/"report.md").write_text("\n".join(lines))
    atomic(root/"complete.json",dict(arms=list(ARMS),locked=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=("gate","select","report"))
    p.add_argument("--end",type=int)
    a=p.parse_args()
    if a.action=="gate": gate(a.root,a.end)
    elif a.action=="select": select(a.root)
    else: report(a.root)
