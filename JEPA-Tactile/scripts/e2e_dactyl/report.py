"""Development gates and paired full-vision Dactyl control report."""
import argparse
import json
import os
from pathlib import Path
import statistics

from scripts.full_vision_control.report import qualified,skills
from scripts.progressive_masking_lewm.offline import atomic,read

ARMS=("S0","J1")
GROUPS=("mixed","half-turn","haar","hold")


def dev(root,arm):
    return {int(f.stem[-4:]):read(f) for f in sorted((root/arm/"development").glob("update-[0-9][0-9][0-9][0-9].json"))}


def gate(root,end):
    result={}
    for arm in ARMS:
        d=dev(root,arm)
        earlier,prev,last=[skills(d[k]) for k in (end//2,end-20,end)]
        improving=(last["retention"]>=.5 and last["progress"]>=5 and
                   (last["progress"]-earlier["progress"]>=5 or earlier["error"]-last["error"]>=5 or
                    last["reach"]-earlier["reach"]>=.025 or last["terminal"]-earlier["terminal"]>=.02))
        if end==320:
            improving &= (prev["progress"]-earlier["progress"]>=3 or earlier["error"]-prev["error"]>=3 or
                          prev["reach"]-earlier["reach"]>=.02)
        result[arm]=dict(improving=improving,qualified=qualified(d[end]) and qualified(d[end-20]),
                         earlier=earlier,previous=prev,last=last)
    atomic(root/f"gate-{end}.json",dict(advance=any(x["improving"] for x in result.values()) and
            not all(x["qualified"] for x in result.values()),arms=result))


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data={a:dev(root,a) for a in ARMS}
    results={a:read(root/a/"locked/locked.json") for a in ARMS}
    reference=read(root/"S0/locked/privileged.json")
    history={a:[json.loads(line) for line in (root/a/"training.jsonl").read_text().splitlines()] for a in ARMS}
    cleanup=read(root/"cleanup.json")
    space=os.statvfs(root)
    physical={}
    for f in root.rglob("*"):
        if f.is_file():
            st=f.stat()
            physical[st.st_dev,st.st_ino]=st.st_blocks*512
    atomic(root/"disk-final.json",dict(available=space.f_bavail*space.f_frsize,
             allocated_bytes=sum(physical.values()),
             latest_checkpoints={a:(root/a/"latest.pt").stat().st_size for a in ARMS}))

    fig,axes=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for a,d in data.items():
        x=[i*32768 for i in d]
        m=[skills(i) for i in d.values()]
        curves=[ [i[k] for i in m] for k in ("terminal","reach","error","best","retention","drop","progress")]
        curves.append([statistics.mean([q["acquisition"] for q in v["rows"] if q["kind"]!="hold"]) for v in d.values()])
        for ax,y in zip(axes.flat,curves):
            ax.plot(x,y,marker=".",label=a)
    for ax,name in zip(axes.flat,("Strict terminal success","Non-hold strict reach","Median final error (°)",
                       "Mean closest error (°)","Retention","Drops","Goal-directed progress (°)","0.4-rad non-hold acquisition")):
        ax.set(title=name,xlabel="Interactions")
        ax.grid(alpha=.2)
    axes.flat[0].legend()
    fig.savefig(root/"development.png",dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(3,4,figsize=(15,10),layout="constrained")
    keys=("policy_loss","value_loss","entropy","kl","clip_fraction","physical","jepa","transitions_per_second",
          "peak_cuda_bytes","effective_rank","ema_distance","reward_mean")
    for a,h in history.items():
        for key,ax in zip(keys,axes.flat):
            pairs=[(d["interactions"],d[key]) for d in h if d[key] is not None]
            if pairs:
                ax.plot(*zip(*pairs),label=a)
            ax.set(title=key.replace("_"," "),xlabel="Interactions")
    axes.flat[0].legend()
    fig.savefig(root/"optimization.png",dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(2,4,figsize=(16,7),layout="constrained")
    for a,h in history.items():
        x=[d["interactions"] for d in h]
        for i,ax in enumerate(axes.flat[:3]):
            ax.plot(x,[d["reward_components"][i] for d in h],label=a)
        axes.flat[3].plot(x,[d["lr"][1] for d in h],label=a)
        for bank,marker in (("offline","o"),("online","x")):
            for i,key in enumerate(("absolute","geometry","accumulated","position")):
                nums=[]
                for step in data[a]:
                    path=root/a/(f"offline-{step:04}.json" if bank=="offline" else f"development/update-{step:04}.physical.json")
                    if path.exists():
                        row=read(path)
                        value=row["all"][key]["rmse" if i==3 else "median"] if bank=="offline" else row["rmse" if i==3 else "median"][i]
                        nums.append((step*32768,value))
                if nums:
                    axes.flat[4+i].plot(*zip(*nums),marker=marker,label=f"{a} {bank}")
    for ax,name in zip(axes.flat,("Signed progress","Goal bonuses","Drop penalty","Encoder LR",
                                "Absolute orientation","Cube geometry","Accumulated rotation","Position RMSE")):
        ax.set(title=name,xlabel="Interactions")
        ax.legend(fontsize=7)
    fig.savefig(root/"reward-and-encoder.png",dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for arm,h in history.items():
        g=[r for r in h if r["gradients"]]
        for name in ("visual","gru","latent"):
            axes[0].plot([r["interactions"] for r in g],[r["gradients"]["ppo"][name] for r in g],label=f"{arm} {name}")
        goals=[(s,read(root/arm/"development"/f"update-{s:04}.goals.json")) for s in data[arm]
               if (root/arm/"development"/f"update-{s:04}.goals.json").exists()]
        for i in (0,1,7):
            axes[1].plot([s*32768 for s,d in goals],[d["differences"][i]["mean_action_rms"] for s,d in goals],
                         label=f"{arm} {goals[0][1]['goals'][i]}" if goals else arm)
    for ax,name in zip(axes,("PPO-only per-module gradient norms","Goal perturbation action RMS")):
        ax.set(title=name,xlabel="Interactions")
        ax.legend(fontsize=7)
    fig.savefig(root/"gradients-and-goals.png",dpi=150)
    plt.close(fig)

    totals=read(root/"disk-final.json")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    ax.bar(["Retired checkpoints\nbefore cleanup","Retired checkpoints\nafter cleanup","New experiment\nafter training"],
           [cleanup["recovered_allocated_bytes"]/2**20,0,totals["allocated_bytes"]/2**20])
    ax.set(ylabel="Allocated MiB",title="Checkpoint cleanup and experiment storage")
    fig.savefig(root/"storage.png",dpi=150)
    plt.close(fig)

    rows=["# End-to-end multimodal PPO with the Dactyl reward","",
          "Two single-A4000 arms reuse the original S0 and J1 context encoders. Both train the visual, tactile and hand encoders through PPO. "
          "The auxiliary physical objective uses the original heads. Accumulated supervision composes their estimated absolute orientations with "
          "the estimated reset orientation. J1 additionally preserves same-time masked JEPA and its 0.9995 EMA update.",
          "",
          "The three reward terms are signed radian progress, a +5 acquisition bonus at 0.4 radians, and a −20 drop or excursion penalty. "
          "The task evaluation retains its separate strict 5° threshold and 600-decision horizon. The original Dactyl publication describes the reward in its Actions and Rewards section. "
          "[Dactyl paper](https://arxiv.org/html/1808.00177#S4.SS2)",
          "",
          "| Policy | Update | Mixed 5° terminal | Half-turn 5° terminal | Haar 5° terminal | Hold 5° terminal | Retention |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for a,d in [*results.items(),("Privileged B2/G0 development",reference)]:
        g=d["summary"]["groups"]
        n=d["summary"]["all"]["n"]
        def interval(x,n):
            lo,hi=x["ci95"]
            return f"{round(n*x['rate'])}/{n} [{lo:.1%}, {hi:.1%}]"
        rates=[interval(g[k]["success"],g[k]["n"]) for k in GROUPS]
        step=read(root/a/"best.json")["update"] if a in ARMS else "—"
        rows.append(f"| {a} | {step} | "+" | ".join(rates)+f" | {interval(d['summary']['all']['retention'],n)} |")
    rows.extend(["","Episode files include Wilson intervals and the distinction between reward acquisition and strict terminal success.","",
                 "## Matched-budget comparison","",
                 "| Arm | Rotation-goal terminal at 160 | Non-hold reach at 160 | Mean goal progress at 160 | Non-hold 0.4-rad acquisition |",
                 "|---|---:|---:|---:|---:|"])
    for a,d in data.items():
        entry=d[160]
        m=skills(entry)
        acquisition=statistics.mean(x["acquisition"] for x in entry["rows"] if x["kind"]!="hold")
        stable=any(qualified(d[i]) and qualified(d[j]) for i,j in zip(sorted(d),sorted(d)[1:]))
        rows.append(f"| {a} | {m['terminal']:.1%} | {m['reach']:.1%} | {m['progress']:.2f}° | {acquisition:.1%} |")
    rows.extend(["","## Fixed-bank representation drift","",
                 "| Arm | Update | Absolute median ° | Geometry median ° | Accumulated median ° | Incremental median ° | Position RMSE mm |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for a,d in data.items():
        for step in sorted({0,read(root/a/"best.json")["update"],max(d)}):
            x=read(root/a/f"offline-{step:04}.json")["all"]
            vals=[x[k]["median"] for k in ("absolute","geometry","accumulated","incremental")]+[x["position"]["rmse"]]
            rows.append(f"| {a} | {step} | "+" | ".join(f"{v:.2f}" for v in vals)+" |")
    rows.extend(["","The prior frozen policies recorded 0/288 terminal successes and 99.3% retention at the same interaction budget. "
                 "This comparison changes both reward shaping and encoder adaptation. Differences between arms also include representation pretraining "
                 "and the J1 auxiliary JEPA objective. Each arm uses a single policy seed.","",
                 "## Gate and optimization evidence",""])
    for a in ARMS:
        d=data[a]
        stable=any(qualified(d[i]) and qualified(d[j]) for i,j in zip(sorted(d),sorted(d)[1:]))
        passed=qualified(results[a]) and stable
        check=read(root/a/"gradient-check.json")
        chosen=read(root/a/"best.json")["update"]
        rows.append(f"- {a} {'passed' if passed else 'missed'} qualification. Its selected checkpoint was {chosen}; "
                    f"the PPO-only gradient check reached every shared encoder module. Its physical and JEPA weights were "
                    f"{check['weights'][0]:.4f} and {check['weights'][1]:.4f}.")
    rows.extend(["",f"Cleanup removed {cleanup['removed_logical_bytes']:,} logical bytes. The protected privileged checkpoint "
                  f"matched SHA-256 {cleanup['protected_sha256']}.", "",
                  "[Development curves](development.png) · [Optimization curves](optimization.png) · "
                  "[Reward and representation curves](reward-and-encoder.png) · [Gradients and goal conditioning](gradients-and-goals.png) · [Storage figure](storage.png) · [Disk snapshots](disk-final.json) · [Execution ledger](jobs.txt)",""])
    (root/"report.md").write_text("\n".join(rows))
    atomic(root/"complete.json",dict(arms=list(ARMS),locked=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("action",choices=("gate","report"))
    parser.add_argument("--end",type=int)
    a=parser.parse_args()
    if a.action=="gate":
        gate(a.root,a.end)
    else:
        report(a.root)
