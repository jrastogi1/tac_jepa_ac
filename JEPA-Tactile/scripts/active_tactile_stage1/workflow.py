"""Run Stage 1 gates or submit the dependency-aware Slurm graph."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from stage1_paths import ROOT,atomic,read,sha

PILOT=ROOT/"pilot"
MAIN=ROOT/"dataset"
HERE=Path("scripts/active_tactile_stage1")
SCHEDULE={
 "M0-M1":("collect",["--output",PILOT,"--episodes",128,"--seed",610001],(),120),
 "M2":("data",[PILOT],("M0-M1",),60),
 "M3":("train",["--dataset",PILOT,"--output",ROOT/"smoke","--model","T1","--smoke","--updates",750],("M2",),180),
 "M4":("workflow",["--perform","M4"],("M3",),1320),
 "M5":("data",[MAIN],("M4",),240),
 "M6-T0":("train",["--dataset",MAIN,"--output",ROOT/"T0","--model","T0","--fast","--gpus",2],("M5",),1320),
 "M6-T1":("train",["--dataset",MAIN,"--output",ROOT/"T1","--model","T1","--fast"],("M5",),1320),
 "M7-M8-T0":("evaluate",["--dataset",MAIN,"--training",ROOT/"T0","--output",ROOT/"T0/evaluation"],("M6-T0","M6-T1"),360),
 "M7-M8-T1":("evaluate",["--dataset",MAIN,"--training",ROOT/"T1","--output",ROOT/"T1/evaluation"],("M6-T0","M6-T1"),360),
 "M9":("workflow",["--perform","M9"],("M7-M8-T0","M7-M8-T1"),60),
}
MARKERS={"M0-M1":PILOT/"complete.json","M2":PILOT/"validation.json","M3":ROOT/"smoke/complete.json",
         "M4":MAIN/"complete.json","M5":MAIN/"validation.json",
         **{f"M6-{k}":ROOT/k/"complete.json" for k in ("T0","T1")},
         **{f"M7-M8-{k}":ROOT/k/"evaluation/complete.json" for k in ("T0","T1")},
         "M9":ROOT/"complete.json"}
EXPECTED={"M0-M1":("episodes",128),"M2":("episodes",128),"M3":("updates",750),
          "M4":("episodes",2048),"M5":("episodes",2048),
          "M6-T0":("updates",25000),"M6-T1":("updates",25000),
          "M7-M8-T0":("probe_updates",5000),"M7-M8-T1":("probe_updates",5000),
          "M9":("reported",True)}


def verified(stage):
    p=MARKERS[stage]
    if not p.is_file():return False
    data=read(p)
    k,n=EXPECTED[stage]
    if data.get(k)!=n:
        raise RuntimeError(f"{stage} does not meet its registered budget")
    if stage.startswith("M7"):
        for f in ("heldout.json","probes.json","encoder.pt","physical-heads.pt","latent-statistics.json"):
            if not p.with_name(f).is_file():raise RuntimeError(f"Missing {f} for {stage}")
    return True


def perform(stage):
    script,arguments,deps,_=SCHEDULE[stage]
    if stage=="M6-T1" and (gpus:=os.environ.get("STAGE1_T1_GPUS")):
        arguments=[*arguments,"--gpus",gpus]
    if verified(stage):return
    if not all(verified(k) for k in deps):
        raise RuntimeError(f"{stage} prerequisites lack validated results")
    if stage=="M3":
        pilot=read(MARKERS["M2"])
        if min(pilot["image_spatial_std"])<=3 or not pilot["contact_changes"].get("explore",0):
            raise RuntimeError("Pilot views or exploratory contact variance failed")
        subprocess.run([sys.executable,str(HERE/"check.py")],check=True)
    if stage=="M4":
        pilot=read(MARKERS["M2"])
        smoke=read(MARKERS["M3"])
        initial=read(ROOT/"smoke/validation-00001.json")["groups"]["all"]["accum"]["mean"]
        if smoke["best_deg"]>=.9*initial:
            raise RuntimeError("Small-data fit did not improve accumulated-rotation error by 10%")
        project=pilot["projected_main_bytes"]
        free=shutil.disk_usage(ROOT).free
        checkpoint=Path(smoke["checkpoint"]).stat().st_size
        required=project+int(project*.10)+54*checkpoint
        capacity=dict(projected_dataset_bytes=project,checkpoint_budget_bytes=54*checkpoint,
                      free_bytes=free,required_bytes=required,verified=required<=free)
        atomic(ROOT/"capacity.json",capacity)
        if required>free:
            raise RuntimeError(f"Storage shortfall: {required} bytes required, {free} bytes free")
        script="collect"
        arguments=["--output",MAIN,"--episodes",2048,"--seed",820001]
        if read(PILOT/"environment.json")["renderer"]=="synchronized USD mesh raster":arguments.append("--raster")
    elif stage=="M9":
        report()
        return
    subprocess.run([sys.executable,str(HERE/(script+".py")),*map(str,arguments)],check=True)
    if not verified(stage):raise RuntimeError(f"{stage} did not publish its result")


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dataset=read(MAIN/"validation.json")
    results={m:read(ROOT/m/"evaluation/heldout.json") for m in ("T0","T1")}
    figure,axes=plt.subplots(1,2,figsize=(11,4))
    for m,r in results.items():
        log=[json.loads(l) for l in (ROOT/m/"training.jsonl").read_text().splitlines()]
        axes[0].plot([v["update"] for v in log],[v["loss"] for v in log],label=m)
        hz=r["horizon"]; keys=[str(n) for n in (0,16,32,64,128,256,512) if str(n) in hz]
        axes[1].plot([int(k) for k in keys],[hz[k]["median"] for k in keys],label=m)
    for ax,title in zip(axes,("Training objective","Held-out median rotation error by decision")):
        ax.set_title(title);ax.legend();ax.grid(alpha=.2)
    figure.tight_layout();figure.savefig(ROOT/"curves.png",dpi=150)
    qualified=[k for k,v in results.items() if v["qualified"]]
    best=min(qualified,key=lambda k:read(ROOT/k/"complete.json")["best_deg"]) if qualified else None
    lines=["# Stage 1 multimodal teacher","",f"Collected and validated {dataset['episodes']:,} episodes and {dataset['transitions']:,} synchronized decisions.",
           "",f"Exploration median contact-change decisions per episode {dataset['contact_changes'].get('explore')}.","",
           "| Model | Median rotation | 90th percentile | Within 5° | Final median rotation | Qualified |",
           "|---|---:|---:|---:|---:|---|"]
    for m,r in results.items():
        a=r["groups"]["all"]["accum"]
        lines.append(f"| {m} | {a['median']:.2f}° | {a['p90']:.2f}° | {a['within']['5']:.1%} | {r['horizon']['final']['median']:.2f}° | {r['qualified']} |")
    lines+=["",f"Checkpoint selected for distillation {best}." if best else "Neither teacher met the qualification criteria.",
            "", "See each evaluation directory for physical errors by collection regime, complete-horizon metrics, baselines and independent probes. RGB and privileged state labels are simulator data. The teacher takes RGB, tactile history, joint state and previous commands."]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n")
    atomic(ROOT/"complete.json",dict(reported=True,qualified=qualified,recommended=best))


def submit(existing,serial,collection_job=None):
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/"logs").mkdir(exist_ok=True)
    jobs_path=ROOT/"jobs.json"
    jobs=read(jobs_path) if jobs_path.exists() else {}
    if existing:jobs["M0-M1"]=existing
    if collection_job:jobs["M4"]=collection_job
    resolved={}
    for stage,(script,args,deps,minutes) in SCHEDULE.items():
        actual=(*deps,"M6-T0") if serial and stage=="M6-T1" else deps
        resolved[stage]=dict(command=["workflow","--perform",stage],child=[script,*map(str,args)],
            dependencies=actual,time_minutes=minutes,artifact=str(MARKERS[stage]),expected=EXPECTED[stage],
            gpus=2 if stage=="M6-T0" else 1,qos="medium" if stage=="M6-T0" else "default")
    atomic(ROOT/"inventory.json",resolved)
    atomic(ROOT/"resolved-config.json",dict(source_sha256={p.name:sha(p) for p in HERE.glob("*.py")},
                                         initial_loss_weights=dict(visual=1.,tactile=1.,accum=5.,increment=2.,
                                           geometric=1.,position=1.,angular=1.,linear=.5),serial=serial))
    active=set(subprocess.check_output(["squeue","--me","-h","-o","%i"],text=True).split())
    for stage,r in resolved.items():
        if verified(stage) or (stage=="M0-M1" and existing) or (stage=="M4" and collection_job) or jobs.get(stage) in active:continue
        dependencies=[jobs[k] for k in r["dependencies"] if not verified(k)]
        args=["sbatch","--parsable","--partition=tron","--account=nexus",f"--qos={r['qos']}",f"--gres=gpu:rtxa4000:{r['gpus']}",
              "--cpus-per-task=4","--mem=28G",f"--time={r['time_minutes']}",
              f"--job-name=stage1-{stage}",f"--output={ROOT}/logs/{stage}-%j.log"]
        if dependencies:args.append("--dependency=afterok:"+":".join(dependencies))
        jid=subprocess.check_output([*args,str(HERE/"job.sh"),*r["command"]],text=True).strip().split(";")[0]
        if not jid.isdigit():raise RuntimeError(jid)
        jobs[stage]=jid
        atomic(jobs_path,jobs)
        print(stage,jid,flush=True)
    atomic(jobs_path,jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--perform",choices=SCHEDULE)
    p.add_argument("--submit",action="store_true")
    p.add_argument("--pilot-job")
    p.add_argument("--collection-job")
    p.add_argument("--serial",action="store_true")
    a=p.parse_args()
    if a.submit:submit(a.pilot_job,a.serial,a.collection_job)
    elif a.perform:
        marker=ROOT/"stages"/f"{a.perform}.json"
        info=dict(stage=a.perform,job=os.environ.get("SLURM_JOB_ID"),
                  source_sha256={p.name:sha(p) for p in HERE.glob("*.py")})
        atomic(marker,dict(**info,status="running"))
        try:
            perform(a.perform)
        except Exception as exc:
            atomic(marker,dict(**info,status="failed",error=str(exc)))
            raise
        atomic(marker,dict(**info,status="verified_complete",artifact=str(MARKERS[a.perform])))
    else:p.error("Choose --submit or --perform")
