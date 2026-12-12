"""Launch the matched T0-R/T2 campaign with dependency-checked Slurm stages."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from stage1_paths import ROOT as PREVIOUS, atomic, read, sha

HERE=Path("scripts/active_tactile_stage1")
ROOT=PREVIOUS.with_name("stage1-t2")
DATA=PREVIOUS/"dataset"
CONFIG=dict(dataset=str(DATA),seed=78212,lanes=16,chunk=64,
            physical_weights=dict(accum=5,increment=2,geometric=1,position=1,angular=1,linear=.5),
            jepa_weights=dict(state=1,visual_masked=.5,visual_visible=.125,tactile=.5),
            mask_probabilities=dict(spatial=.4,temporal=.3,cross_modal=.3), span_lengths=[2,4,8],
            source_references=["https://arxiv.org/abs/2603.14482","https://github.com/facebookresearch/vjepa2/tree/main/app/vjepa_2_1"])


def fit(variant, phase, updates, gpus, deps, minutes):
    path=ROOT/variant/phase
    return dict(script="reference_train",args=["--variant",variant,"--phase",phase,"--updates",updates,
        "--gpus",gpus,"--dataset",DATA,"--output",path],artifact=path/"complete.json",
        deps=deps,minutes=minutes,gpus=gpus,updates=updates)


def evaluation(variant):
    path=ROOT/variant/"evaluation"
    return dict(script="reference_eval",args=["--dataset",DATA,"--checkpoint",ROOT/variant/"production/best.pt",
        "--output",path],artifact=path/"complete.json",deps=(f"P6-{variant}",),minutes=240,gpus=1)


STAGES={
    "P3-T0-R":fit("T0-R","smoke",250,1,(),70),
    "P3-T2":fit("T2","smoke",250,2,(),100),
    "P4-T0-R":fit("T0-R","pilot",1000,1,("P3-T0-R","P3-T2"),30),
    "P4-T2":fit("T2","pilot",1000,2,("P3-T0-R","P3-T2"),35),
    "P5":dict(script="reference_workflow",args=["--pilot-gate"],deps=("P4-T0-R","P4-T2"),minutes=20,gpus=1,
              artifact=ROOT/"pilot-report.json"),
    "P6-T0-R":fit("T0-R","production",25000,1,("P5",),420),
    "P6-T2":fit("T2","production",25000,2,("P5",),330),
    "P7-P10-T0-R":evaluation("T0-R"),
    "P7-P10-T2":evaluation("T2"),
}
for variant in ("T0","T1"):
    path=ROOT/variant/"evaluation"
    STAGES[f"historical-{variant}"]=dict(script="reference_eval",
        args=["--legacy","--dataset",DATA,"--checkpoint",PREVIOUS/variant/"best.pt","--output",path],
        artifact=path/"complete.json",deps=("P6-T0-R","P6-T2"),minutes=40,gpus=1)
STAGES["P11"]=dict(script="reference_report",args=[ROOT],deps=("P7-P10-T0-R","P7-P10-T2","historical-T0","historical-T1"),
                   artifact=ROOT/"complete.json",minutes=45,gpus=1)


def verified(stage):
    config=STAGES[stage]
    marker=config["artifact"]
    if not marker.is_file(): return False
    value=read(marker)
    if "updates" in config and (value.get("updates"),value.get("gpus"))!=(config["updates"],config["gpus"]):
        raise RuntimeError(f"Incorrect update or GPU count for {stage}")
    if stage.startswith("P7") and value.get("probe_updates")!=5000:
        raise RuntimeError(f"Incorrect probe budget for {stage}")
    return True


def gate():
    report={}
    for name in ("T0-R","T2"):
        path=ROOT/name/"pilot"
        rows=[json.loads(line) for line in (path/"training.jsonl").read_text().splitlines()]
        spec=read(path/"manifest.json")
        if rows[-1]["update"]!=1000 or any(v<=0 for v in rows[-1]["peak_gpu_bytes"]):
            raise RuntimeError(f"Incomplete pilot for {name}")
        intervals=[(b["seconds"]-a["seconds"])/(b["update"]-a["update"])
                   for a,b in zip(rows,rows[1:]) if a["update"]>=100 and b["update"]-a["update"]==25]
        steady=statistics.median(intervals)
        report[name]=dict(initialization=spec["initialization"],gpus=rows[-1]["gpus"],
            seconds_per_update=steady,updates_per_second=1/steady,peak_gpu_bytes=rows[-1]["peak_gpu_bytes"],
            loader_seconds=rows[-1]["loader_seconds"],last_losses=rows[-1]["losses"],
            gradients=[r["gradient_contributions"] for r in rows if r["gradient_contributions"]],
            best_validation=read(path/"complete.json")["best_deg"])
    if report["T0-R"]["initialization"]!=report["T2"]["initialization"]:
        raise RuntimeError("Pilot initialization differs between teachers")
    t2=ROOT/"T2/pilot"
    collapse=read(t2/"collapse.json")
    if not {"state","visual","touch"}<=collapse.keys() or not (t2/"mask-preview.png").exists():
        raise RuntimeError("T2 pilot lacks masking and predictive diagnostics")
    report["collapse"]=collapse
    report["verified"]=True
    atomic(ROOT/"pilot-report.json",report)


def perform(stage):
    if verified(stage): return
    if not all(verified(dep) for dep in STAGES[stage]["deps"]):
        raise RuntimeError(f"Missing validated dependency for {stage}")
    if not read(ROOT/"dataset-manifest.json")["verified"] or not read(ROOT/"numerical-tests.json")["verified"]:
        raise RuntimeError("Data or numerical gate failed")
    path=ROOT/"stages"/f"{stage}.json"
    info=dict(job=os.environ.get("SLURM_JOB_ID"),stage=stage,
              source_sha256={p.name:sha(p) for p in HERE.glob("*.py")})
    atomic(path,dict(**info,status="running"))
    spec=STAGES[stage]
    try:
        subprocess.run([sys.executable,str(HERE/(spec["script"]+".py")),*map(str,spec["args"])],check=True)
        if not verified(stage): raise RuntimeError(f"Missing completion marker for {stage}")
    except Exception as exc:
        atomic(path,dict(**info,status="failed",error=str(exc)))
        raise
    atomic(path,dict(**info,status="complete",artifact=str(spec["artifact"])))


def submit():
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"logs").mkdir(exist_ok=True)
    if not read(ROOT/"dataset-manifest.json")["verified"] or not read(ROOT/"numerical-tests.json")["verified"]:
        raise RuntimeError("Run reference_check.py verify and check before submitting")
    inventory={k:{**v,"artifact":str(v["artifact"]),"args":list(map(str,v["args"]))} for k,v in STAGES.items()}
    atomic(ROOT/"inventory.json",inventory)
    atomic(ROOT/"resolved-config.json",dict(**CONFIG,
        environment="Isaac Sim 5.1.0",sources={p.name:sha(p) for p in HERE.glob("*.py")}))
    ledger=ROOT/"jobs.json"
    jobs=read(ledger) if ledger.exists() else {}
    active=set(subprocess.check_output(["squeue","--me","-h","-o","%i"],text=True,timeout=20).split())
    for stage,spec in STAGES.items():
        if verified(stage) or jobs.get(stage) in active: continue
        deps=[jobs[d] for d in spec["deps"] if not verified(d)]
        gpus=spec["gpus"]
        flags=["sbatch","--parsable","--partition=tron","--account=nexus",
               "--qos="+("medium" if gpus==2 else "default"),f"--gres=gpu:rtxa4000:{gpus}",
               "--cpus-per-task=4","--mem=28G",f"--time={spec['minutes']}",
               f"--job-name=ref-{stage}",f"--output={ROOT}/logs/{stage}-%j.log","--kill-on-invalid-dep=yes"]
        if deps: flags+=["--dependency=afterok:"+":".join(deps)]
        job=subprocess.check_output([*flags,str(HERE/"job.sh"),"reference_workflow","--perform",stage],text=True,timeout=20).strip().split(";")[0]
        if not job.isdigit(): raise RuntimeError(job)
        jobs[stage]=job
        atomic(ledger,jobs)
        print(stage,job,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--submit",action="store_true")
    mode.add_argument("--perform",choices=STAGES)
    mode.add_argument("--pilot-gate",action="store_true")
    a=p.parse_args()
    if a.submit: submit()
    elif a.pilot_gate: gate()
    else: perform(a.perform)
