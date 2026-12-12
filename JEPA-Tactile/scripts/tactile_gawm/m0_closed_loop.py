"""Fit one motor seed against frozen M0 and evaluate it on a matched SO(3) bank."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from run import publish

ROOT=Path("runs/tactile-gawm")
WORLD=ROOT/"G3/M0-84201/checkpoint.pt"
CORPUS=ROOT/"G1/offline"
OUT=ROOT/"m0-closed-loop"
MOTOR_UPDATES=10000
BANKS={"mixed":256,"haar":256,"half-turn":128,"hold":128}
EVAL_SEED=369100


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def validate_source():
    import torch

    fit=json.loads(WORLD.with_name("complete.json").read_text())
    if (fit["mode"],fit["updates"],Path(fit["checkpoint"]))!=("M0",25000,WORLD):
        raise ValueError("Expected the published 25,000-update M0 checkpoint")
    state=torch.load(WORLD,map_location="cpu",weights_only=True)
    if (state["mode"],state["updates"],state["model_config"]["information"])!=("M0",25000,"strict"):
        raise ValueError("Expected a strict-touch M0 model")
    corpus=CORPUS/"complete.json"
    meta=json.loads(corpus.read_text())
    if not meta["shards"] or not all(Path(shard["path"]).is_file() for shard in meta["shards"]):
        raise ValueError("Missing offline training shard")
    return dict(world=str(WORLD),world_sha256=sha(WORLD),corpus=str(CORPUS),corpus_manifest_sha256=sha(corpus))


def collect_score(artifact,cohort,n,head):
    result=json.loads(artifact.read_text())
    observed=(result["cohort"],result["n"],result["seed"],result["information"],result["variant"],
              Path(result["checkpoint"]),Path(result["world"]))
    expected=(cohort,n,EVAL_SEED,"strict","P0",head,WORLD)
    if observed!=expected:
        raise ValueError(f"Unexpected evaluation provenance in {artifact}")
    rows=result["episodes"]
    if len(rows)!=n or len({(r["reset_seed"],r["lane"]) for r in rows})!=n:
        raise ValueError(f"Incorrect trial count or reused resets in {artifact}")
    if any(not math.isfinite(r["final_deg"]) for r in rows):
        raise ValueError(f"Nonfinite orientation error in {artifact}")
    xyz=[k for k in ("5.0","10.0","20.0","30.0")]
    def summarize(group):
        return dict(trials=len(group),retained=sum(r["retained"] for r in group),
                    drops=sum(r["drop"] for r in group),
                    median_final_error_deg=sorted(r["final_deg"] for r in group)[len(group)//2],
                    terminal={k:sum(r["thresholds"][k]["terminal"] for r in group) for k in xyz},
                    strict={k:sum(r["thresholds"][k]["strict"] for r in group) for k in xyz})
    bins={}
    for label,lo,hi in (("0_to_30",0,30),("30_to_60",30,60),("60_to_90",60,90),
                        ("90_to_120",90,120),("120_to_150",120,150),("150_to_180",150,181)):
        group=[r for r in rows if lo<=r["target_angle_deg"]<hi]
        if group:
            bins[label]=summarize(group)
    return dict(**summarize(rows),angle_bins=bins,artifact=str(artifact))


def run(seed):
    import torch

    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expected one visible GPU per motor-head fit")
    source=validate_source()
    root=OUT/f"seed-{seed}"
    root.mkdir(parents=True,exist_ok=True)
    job=os.environ["SLURM_JOB_ID"]
    head=root/"motor/checkpoint.pt"
    training=root/"motor/complete.json"
    manifest=dict(**source,seed=seed,motor_updates=MOTOR_UPDATES,banks=BANKS,eval_seed=EVAL_SEED,
                  rollout_policy="P0 strict-touch motor head with feedback every simulator decision")
    existing=root/"manifest.json"
    if existing.exists() and json.loads(existing.read_text())!=manifest:
        raise ValueError("This seed already has a different manifest")
    publish(existing,manifest)
    ledger=root/"progress.json"
    scores={}
    def execute(stage,script,args,artifact):
        publish(ledger,dict(job=job,seed=seed,status="running",stage=stage,scores=scores))
        if artifact.exists():
            return
        with (root/f"{stage}-{job}.log").open("a") as log:
            subprocess.run([sys.executable,"scripts/tactile_gawm/"+script,*map(str,args)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        if not artifact.exists():
            raise RuntimeError(f"{stage} did not publish {artifact}")
    try:
        stage="motor"
        execute(stage,"train.py",("--world",WORLD,"--dataset",CORPUS,"--output",head.parent,
                                   "--updates",MOTOR_UPDATES,"--seed",seed),training)
        fit=json.loads(training.read_text())
        if (fit["updates"],fit["seed"],Path(fit["source_world"]),Path(fit["checkpoint"]))!=(
                MOTOR_UPDATES,seed,WORLD,head):
            raise ValueError("Motor fit has unexpected provenance or incomplete budget")
        for bank,n in BANKS.items():
            stage=bank
            directory=root/bank
            artifact=directory/"complete.json"
            execute(stage,"evaluate.py",("--world",WORLD,"--proposal",head,"--output",directory,
                     "--cohort",bank,"--trials",n,"--variant","P0","--lanes",128,"--seed",EVAL_SEED),artifact)
            scores[bank]=collect_score(artifact,bank,n,head)
        final=dict(**manifest,job=job,status="verified_complete",motor_checkpoint=str(head),
                   motor_sha256=sha(head),trials=sum(x["trials"] for x in scores.values()),
                   cohorts=scores)
        publish(root/"complete.json",final)
        publish(ledger,dict(job=job,seed=seed,status="verified_complete",scores=scores))
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.CalledProcessError) as exc:
        publish(ledger,dict(job=job,seed=seed,status="failed",stage=stage,error=str(exc),scores=scores))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(84201,84202))
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    if args.verify_only:
        print(json.dumps(validate_source(),indent=2))
    elif args.seed is None:
        parser.error("--seed is required for execution")
    else:
        run(args.seed)
