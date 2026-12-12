"""Run the immutable goal-control inventory on one scheduler-visible GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"four_workstreams_v2"))
from run_stream import atomic, sha

STATES={"verified_complete","conditional_extension_not_justified"}


def measure(stage,path,command=None):
    if stage["unit"]=="updates" and path.suffix==".pt":
        return torch.load(path,map_location="cpu",weights_only=True)["training_steps"]
    result=json.loads(path.read_text())
    unit=stage["unit"]
    if unit=="trials":
        rows=result["episodes"]
        if len(rows)!=stage["planned_budget"]:
            raise ValueError(f"Expected exactly {stage['planned_budget']} trials, got {len(rows)}")
        return len(rows)
    if unit=="updates":
        return result["updates"]-result.get("resumed_from",0)
    if unit=="decisions":
        total=result["decisions"]
        if command and "--resume" in command:
            source=command[command.index("--resume")+1]
            start=torch.load(source,map_location="cpu",weights_only=False)["infos"]["decisions"]
            total-=start
        if total<stage["planned_budget"] and command and "--resume" not in command:
            raise RuntimeError(f"Fit has only {total} decisions")
        return total
    if unit=="queries":
        return result["shared_expert_queries"]
    if unit=="samples":
        return result["n"]
    if unit in ("selection","histories","frames","aggregate"):
        return result[unit]
    if unit=="audit":
        return int(result["verified"])
    raise ValueError(f"Unknown experiment unit {unit}")


def resolve(stage, records, by_name):
    command=[]
    for token in stage["command"]:
        if token.startswith(("@","!","%")):
            kind,ref=token[0],token[1:]
            ref,_,field=ref.partition(":")
            data=json.loads(Path(by_name[ref]["output"]).read_text())
            token = (str(data[field or "checkpoint"]) if kind=="@" else data["arm"] if kind=="!"
                     else "0" if data["arm"]=="fixed20" else ".5")
        command.append(token)
    return command


def main(a):
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expected exactly one visible GPU")
    torch.set_num_threads(2)
    gpu=torch.cuda.get_device_name(0)
    job=os.environ["SLURM_JOB_ID"]
    root=a.root/a.stream
    logs=root/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    ledger=root/"ledger.json"
    records=json.loads(ledger.read_text()) if ledger.is_file() else {}
    supplemental=a.root/"remaining_inventory.json"
    inventory=supplemental if a.stream in "ABC" and supplemental.is_file() else a.root/"canonical_inventory.json"
    inv=json.loads(inventory.read_text())
    by_name={s["stage_id"]:s for s in inv["stages"]}
    stages=[s for s in inv["stages"] if s["stream"]==a.stream]
    os.environ["ALLEGRO_MEASURED_SCALE"]="1"
    os.environ["ALLEGRO_GOAL_CONTROL_MIXTURE"]="1"
    print(f"{job} on {gpu} with {len(stages)} stages",flush=True)
    stop=False
    child=None
    def stop_handler(signum, frame):
        nonlocal stop
        stop=True
        if child and child.poll() is None:
            child.terminate()
    signal.signal(signal.SIGTERM,stop_handler)
    signal.signal(signal.SIGUSR1,stop_handler)
    for stage in stages:
        name=stage["stage_id"]
        old=records.get(name,{})
        record=dict(stage,status="pending",actual_budget=0,scheduler_job_id=job,gpu=gpu)
        records[name]=record
        if not stage["command"]:
            record["status"]="blocked"
        elif stop or time.time()+max(300,stage.get("minimum_seconds") or 0)>a.deadline:
            record["blocker"]="No remaining wall time"
        elif any(records.get(dep,{}).get("status") not in STATES for dep in stage["prerequisites"]):
            record.update(status="blocked",blocker="Prerequisite result is unavailable")
        elif stage.get("condition") and not json.loads(
                Path(by_name[stage["condition"]]["output"]).read_text())["extend"]:
            record.update(status="conditional_extension_not_justified",finished=time.time(),
                          condition_report=by_name[stage["condition"]]["output"])
        else:
            path=Path(stage["output"])
            try:
                command=resolve(stage,records,by_name)
                record.update(command_resolved=command, started=time.time(),
                              config_sha256=hashlib.sha256(json.dumps(stage,sort_keys=True).encode()).hexdigest())
                if old.get("status") in STATES and path.is_file() and sha(path)==old.get("output_sha256"):
                    records[name]=old
                    continue
                if not path.is_file():
                    args=command.copy()
                    # Restore native PPO from the latest fully published checkpoint.
                    # Start a new attempt directory so historical logs remain intact.
                    target_dir=path.parent
                    if command[0]=="scripts/precision_ppo_followup/train.py" and target_dir.exists():
                        candidates=sorted(target_dir.glob("checkpoints/update-*.pt"))
                        prior=[prior for prior in target_dir.parent.glob(f"{target_dir.name}-attempt-*")
                               if prior.is_dir()]
                        for attempt in prior:
                            candidates+=list(attempt.glob("checkpoints/update-*.pt"))
                        if candidates:
                            latest=max(candidates,key=lambda p:int(p.stem.split("-")[-1]))
                            start=int(latest.stem.split("-")[-1])
                            end=int(command[command.index("--end-update")+1])
                            if start>=end:
                                raise ValueError("Expected a completion record from the final trainer checkpoint")
                            for key in ("--resume","--initialize"):
                                if key in args:
                                    i=args.index(key)
                                    del args[i:i+2]
                            args+=["--resume",str(latest)]
                        retry=target_dir.with_name(f"{target_dir.name}-attempt-{job}")
                        args[args.index("--output")+1]=str(retry)
                    else:
                        retry=None
                    record["status"]="running"
                    atomic(ledger,records)
                    with (logs/f"{name}-{job}.log").open("a") as log:
                        child=subprocess.Popen([sys.executable,*args],stdout=log,stderr=subprocess.STDOUT)
                        rc=child.wait()
                        child=None
                    record["exit_code"]=rc
                    if rc:
                        raise RuntimeError(f"Child exited with {rc}. See {logs/name}-{job}.log")
                    if retry is not None:
                        # Preserve checkpoint identities used by the immutable milestone list.
                        for cp in (retry/"checkpoints").glob("update-*.pt"):
                            destination=target_dir/"checkpoints"/cp.name
                            destination.parent.mkdir(parents=True,exist_ok=True)
                            if not destination.exists():
                                os.link(cp,destination)
                        result=json.loads((retry/"complete.json").read_text())
                        result["checkpoint"]=str(target_dir/"checkpoints"/Path(result["checkpoint"]).name)
                        atomic(path,result)
                result=measure(stage,path,command)
                if result<stage["planned_budget"]:
                    raise RuntimeError(f"Published budget {result} is below {stage['planned_budget']}")
                record.update(status="verified_complete",actual_budget=result,
                              output_sha256=sha(path),finished=time.time())
            except (OSError,RuntimeError,ValueError,KeyError) as exc:
                record.update(status="failed_retry_pending",blocker=str(exc),finished=time.time())
        atomic(ledger,records)
    outstanding=[stage["stage_id"] for stage in stages
                 if records[stage["stage_id"]]["status"] not in STATES]
    atomic(root/"summary.json",dict(job=job,gpu=gpu,required=len(stages),outstanding=outstanding))
    return bool(outstanding)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream",choices="ABCD",required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--deadline",type=float,required=True)
    raise SystemExit(main(p.parse_args()))
