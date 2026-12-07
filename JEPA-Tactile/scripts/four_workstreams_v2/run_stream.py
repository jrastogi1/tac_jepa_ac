"""Execute and verify stages serially without acquiring additional GPU resources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def atomic(path,data):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(stage, path):
    if path.suffix==".pt":
        import torch
        x=torch.load(path,map_location="cpu",weights_only=True)
        return x["training_steps"]
    x=json.loads(path.read_text())
    return {"trials":lambda:len(x["episodes"]), "queries":lambda:x["shared_expert_queries"],
            "updates":lambda:x.get("updates",x.get("update",0))-
                (x.get("resumed_from",0) if isinstance(x.get("resumed_from"),int) else 0),
            "audit":lambda:x["audit"],"decisions":lambda:x["decisions"]}[stage["unit"]]()


def main(a):
    import torch
    if torch.cuda.device_count()!=1:
        raise RuntimeError("One scheduler-visible GPU is required")
    job=os.environ["SLURM_JOB_ID"]
    gpu=torch.cuda.get_device_name(0)
    manifest=json.loads((a.root/"required-stages.json").read_text())
    stages=[s for s in manifest["stages"] if s["stream"]==a.stream]
    directory=a.root/a.stream
    directory.mkdir(parents=True,exist_ok=True)
    logs=directory/"logs"
    logs.mkdir(exist_ok=True)
    ledger=directory/"ledger.json"
    results=json.loads(ledger.read_text()) if a.resume and ledger.is_file() else {}
    print(json.dumps(stages,indent=2),flush=True)
    artifact={s["stage_id"]:s["output"] for s in stages}
    for s in stages:
        name=s["stage_id"]
        path=Path(s["output"]) if s["output"] else None
        record=dict(s,slurm_job_id=job,gpu=gpu,state="pending",actual_budget=0,
                    start=time.time(),config_hash=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest())
        results[name]=record
        try:
            if path and path.is_file():
                actual=verify(s,path)
                if actual<s["planned_budget"]:
                    raise RuntimeError(f"Published budget {actual} below required floor")
                record.update(state=s["expected_state"],actual_budget=actual,output_sha256=sha(path))
            elif not s["command"]:
                record.update(state="blocked",next_action=s["blocker"])
            elif any(results.get(p,{}).get("state") not in ("evaluated","training_only","engineering_validated")
                     for p in s["prerequisites"]):
                record.update(state="blocked",blocker="Prerequisite did not publish a valid result")
            elif time.time()>a.deadline-300:
                record.update(state="pending",blocker="Allocation deadline approaching")
            else:
                cmd=[]
                for val in s["command"]:
                    if val.startswith("@"):
                        val=json.loads(Path(artifact[val[1:]]).read_text())["checkpoint"]
                    cmd.append(val)
                record.update(state="running",resolved_command=cmd,
                              input_hashes={x:sha(x) for x in cmd if x.endswith(".pt") and Path(x).is_file()})
                atomic(ledger,results)
                with (logs/f"{name}-{job}.log").open("a") as log:
                    code=subprocess.run([sys.executable,*cmd],stdout=log,stderr=subprocess.STDOUT).returncode
                record["exit_code"]=code
                if code or not path.is_file():
                    raise RuntimeError(f"Child exit {code}, expected artifact {path}")
                actual=verify(s,path)
                if actual<s["planned_budget"]:
                    raise RuntimeError(f"Published budget {actual} below required floor")
                record.update(state=s["expected_state"],actual_budget=actual,output_sha256=sha(path))
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            record.update(state="failed_retryable",blocker=str(exc))
        record["end"]=time.time()
        atomic(ledger,results)
    if any(results[s["stage_id"]]["state"]!=s["expected_state"] for s in stages):
        sys.exit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream",required=True,choices="ABCD")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--deadline",type=float,required=True)
    main(p.parse_args())
