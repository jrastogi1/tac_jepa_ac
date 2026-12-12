"""Execute registered GAWM stages serially and retain partial checkpoints."""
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

ROOT=Path("runs/tactile-gawm")


def publish(path,payload):
    scratch=path.with_suffix(".pending")
    scratch.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    scratch.replace(path)


def verify(stage):
    path=Path(stage["artifact"])
    with path.open("rb") as handle:
        sha=hashlib.file_digest(handle,"sha256").hexdigest()
    result=json.loads(path.read_text())
    unit=stage["unit"]
    if unit=="episodes":
        n=result["episodes"]
        n=len(n) if isinstance(n,list) else n
    elif unit in ("trials","updates","decisions","transitions"):
        n=result["n" if unit=="trials" else unit]
    elif unit in ("verified","qualified"):
        n=int(result[unit])
    else:
        raise ValueError(unit)
    if n<stage["required_budget"]:
        raise RuntimeError(f"Score or consumed budget {n} below {stage['required_budget']}")
    return n,sha


def run(deadline):
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expected exactly one scheduler-visible GPU")
    torch.set_num_threads(2)
    job=os.environ["SLURM_JOB_ID"]
    device=torch.cuda.get_device_name()
    path=ROOT/"ledger.json"
    ledger=json.loads(path.read_text()) if path.exists() else {}
    manifest=json.loads((ROOT/"canonical_inventory.json").read_text())
    source=json.loads((ROOT/"source_manifest.json").read_text())["teacher"]
    with Path(source["path"]).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=source["sha256"]:
            raise RuntimeError("Imported teacher checkpoint hash changed")
    logs=ROOT/"logs"
    logs.mkdir(exist_ok=True)
    stop=False
    child=None
    def halt(signum,frame):
        nonlocal stop
        stop=True
        if child is not None:
            child.terminate()
    signal.signal(signal.SIGTERM,halt)
    signal.signal(signal.SIGUSR1,halt)
    walltime_interrupt=False
    for stage in manifest["stages"]:
        name=stage["stage_id"]
        previous=ledger.get(name,{})
        row=dict(stage,scheduler_job_id=job,gpu=device,status="pending",actual_budget=0)
        ledger[name]=row
        if not stage["entry"]:
            row["status"]="blocked"
        elif any(ledger.get(dep,{}).get("status")!="verified_complete" for dep in stage["dependencies"]):
            row.update(status="blocked",blocker="Waiting for required verified stage")
        elif stop or time.time()+300>deadline:
            row.update(blocker="Allocation wall time")
            walltime_interrupt=True
        else:
            try:
                if Path(stage["artifact"]).exists():
                    n,digest=verify(stage)
                    if previous.get("artifact_hash",digest)!=digest:
                        raise RuntimeError("Previously verified artifact changed")
                else:
                    row.update(status="running",started=time.time())
                    publish(path,ledger)
                    command=[sys.executable,stage["entry"],*stage["args"]]
                    log=logs/f"{name}-{job}.log"
                    with log.open("a") as stream:
                        child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
                        try:
                            rc=child.wait(timeout=max(1,deadline-time.time()-180))
                        except subprocess.TimeoutExpired:
                            child.terminate()
                            try:
                                child.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            stop=True
                            walltime_interrupt=True
                            rc=75
                        child=None
                    if rc:
                        raise RuntimeError(f"Process exited {rc}. See {log}")
                    n,digest=verify(stage)
                row.update(status="verified_complete",artifact_hash=digest,actual_budget=n)
            except (ValueError,OSError,RuntimeError,KeyError) as exc:
                row.update(status="failed_retry_pending",blocker=str(exc))
            row["finished"]=time.time()
        publish(path,ledger)
    if walltime_interrupt:
        publish(ROOT/"continuation.json",dict(job=job,reason="Allocation wall time",
                    remaining=[k for k,v in ledger.items() if v["entry"] and v["status"]!="verified_complete"]))
        return 75
    return int(any(x["status"]!="verified_complete" for x in ledger.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deadline",type=float,required=True)
    raise SystemExit(run(p.parse_args().deadline))
