"""Run GAWM stages with one GPU per worker and a verified M1 evaluation gate."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run import ROOT, publish, verify

INVENTORY=ROOT/"parallel_inventory.json"
LEDGER=ROOT/"ledger.json"
LOCKS=ROOT/"worker-locks"
M1="G3-M1-84201"
M1_PANELS=("mixed","haar","half-turn","hold")
GATE=tuple("G4-M1-"+panel for panel in M1_PANELS)
AFTER=tuple((f"G3-{arm}-84201",f"G4-{arm}-") for arm in
            ("M2","M3","M4","shuffled","actionless","sensory-idm"))


@contextmanager
def locked_ledger():
    LOCKS.mkdir(exist_ok=True)
    with (LOCKS/"ledger.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield json.loads(LEDGER.read_text()) if LEDGER.exists() else {}


def stage_set():
    base=json.loads((ROOT/"canonical_inventory.json").read_text())
    stages={s["stage_id"]:dict(s,dependencies=list(s["dependencies"])) for s in base["stages"]}
    haar=dict(stages["G4-M1-mixed"],stage_id="G4-M1-haar",
              artifact=str(ROOT/"G4/G4-M1-haar/complete.json"))
    args=haar["args"].copy()
    args[args.index("--cohort")+1]="haar"
    args[args.index("--output")+1]=str(Path(haar["artifact"]).parent)
    haar["args"]=args
    stages[haar["stage_id"]]=haar
    ordered=[]
    def take(name):
        ordered.append(stages.pop(name))
    for name in tuple(stages):
        if name.startswith(("G0-","G1-","G2-")):
            take(name)
    for name in ("G3-M0-84201",M1,"G4-M1-motor",*GATE):
        take(name)
    gate_end=len(ordered)-1
    for world,motor in AFTER:
        if world in stages:
            take(world)
        for name in tuple(stages):
            if name.startswith(motor):
                take(name)
    ordered.extend(stages.values())
    for i,stage in enumerate(ordered):
        if i>gate_end:
            stage["dependencies"]=list(dict.fromkeys((*stage["dependencies"],*GATE)))
    # Validate that the new constraints preserve every canonical stage and cannot deadlock.
    remaining={s["stage_id"]:set(s["dependencies"]) for s in ordered}
    if len(remaining)!=len(base["stages"])+1:
        raise ValueError("Parallel inventory changed the required campaign coverage")
    while remaining:
        ready={key for key,needs in remaining.items() if not needs}
        if not ready:
            raise ValueError(f"Cyclic or missing stage dependencies: {remaining}")
        remaining={key:needs-ready for key,needs in remaining.items() if key not in ready}
    return dict(source_sha256=base["sha256"],gate=GATE,stages=ordered)


def prepare(stopped_job):
    plan=stage_set()
    if INVENTORY.exists():
        if json.loads(INVENTORY.read_text())!=json.loads(json.dumps(plan)):
            raise ValueError("A different parallel inventory has already been published")
    else:
        publish(INVENTORY,plan)

    # Reuse the earlier canonical-budget M0 seed and panels after checking their recorded provenance.
    focused=ROOT/"m0-closed-loop/seed-84201"
    by_name={s["stage_id"]:s for s in plan["stages"]}
    reused={}
    if (focused/"complete.json").is_file():
        world=ROOT/"G3/M0-84201/checkpoint.pt"
        motor=focused/"motor"
        training=json.loads((motor/"complete.json").read_text())
        if (training["updates"],training["source_world"],training["seed"])!=(10000,str(world),84201):
            raise ValueError("Incomplete or incompatible prior M0 motor fit")
        for cohort in ("motor","mixed","half-turn","hold"):
            key="G4-M0-"+cohort
            stage=by_name[key]
            expected=Path(stage["artifact"]).parent
            previous=focused/cohort
            if cohort!="motor":
                evaluate=json.loads((previous/"complete.json").read_text())
                if (evaluate["world"],evaluate["checkpoint"],evaluate["cohort"],evaluate["variant"],
                    evaluate["seed"],evaluate["information"],evaluate["n"])!=(
                      str(world),str(motor/"checkpoint.pt"),cohort,"P0",369100,"strict",stage["required_budget"]):
                    raise ValueError(f"Incompatible prior M0 evaluation: {cohort}")
            if not expected.exists() and not expected.is_symlink():
                expected.parent.mkdir(parents=True,exist_ok=True)
                expected.symlink_to(os.path.relpath(previous,expected.parent),target_is_directory=True)
            if expected.resolve()==previous.resolve():
                reused[key]=str(previous/"complete.json")
    with locked_ledger() as ledger:
        ledger.setdefault("G4-M1-haar",dict(by_name["G4-M1-haar"],status="pending",actual_budget=0))
        for key,row in ledger.items():
            if row.get("status")=="running" and row.get("scheduler_job_id")==stopped_job:
                row.update(status="pending",blocker="Paused at the last saved checkpoint until M1 evaluation completes")
        for key,source in reused.items():
            stage=by_name[key]
            n,digest=verify(stage)
            ledger[key]=dict(stage,status="verified_complete",actual_budget=n,artifact_hash=digest,reused_from=source)
        publish(LEDGER,ledger)
    print(json.dumps(dict(inventory=str(INVENTORY),gate=GATE,reused=reused),indent=2))


def verify_stage(stage):
    n,digest=verify(stage)
    if stage["stage_id"] in GATE:
        data=json.loads(Path(stage["artifact"]).read_text())
        actual=(data["n"],len(data["episodes"]),data["cohort"],data["checkpoint"],
                data["world"],data["variant"],data["information"],data["seed"])
        expected=(stage["required_budget"],stage["required_budget"],stage["stage_id"].removeprefix("G4-M1-"),
                  str(ROOT/"G4/M1/checkpoint.pt"),str(ROOT/"G3/M1-84201/checkpoint.pt"),"P0","strict",369100)
        if actual!=expected:
            raise ValueError(f"M1 evaluation provenance or trial count differs: {actual!r}")
    return n,digest


def claim(stages,job,device):
    with locked_ledger() as ledger:
        busy=False
        changed=False
        for stage in stages:
            name=stage["stage_id"]
            previous=ledger.get(name,{})
            if not stage["entry"] or previous.get("status")=="verified_complete":
                continue
            if any(ledger.get(d,{}).get("status")!="verified_complete" for d in stage["dependencies"]):
                continue
            attempts=previous.get("parallel_attempts",0)
            if previous.get("status")=="failed_retry_pending" and attempts>=2:
                continue
            lock=(LOCKS/f"{name}.lock").open("a")
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                busy=True
                continue
            if Path(stage["artifact"]).is_file():
                try:
                    n,digest=verify_stage(stage)
                    if previous.get("artifact_hash",digest)!=digest:
                        raise RuntimeError("Previously verified artifact changed")
                    ledger[name]=dict(stage,status="verified_complete",actual_budget=n,artifact_hash=digest,
                                      scheduler_job_id=job,gpu=device)
                except (ValueError,OSError,RuntimeError,KeyError) as exc:
                    ledger[name]=dict(stage,status="failed_retry_pending",parallel_attempts=2,
                                      blocker=str(exc),scheduler_job_id=job,gpu=device)
                finally:
                    lock.close()
                changed=True
                continue
            ledger[name]=dict(stage,status="running",actual_budget=0,scheduler_job_id=job,gpu=device,
                              started=time.time(),parallel_attempts=attempts+1)
            publish(LEDGER,ledger)
            return stage,lock,busy
        if changed:
            publish(LEDGER,ledger)
        return None,None,busy


def worker(deadline):
    import torch

    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expected one visible GPU for each parallel worker")
    torch.set_num_threads(2)
    job=os.environ["SLURM_JOB_ID"]
    device=torch.cuda.get_device_name()
    stages=json.loads(INVENTORY.read_text())["stages"]
    source=json.loads((ROOT/"source_manifest.json").read_text())["teacher"]
    with Path(source["path"]).open("rb") as archive:
        if hashlib.file_digest(archive,"sha256").hexdigest()!=source["sha256"]:
            raise RuntimeError("Imported teacher checkpoint hash changed")
    child=None
    stop=False
    def halt(_signum,_frame):
        nonlocal stop
        stop=True
        if child is not None and child.poll() is None:
            child.terminate()
    signal.signal(signal.SIGUSR1,halt)
    signal.signal(signal.SIGTERM,halt)
    while not stop and time.time()+600<deadline:
        stage,lock,busy=claim(stages,job,device)
        if stage is None:
            if not busy:
                with locked_ledger() as ledger:
                    remaining=[s["stage_id"] for s in stages if s["entry"] and
                               ledger.get(s["stage_id"],{}).get("status")!="verified_complete"]
                if remaining:
                    print(f"No executable stages remain. Check dependencies for {remaining}",flush=True)
                return int(bool(remaining))
            time.sleep(5)
            continue
        name=stage["stage_id"]
        artifact=Path(stage["artifact"])
        log=ROOT/"logs"/f"{name}-{job}.log"
        print(f"{job} {device} running {name}",flush=True)
        outcome={}
        try:
            with log.open("a") as output:
                child=subprocess.Popen([sys.executable,stage["entry"],*stage["args"]],stdout=output,
                                       stderr=subprocess.STDOUT)
                try:
                    code=child.wait(timeout=max(1,deadline-time.time()-480))
                except subprocess.TimeoutExpired:
                    stop=True
                    child.terminate()
                    try:
                        code=child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        code=child.wait()
                child=None
            if code:
                raise RuntimeError(f"Process exited {code}. See {log}")
            n,digest=verify_stage(stage)
            outcome=dict(status="verified_complete",actual_budget=n,artifact_hash=digest)
        except (ValueError,OSError,RuntimeError,KeyError) as exc:
            outcome=dict(status="pending" if stop else "failed_retry_pending",blocker=str(exc))
        finally:
            with locked_ledger() as ledger:
                row=ledger[name]
                if stop and outcome.get("status")=="pending":
                    row["parallel_attempts"]-=1
                row.update(outcome,finished=time.time())
                publish(LEDGER,ledger)
            lock.close()
    return 75


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-stopped-job")
    p.add_argument("--deadline",type=float)
    a=p.parse_args()
    if a.prepare_stopped_job:
        prepare(a.prepare_stopped_job)
    elif a.deadline:
        raise SystemExit(worker(a.deadline))
    else:
        p.error("Provide a preparation job ID or an allocation deadline")
