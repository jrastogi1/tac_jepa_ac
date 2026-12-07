"""Submit one active allocation per named stream and keep the scheduler registry."""
import argparse
import fcntl
import json
import subprocess

from inventory import ROOT

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--streams",default="ABCD")
p.add_argument("--gpu",choices=("rtxa4000","rtx2080ti"),default="rtxa4000")
p.add_argument("--after-active",action="store_true")
a=p.parse_args()
manifest=json.loads((ROOT/"canonical_inventory.json").read_text())
path=ROOT/"jobs.json"
with (ROOT/"submission.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    jobs=json.loads(path.read_text()) if path.exists() else {}
    active=set(subprocess.check_output(["squeue","--me","-h","-o","%i"],text=True).split())
    for stream in a.streams:
        if stream not in "ABCD":
            raise ValueError(stream)
        prior=jobs.setdefault(stream,[])
        running=[r for r in prior if r["id"] in active]
        dependency=[]
        if running:
            if not a.after_active or len(running)!=1 or running[0].get("after") in active:
                continue
            dependency=[f"--dependency=afterany:{running[0]['id']}"]
        cmd=["sbatch","--parsable","--partition=tron","--account=nexus","--qos=default",
             "--nodes=1","--ntasks=1","--gres=gpu:"+a.gpu+":1","--cpus-per-task=4","--mem=28G",
             "--time=22:00:00","--signal=B:USR1@300","--job-name=allegro-goal-"+stream,
             "--output=logs/allegro-goal-"+stream+"-%j.log",*dependency,"scripts/tactile_goal_control/job.sh",stream]
        result=subprocess.run(cmd,text=True,capture_output=True)
        job_id=result.stdout.strip().split(";")[0]
        if result.returncode or not job_id.isdecimal():
            raise RuntimeError(result.stderr)
        supplemental=ROOT/"remaining_inventory.json"
        from hashlib import sha256
        prior.append(dict(id=job_id,command=cmd,plan_sha256=manifest["source_sha256"],
                          continuation_sha256=sha256(supplemental.read_bytes()).hexdigest()
                          if stream in "ABC" and supplemental.is_file() else None,
                          after=running[0]["id"] if running else None))
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs,indent=2))
        tmp.replace(path)
        print(stream,job_id,flush=True)
