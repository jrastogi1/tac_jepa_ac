"""Submit or resume GAWM without overlapping its active workers."""
import argparse
import fcntl
import json
import subprocess

from make_inventory import ROOT

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--gpu",choices=("rtxa4000","rtx2080ti"),default="rtxa4000")
p.add_argument("--workers",type=int,choices=(1,2,3))
a=p.parse_args()
parallel=(ROOT/"parallel_inventory.json").is_file()
count=a.workers or (3 if parallel else 1)
if count>1 and not parallel:
    p.error("Prepare the parallel inventory before submitting multiple workers")
registry=ROOT/"jobs.json"
with (ROOT/"submission.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    jobs=json.loads(registry.read_text()) if registry.exists() else []
    active=set(subprocess.check_output(["squeue","--me","-h","-o","%F"],text=True).split())
    if any(job["id"] in active for job in jobs):
        raise SystemExit("Existing GAWM allocation is still active")
    command=["sbatch","--parsable","--partition=tron","--account=nexus","--qos=default",
             "--nodes=1","--ntasks=1","--gres=gpu:"+a.gpu+":1","--cpus-per-task=4","--mem=28G",
             "--time=22:00:00","--signal=B:USR1@300","--job-name=allegro-gawm",
             "--output=logs/allegro-gawm-%j.log","scripts/tactile_gawm/job.sh"]
    if parallel:
        command[-2:]=[f"--array=0-{count-1}%{count}","--time-min=04:00:00","--output=logs/allegro-gawm-parallel-%A_%a.log",
                      "scripts/tactile_gawm/parallel.sh"]
    result=subprocess.run(command,capture_output=True,text=True)
    identifier=result.stdout.strip().split(";")[0]
    if result.returncode or not identifier.isdecimal():
        raise RuntimeError(result.stderr)
    jobs.append(dict(id=identifier,command=command,workers=count,parallel=parallel))
    temp=registry.with_suffix(".pending")
    temp.write_text(json.dumps(jobs,indent=2))
    temp.replace(registry)
    print(identifier,flush=True)
