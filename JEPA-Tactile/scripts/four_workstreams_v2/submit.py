"""Submit the four streams, delaying D until the inherited allocation exits."""
import fcntl
import json
from pathlib import Path
import subprocess

from inventory import ROOT

inventory=json.loads((ROOT/"required-stages.json").read_text())
path=ROOT/"jobs.json"
with (ROOT/"submission.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    jobs=json.loads(path.read_text()) if path.exists() else {}
    active=subprocess.check_output(["squeue","--me","-h","-o","%i"],text=True).split()
    for stream,suffix in zip("ABCD",("info","ppo","jepa","geometry")):
        if jobs.get(stream,{}).get("id"):
            continue
        dependency=["--dependency=afterany:8686275"] if stream=="D" and "8686275" in active else []
        cmd=["sbatch","--parsable","--partition=tron","--account=nexus","--qos=default",
             "--nodes=1","--ntasks=1","--gres=gpu:rtxa4000:1","--cpus-per-task=4","--mem=28G",
             "--time=22:00:00",f"--job-name=allegro-{stream}-{suffix}",
             f"--output=logs/allegro-v2-{stream}-%j.log",*dependency,
             "scripts/four_workstreams_v2/job.sh",stream]
        res=subprocess.run(cmd,text=True,capture_output=True)
        ident=res.stdout.strip().split(";")[0]
        jobs[stream]=dict(id=ident if not res.returncode and ident.isdecimal() else None,
                          stderr=res.stderr,command=cmd,inventory_source=inventory["source_sha256"])
        tmp=path.with_suffix(".pending")
        tmp.write_text(json.dumps(jobs,indent=2)+"\n")
        tmp.replace(path)
        print(stream,jobs[stream],flush=True)
