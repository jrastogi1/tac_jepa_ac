"""Submit four independent Slurm jobs and persist their IDs after each submission."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--gpu", choices=["rtxa4000", "rtx2080ti"], default="rtxa4000")
p.add_argument("--time", default="22:00:00")
a = p.parse_args()
root = Path("runs/four-workstreams")
root.mkdir(parents=True, exist_ok=True)
registry = root / "jobs.json"
with (root / "submission.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    jobs = json.loads(registry.read_text()) if registry.exists() else {}
    for workstream in "ABCD":
        if jobs.get(workstream, {}).get("job_id"):
            continue
        cmd = ["sbatch", "--parsable", "--partition=tron", "--account=nexus", "--qos=default",
               "--nodes=1", "--ntasks=1", f"--gres=gpu:{a.gpu}:1", "--cpus-per-task=4",
               "--mem=28G", f"--time={a.time}", f"--job-name=allegro-{workstream}",
               f"--output=logs/four-workstreams-{workstream}-%j.log",
               "scripts/four_workstreams/job.sh", workstream, "--resume"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";")[0]
        jobs[workstream] = dict(job_id=job_id if result.returncode == 0 and job_id.isdecimal() else None,
                                exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr, command=cmd)
        tmp = registry.with_suffix(".pending")
        tmp.write_text(json.dumps(jobs, indent=2) + "\n")
        tmp.replace(registry)
        print(workstream, jobs[workstream], flush=True)
