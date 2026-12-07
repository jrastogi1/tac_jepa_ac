"""Scheduler entry point for the one-GPU E3 campaign."""
import argparse
import subprocess

from estimator import ROOT, atomic, read
from verify import verify

def launch(bootstrap=None):
    verify()
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    launcher="scripts/active_exploration_e3/job.sh"
    ledger=ROOT/"jobs.json"
    jobs=read(ledger) if ledger.exists() else {}
    active=set(subprocess.check_output(["squeue","--me","-h","-o","%i"],text=True).split())
    if bootstrap: jobs["bootstrap"]=bootstrap
    specs=(
        ("bootstrap","estimator",(),120,[]),
        ("pilot","online",("bootstrap",),50,["--pilot","--envs","256","--output",str(ROOT/"pilot")]),
        ("production","online",("pilot",),240,["--envs","256","--output",str(ROOT/"production")]),
        ("report","report",("production",),40,[]),
    )
    atomic(ROOT/"resolved-config.json",dict(gpus=1,bootstrap_updates=5000,envs=256,horizon=128,blocks=16,
        ppo_updates_per_block=20,adaptation_steps=500,delta=.1,gamma=1.,gae=.95,device="RTX A4000",
        retention_failure_penalty=1.,failure_error=1.,reward_weights=[.45,.15,.25,.15],
        replay="six seeded reservoir candidates per rollout; 8 recent/5 older/3 bootstrap episodes per batch",
        development_seeds=[920301],locked_seeds=[941301,941302]))
    for key,module,deps,time,args in specs:
        marker=(ROOT/key/"complete.json") if key!="report" else ROOT/"complete.json"
        if marker.exists() or jobs.get(key) in active: continue
        needed=[jobs[d] for d in deps if not (ROOT/d/"complete.json").exists()]
        cmd=["sbatch","--parsable","-p","tron","--account=nexus","--qos=default","--gres=gpu:rtxa4000:1",
             "--cpus-per-task=4","--mem=28G",f"--time={time}","--requeue","--kill-on-invalid-dep=yes",
             f"--job-name=e3-{key}",f"--output={ROOT}/logs/{key}-%j.log"]
        if needed: cmd+=["--dependency=afterok:"+":".join(needed)]
        jobs[key]=subprocess.check_output([*cmd,launcher,module,*args],text=True,timeout=20).strip().split(";")[0]
        atomic(ledger,jobs)
        print(key,jobs[key],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bootstrap-job")
    launch(p.parse_args().bootstrap_job)
