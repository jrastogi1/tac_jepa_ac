"""Execute the PushT dependency graph in one four-GPU Slurm allocation."""
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

SEEDS = (42, 123, 456)
METHODS = "DBEFCA"
REUSED = "ABDEF"
BANKS = ("regular", "ood")
LEWAM_MODES = ("direct", "best_of_k", "grad")
MODULE = "scripts.final_multiseed.task"


@dataclass
class Task:
    name: str
    params: list
    dependencies: tuple
    gpus: int
    priority: int
    distributed: bool = False


def plan():
    tasks = []

    def add(name, op, seed, method, deps=(), gpus=1, priority=0, distributed=False, flags=()):
        tasks.append(Task(name, [op, str(seed), method, *flags], tuple(deps), gpus, priority, distributed))
        return name

    for seed in SEEDS:
        prefix = str(seed)
        preparation = ()
        if seed != 42:
            integration = add(f"{prefix}-integration", "integration", seed, "preparation", priority=90)
            teacher = add(f"{prefix}-teacher", "teacher", seed, "preparation", (integration,), priority=90)
            preparation = (add(f"{prefix}-cache", "cache", seed, "preparation", (teacher,), priority=90),)
        for method in METHODS:
            key = f"{seed}-{method}"
            deps = ()
            if seed != 42 or method not in REUSED:
                if method in "ACF":
                    deps = preparation
                    for stage in range(-1, 6):
                        flags = ("--stage", str(stage))
                        collected = add(f"{key}-collect-{stage}", "collect", seed, method, deps,
                                        priority=80, flags=flags)
                        deps = (collected,)
                        if stage >= 0:
                            if stage == 0:
                                deps += (f"{key}-collect--1",)
                            deps = (add(f"{key}-train-{stage}", "curriculum", seed, method, deps,
                                        gpus=4, priority=100, flags=flags),)
                elif method == "E":
                    deps = (add(f"{key}-offline", "offline", seed, method, preparation, priority=65),)
                elif method == "B":
                    deps = (add(f"{key}-dagger", "dagger", seed, method, priority=70),)
                else:
                    pretrain = add(f"{key}-bc-pretrain", "bc-pretrain", seed, method,
                                   gpus=2, priority=75, distributed=True)
                    deps = (add(f"{key}-bc-continue", "bc-continue", seed, method, (pretrain,), priority=60),)
            check = add(f"{key}-checkpoint", "checkpoint", seed, method, deps, gpus=0, priority=50)
            modes = ("deterministic",) if method in "BD" else LEWAM_MODES
            for bank in BANKS:
                for mode in modes:
                    add(f"{key}-{bank}-{mode}", "evaluate", seed, method, (check,),
                        priority=5 if mode == "grad" else 0, flags=("--bank", bank, "--mode", mode))
    return tasks


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def run(root, output):
    import fcntl

    lock = (output / "allocation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 4:
        raise ValueError(f"Expected four scheduler-assigned devices, got {devices}")
    job = os.environ["SLURM_JOB_ID"]
    tasks = plan()
    write(output / "graph.json", [asdict(task) for task in tasks])
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    status = output / "status"
    done = {task.name for task in tasks if (status / f"{task.name}.ok.json").exists()}
    failed = {task.name for task in tasks if (status / f"{task.name}.failed.json").exists()}
    running = {}
    allocation_start = time.time()
    shutting_down = False

    def stop(*_):
        nonlocal shutting_down
        shutting_down = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while len(done | failed) < len(tasks):
            for name, (proc, stream, assigned, start) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                stream.close()
                del running[name]
                summary = {"exit_code": rc, "wall_seconds": time.time() - start,
                           "gpus": len(assigned), "job": job, "log": stream.name}
                if shutting_down and rc:
                    write(status / f"{name}.interrupted-{job}.json", summary)
                elif rc:
                    write(status / f"{name}.failed.json", summary)
                    failed.add(name)
                else:
                    write(status / f"{name}.ok.json", summary)
                    done.add(name)
            if shutting_down:
                for proc, _, _, _ in running.values():
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if not running:
                    return 75
                time.sleep(1)
                continue
            free = [gpu for gpu in devices if not any(gpu in item[2] for item in running.values())]
            candidates = []
            for task in tasks:
                name = task.name
                if name in done or name in failed or name in running:
                    continue
                if failed.intersection(task.dependencies):
                    failed.add(name)
                    write(status / f"{name}.failed.json", {"blocked_by": sorted(failed.intersection(task.dependencies))})
                elif done.issuperset(task.dependencies):
                    candidates.append(task)
            for task in sorted(candidates, key=lambda item: -item.priority):
                if task.gpus > len(free):
                    if task.priority >= 75:
                        # Let existing work drain for the highest-priority multirank stage.
                        break
                    continue
                if task.gpus == 0 and any(not item[2] for item in running.values()):
                    continue
                assigned, free = free[:task.gpus], free[task.gpus:]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(assigned)}
                command = [sys.executable, "-u"]
                if task.distributed:
                    command += ["-m", "torch.distributed.run", "--standalone",
                                "--nproc_per_node", str(task.gpus)]
                op, seed, method, *flags = task.params
                command += ["-m", MODULE, op, str(root), str(output), seed, method, *flags]
                stream = (logs / f"{task.name}-{job}.log").open("a")
                proc = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                running[task.name] = (proc, stream, assigned, time.time())
                print(f"Started {task.name} on {assigned}", flush=True)
            time.sleep(1)
    finally:
        write(output / "status" / f"allocation-{job}-{int(allocation_start)}.json",
              {"gpus": 4, "wall_seconds": time.time() - allocation_start, "job": job})
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        write(args.output / "graph.json", [asdict(task) for task in plan()])
    else:
        sys.exit(run(args.root, args.output))
