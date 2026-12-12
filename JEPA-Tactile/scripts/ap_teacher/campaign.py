"""Run one reproducible stage of the bounded teacher qualification campaign."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import socket
from pathlib import Path
import time

# The Isaac launcher overwrites its incoming OpenBLAS limit. Set it before
# Torch and NumPy load their math libraries, including in the spawned workers.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

from scripts.progressive_masking_lewm.offline import atomic, read, sha, write_pt
from .banks import BATCH, cache, historical, live_bank, load_cache, normals, AUDIT_SEED
from .fit import calibrate, fit_position, integrate, position_init
from .runtime import FullTeacher, modes


def needs_simulation(args):
    return args.stage not in {"integrate","report"} and (
        args.stage != "confidence" or not (args.output/"validation-cache-ready.json").exists()
    )


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(372923)
    root, stage = args.output, args.stage
    root.mkdir(parents=True, exist_ok=True)
    job = os.getenv("SLURM_JOB_ID", "local")
    marker = root/f"execution-{stage}-{args.shard}-{job}.json"
    start = dict(stage=stage, shard=args.shard, job=job, started=time.time(),
                 gpu=torch.cuda.get_device_name(), node=socket.gethostname(),
                 blas_threads=int(os.environ["OPENBLAS_NUM_THREADS"]), status="running")
    atomic(marker,start)
    executor = None
    try:
        simulate = needs_simulation(args)
        if simulate and not args.geometry_threads:
            executor = ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context("spawn"))
        normal_map = normals() if stage in {"position","audit","integrate"} or (stage=="confidence" and simulate) else None
        if simulate:
            from scripts.progressive_masking_lewm.online import Simulation
            sim = Simulation(BATCH, AUDIT_SEED)
            sim.env.scene.write_data_to_sim()
            sim.env.sim.forward()
        if stage == "position":
            training = load_cache(cache(root, "train", sim, normal_map, executor))
            # Confidence owns the validation cache. Wait for its last atomic batch.
            deadline = time.monotonic()+3600*10
            while not (root/"validation-cache-ready.json").exists():
                if time.monotonic()>deadline:
                    raise TimeoutError("Confidence stage did not finish the shared validation cache")
                time.sleep(15)
            validation = load_cache(sorted(root.glob("validation-*.pt")))
            fit_position(root, training, validation)
        elif stage == "confidence":
            if simulate:
                files = cache(root, "validation", sim, normal_map, executor)
                atomic(root/"validation-cache-ready.json", {"episodes":128})
            else:
                files = sorted(root.glob("validation-*.pt"))
            validation = load_cache(files)
            _, model = position_init()
            with torch.no_grad():
                candidates = modes(model(validation["feature"],validation["pos"]),validation["quality"])
            calibrated, curves = calibrate(validation,candidates)
            write_pt(root/"original-calibration.pt", calibrated.state_dict())
            atomic(root/"confidence-complete.json",curves)
        elif stage == "integrate":
            for filename in ("position-complete.json","confidence-complete.json","audit/shard-0-complete.json"):
                read(root/filename)
            training = load_cache(sorted(root.glob("train-*.pt")))
            validation = load_cache(sorted(root.glob("validation-*.pt")))
            for split, count, data in (("train",40,training),("validation",32,validation)):
                selected = historical(split,count)
                seeds = torch.tensor([r["reset_seed"] for _,r in selected],device=data["seed"].device)
                assert torch.equal(seeds[data["episode"]],data["seed"])
                atomic(root/f"{split}-selection.json",[dict(source=row, cohort=cohort) for cohort,row in selected])
            integrate(root, training, validation, normal_map)
            teacher = FullTeacher(root/"teacher-candidate.pt")
            from .verification import verify
            atomic(root/"numerical-verification.json",verify(teacher))
        else:
            teacher = FullTeacher(root/"teacher-candidate.pt") if stage != "audit" else None
            live_bank(root,stage,args.shard,sim,normal_map,executor,teacher)
        atomic(marker,dict(start, finished=time.time(), status="completed"))
    except BaseException as e:
        atomic(marker,dict(start, finished=time.time(), status="failed", error=str(e)))
        raise
    finally:
        if executor is not None:
            executor.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("position","confidence","audit","integrate","offline","live","report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--geometry-threads", action="store_true")
    args = parser.parse_args()
    if args.stage == "report":
        from .report import finalize
        finalize(args.output)
    elif needs_simulation(args):
        from scripts.tactile_gawm.sim import launch
        launch(run,args)
    else:
        run(args)
