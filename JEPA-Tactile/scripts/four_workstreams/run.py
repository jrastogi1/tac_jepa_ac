"""Serial, resumable single-GPU experiment stages for Allegro."""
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

BASE = Path("runs/relative-touch-so3")
REFS = Path("runs/tactile-literature-followup/reference-manifest.json")
R87 = "runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt"
STOCK = "runs/precision-stock-production-20261124/segment-20000/checkpoints/update-20000.pt"
ARMS = ("acted", "masked", "shuffled", "scratch")


def atomic(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stages(workstream, root, revision, lanes):
    def stage(name, entry, output, *args, needs=(), seconds=120):
        return dict(name=name, command=[entry, *map(str, args)], artifact=str(output),
                    needs=list(needs), seconds=seconds)

    def evaluate(name, seed=902631, n=96, *args, geometry="stock", arm="oracle", needs=()):
        output = root / "evaluation" / geometry / name / "complete.json"
        return stage(name, "scripts/four_workstreams/eval.py", output, "--output", root,
                     "--tag", name, "--seed", seed, "--n", n, "--geometry", geometry,
                     "--arm", arm, *args, needs=needs)

    def native(name, update, *args, envs=lanes, needs=(), seconds=900):
        out = root / name / "training"
        # Restart interrupted stages from the latest fully published checkpoint.
        candidates = sorted((root / name).glob("training*/checkpoints/update-*.pt"),
                            key=lambda p: int(p.stem.split("-")[-1]))
        if candidates and not (out / "complete.json").is_file():
            out = root / name / f"training-retry-{os.environ['SLURM_JOB_ID']}"
            latest = candidates[-1]
            if int(latest.stem.split("-")[-1]) < update:
                drop = {"--initialize", "--resume"}
                args = tuple(v for i,v in enumerate(args) if v not in drop and (not i or args[i-1] not in drop))
                args += ("--resume", latest)
        return stage(name, "scripts/precision_ppo_followup/train.py", out / "complete.json",
                     "--output", out, "--revision", revision, "--end-update", update,
                     "--num-envs", envs, *args, needs=needs, seconds=seconds)

    if workstream == "A":
        for n in (8, 128):
            for mode in ("original", "fixed", "settle", "ramp", "latch", "probe"):
                out = root / f"screen-{n}"
                yield stage(f"A1-{n}-{mode}", "scripts/four_workstreams/init_screen.py",
                            out / "evaluation/stock" / mode / "complete.json",
                            "--output", out, "--mode", mode, "--n", n)
        yield stage("A2-analysis", "scripts/four_workstreams/init_summary.py", root / "init-ranking.json", root)
    if workstream == "B":
        def matched(name, checkpoint, needs=()):
            matrix = root / f"{name}.json"
            out = root / name / "rollout"
            atomic(matrix, [dict(checkpoint=str(checkpoint), output=str(out), panel="distill",
                                 index=0, noise="clean", amount=0, retention="10cm")])
            return stage(name, "scripts/tactile_motion_tracking/relative_panel.py",
                         out / "shard-000/complete.json", "--matrix", matrix, needs=needs)

        yield matched("B-parity-r87", R87)
        yield native("B-native-resume", 20001, "--resume", STOCK, envs=8192)
        baseline = Path("runs/tactile-literature-followup/r87-clean-production/update-00382.pt")
        yield matched("B-collapse-382", baseline, needs=("B-parity-r87",))
        last = baseline
        dependency = "B-collapse-382"
        for end in (402, 422, 442, 462, 482, 502, 522, 542, 562, 582, 602, 622, 642, 662, 682, 702, 722, 742, 762, 782):
            name = f"B-resume-{end}"
            out = root / name / "training"
            yield stage(name, "scripts/four_workstreams/motor.py", out / "complete.json",
                        "--checkpoint", last, "--output", out, "--iterations", end,
                        needs=(dependency,), seconds=220)
            last = out / f"update-{end:05d}.pt"
            yield matched(f"B-collapse-{end}", last, needs=(name,))
            dependency = name
        for freeze in ("std", "encoder", "head", "all"):
            name = f"B-isolation-{freeze}"
            out = root / name / "training"
            yield stage(name, "scripts/four_workstreams/motor.py", out / "complete.json",
                        "--checkpoint", baseline, "--output", out, "--iterations", 432,
                        "--freeze", freeze, needs=("B-collapse-382",), seconds=350)
            yield matched(f"{name}-eval", out / "update-00432.pt", needs=(name,))
    if workstream == "C":
        for seed in range(3):
            out = root / "fit"
            for arm in ARMS:
                name = f"C2-{seed}-{arm}"
                yield stage(name, "scripts/relative_touch/fit.py",
                            out / f"seed-{seed}" / f"{arm}.pt",
                            "--output", out, "--steps", 5000, "--seed", seed, "--arms", arm, seconds=1300)
                checkpoint = out / f"seed-{seed}" / f"{arm}.pt"
                yield evaluate(f"C-dev-{seed}-{arm}", 912631, 32, "--checkpoint", checkpoint,
                               arm=arm, needs=(name,))
        online = root / "online"
        yield stage("C3-shared", "scripts/relative_touch/online.py", online / "seed-0/complete.json",
                    "--initialize", root / "fit", "--output", online,
                    needs=("C2-0-acted", "C2-0-masked"), seconds=900)
        for seed in range(3):
            for arm in ARMS:
                ckpt = root / "fit" / f"seed-{seed}" / f"{arm}.pt"
                for zero in (False, True):
                    options = ("--zero-touch",) if zero else ()
                    name = f"C-locked-{seed}-{arm}" + ("-zero" if zero else "")
                    yield evaluate(name, 902631, 96, "--checkpoint", ckpt, *options,
                                   arm=arm, needs=(f"C2-{seed}-{arm}",))
        for arm in ("acted", "masked"):
            yield evaluate(f"C-locked-online-{arm}", 902631, 96,
                           "--checkpoint", online / "seed-0" / f"{arm}.pt", arm=arm, needs=("C3-shared",))
    if workstream == "D":
        for geometry in ("stock", "scale62", "scale52", "target-volume-cube", "aspect-mild", "target"):
            yield evaluate(f"D1-{geometry}", 902631, 64, geometry=geometry)
        for budget in (25, 50, 100, 250, 500):
            name = f"D2-target-{budget}M"
            updates = (budget * 10**6 + lanes * 16 - 1) // (lanes * 16)
            target = root / name / "training"
            target_needed = () if budget == 25 else (f"D2-target-{previous}M",)
            args = ("--initialize", STOCK) if budget == 25 else (
                "--resume", f"@D2-target-{previous}M")
            yield native(name, updates, "--geometry", "target", *args,
                         needs=target_needed, seconds=1800 if budget <= 100 else 6000)
            yield stage(f"D2-eval-{budget}M", "scripts/precision_ppo_followup/evaluate.py",
                        root / f"D2-eval-{budget}M/complete.json",
                        "--checkpoint", f"@{name}", "--update", updates, "--panel", "distill",
                        "--project", "--ticks", 600, "--bank", "student-dev", "--repeats", 128,
                        "--geometry", "target", "--output", root / f"D2-eval-{budget}M",
                        needs=(name,))
            previous = budget


def publish(root, rows, metadata):
    for row in rows.values():
        atomic(root / row["name"] / "status.json", row)
    atomic(root / "summary.json", dict(metadata=metadata, stages=list(rows.values())))
    lines = ["# Allegro workstream " + metadata["workstream"], "",
             f"Slurm job {metadata['job']} on {metadata['gpu']}", "",
             "| Stage | Status | Artifact |", "| --- | --- | --- |"]
    lines += [f"| {r['name']} | {r['status']} | {r['artifact']} |" for r in rows.values()]
    (root / "summary.md").write_text("\n".join(lines) + "\n")


def main(a):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one scheduler-visible CUDA device is required")
    root = a.root
    root.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    sources = json.loads(REFS.read_text())["sources"]
    for source in sources.values():
        if checksum(source["checkpoint"]) != source["sha256"]:
            raise RuntimeError(f"Reference checksum mismatch: {source['checkpoint']}")
    metadata = dict(workstream=a.workstream, job=os.environ["SLURM_JOB_ID"],
                    gpu=props.name, gpu_memory=props.total_memory, device=0, revision=a.revision,
                    references=sources, native_source_sha256=checksum(STOCK), started=time.time())
    rows = {}
    for config in stages(a.workstream, root, a.revision, a.lanes):
        name = config["name"]
        folder = root / name
        folder.mkdir(exist_ok=True)
        old_path = folder / "status.json"
        old = json.loads(old_path.read_text()) if old_path.exists() else {}
        if a.resume and old.get("status") == "complete" and Path(old["artifact"]).is_file():
            config = old
        else:
            config["status"] = "pending"
        rows[name] = config
    publish(root, rows, metadata)
    for row in rows.values():
        if row["status"] == "complete":
            continue
        artifact = Path(row["artifact"])
        if any(rows[name]["status"] != "complete" for name in row["needs"]):
            row["status"] = "blocked"
        elif a.deadline - time.time() < row["seconds"]:
            row["status"] = "deferred"
        else:
            command = []
            for arg in row["command"]:
                if arg.startswith("@"):
                    arg = json.loads(Path(rows[arg[1:]]["artifact"]).read_text())["checkpoint"]
                command.append(arg)
            row.update(status="running", start=time.time(), resolved_command=command)
            publish(root, rows, metadata)
            with (root / row["name"] / f"{metadata['job']}.log").open("a") as log:
                child = subprocess.Popen([sys.executable, *command], stdout=log, stderr=subprocess.STDOUT)
                def forward(signum, _):
                    if child.poll() is None:
                        child.send_signal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, forward)
                code = child.wait()
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
            verified = not code and artifact.is_file()
            if verified and row["name"] in ("B-parity-r87", "B-collapse-382"):
                result = json.loads(artifact.read_text())["summary"]
                expected = 101 if row["name"] == "B-parity-r87" else 95
                verified = result["terminal"] >= int(.9*expected)
                row["reference_terminal"] = result["terminal"]
                row["historical_terminal"] = expected
            row.update(exit_code=code, elapsed=time.time()-row["start"],
                       status="complete" if verified else "failed")
        publish(root, rows, metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workstream", choices="ABCD", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--revision", required=True)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--lanes", type=int, default=2048)
    main(p.parse_args())
