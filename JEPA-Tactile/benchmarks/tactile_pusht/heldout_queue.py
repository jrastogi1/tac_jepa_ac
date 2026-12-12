"""Dynamic resumable episode shards, shared by four independent GPU workers."""
import fcntl
import subprocess
import sys
from pathlib import Path

from .heldout_diagnostics import BLIND, FAST_RUNTIME, LEWAM_RUNTIME, VISUAL


def worker(root, out, smoke=False, expert=False):
    if expert:
        configs = [("expert", name) for name in (VISUAL[1], *reversed(BLIND[4:]), BLIND[0])]
    else:
        configs = [("visual", name) for name in VISUAL]
        configs += [(condition, name) for name in reversed(BLIND) for condition in ("extended", "contact")]
    size = 1 if smoke else 10
    count = 1 if smoke else 100
    for start in range(0, count, size):
        end = min(start + size, count)
        for condition, name in configs:
            folder = out / "evaluations" / condition / name
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"shard-{start:03}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if all((folder / f"episode-{index:03}.json").exists() for index in range(start, end)):
                    continue
                runtime = LEWAM_RUNTIME / "transfer" if name.startswith("lewam") else FAST_RUNTIME / ".venv"
                command = [str(runtime / "bin/python"), "-u", "-m", "benchmarks.tactile_pusht.heldout_diagnostics",
                           str(root), str(out), "shard", "--condition", condition, "--controller", name,
                           "--start", str(start), "--end", str(end)]
                if smoke:
                    command.append("--smoke")
                with (folder / f"shard-{start:03}.log").open("a") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]), "--smoke" in sys.argv, "--expert" in sys.argv)
