"""Collect independent DAgger episodes alongside the training process."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from .deterministic_dagger import BehavioralCloning, DeterministicExpert, ROUNDS, read, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--first-round", type=int, choices=range(1, len(ROUNDS) + 1), required=True)
    args = parser.parse_args()

    cfg = read(Path("benchmarks/tactile_pusht/config.json"))
    cfg["device"] = "cuda"
    metadata = read(args.root / "replay/validation.json")
    stats = metadata["normalization"]
    expert = DeterministicExpert(args.root, cfg, stats, metadata["episodes"]["train"][:500])
    model = BehavioralCloning(cfg["model"], stats, 25).cuda().eval()
    start_steps = (5000, *ROUNDS[:-1])
    checkpoints = args.output / "checkpoints/deterministic-dagger"

    for round_num in range(args.first_round, len(ROUNDS) + 1):
        start = checkpoints / f"step-{start_steps[round_num - 1]}.pt"
        while not start.exists():
            time.sleep(2)

        state = torch.load(start, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        collection = args.output / "dagger_data/deterministic" / f"round-{round_num}"
        collection.mkdir(parents=True, exist_ok=True)
        windows = expert.windows[20 + (round_num - 1) * 100:20 + round_num * 100]
        saved = 0
        # Training collects in ascending order. Work from the opposite end,
        # assigning alternating episodes to the two workers.
        with TemporaryDirectory(dir=collection) as staging:
            for i in range(len(windows) - 1 - args.worker, -1, -2):
                dest = collection / f"episode-{i:03}.pt"
                if dest.exists():
                    break
                payload = expert.collect_episode(model, windows[i], 42000 + round_num * 100 + i)
                temporary = Path(staging) / dest.name
                save_checkpoint(temporary, payload)
                try:
                    dest.hardlink_to(temporary)
                except FileExistsError:
                    pass
                else:
                    saved += 1
                temporary.unlink()
        print(f"Worker {args.worker} saved {saved} rollouts for round {round_num}", flush=True)


if __name__ == "__main__":
    main()
