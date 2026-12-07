"""Evaluate which changes in PPO weights disrupt the archived oracle controller."""
import itertools
import json
from pathlib import Path

import torch


ROOT = Path("runs/relative-touch-so3")
INITIAL = Path("runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt")
CONTINUATION = Path("runs/tactile-literature-followup/r87-clean-production")


def prepare():
    early = torch.load(INITIAL, map_location="cpu", weights_only=True)
    late = torch.load(CONTINUATION / "update-01526.pt", map_location="cpu", weights_only=True)
    matrix = []
    for switches in itertools.product([False, True], repeat=3):
        parts = [p for p, change in zip(("embedding", "memory", "motor"), switches) if change]
        if len(parts) in (0, 3):
            continue  # Exact endpoints already evaluated in the checkpoint sweep.
        folder = ROOT / "motor-transplants" / "-".join(parts)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "student.pt"
        state = {k: (late if k.split(".")[0] in parts else early)["model"][k]
                 for k in early["model"]}
        torch.save(dict(model=state, model_config=early["model_config"], manifest=early["manifest"]), path)
        matrix.append(dict(checkpoint=str(path), output=str(folder), panel="distill",
                           index=0, amount=0, noise="clean", retention="10cm"))
    (ROOT / "transplant-matrix.json").write_text(json.dumps(matrix, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
