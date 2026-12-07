"""Summarize cumulative training metrics across the RGB pipeline handoff."""
import json
import sys
from pathlib import Path

from benchmarks.tactile_pusht.source import save_json


def read(path):
    return json.loads(path.read_text())


def main(out):
    checkpoint = out / "checkpoints/student/curriculum"
    profile = read(checkpoint / "rgb-profile.json")
    handoff = read(checkpoint / "rgb-handoff.json")
    rows = [read(path) for path in sorted((checkpoint / "metrics").glob("*.json"))]
    original = next(row for row in rows if row["step"] == handoff["step"])
    latest = rows[-1]
    optimized_seconds = latest["wall_seconds"] - original["wall_seconds"]
    for spatial in ("0.25", "0.5"):
        before = profile["results"][f"{spatial}/False"]["seconds_per_step"]
        after = profile["results"][f"{spatial}/True"]["seconds_per_step"]
        profile["results"][f"{spatial}/True"]["speedup"] = before / after
    evaluations = {}
    for phase, split in (("student", "validation"), ("final", "final")):
        for path in (out / "evaluations" / phase / "curriculum" / split).glob("*/measurements.json"):
            cell = read(path)
            evaluations[f"{split}/{path.parent.name}"] = {
                "wall_seconds_this_session": cell["wall_seconds_this_session"],
                "rollout_inference_seconds": cell["summary"]["inference_seconds"],
            }
    save_json(out / "profiling/rgb-compute.json", {
        "original_training": {"updates": original["step"], "gpu_seconds": original["wall_seconds"]},
        "rgb_store": {k: v for k, v in read(out / "rgb-store/manifest.json").items() if k != "offsets"},
        "optimized_training": {"updates": latest["step"] - original["step"], "gpu_seconds": optimized_seconds},
        "evaluation": evaluations,
        "benchmark": profile,
    })


if __name__ == "__main__":
    main(Path(sys.argv[1]))
