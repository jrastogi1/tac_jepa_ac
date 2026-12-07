"""Combine disjoint Stage 1 collector shards after all workers finish."""
from collections import Counter
from stage1_paths import ROOT,atomic,read,sha

root=ROOT/"dataset"
parts=[read(root/f"complete-worker-{i}.json") for i in range(3)]
envs=[read(root/f"environment-worker-{i}.json") for i in range(3)]
if any(e!=envs[0] for e in envs[1:]):
    raise ValueError("Collector environments or renderer configurations differ")
rows=sorted((r for part in parts for r in part["shards"]),key=lambda r:r["episode"])
expected=dict(broad=1024,hold=128,small5=128,small15=128,small30=128,explore=512)
if Counter(r["group"] for r in rows)!=expected or [r["episode"] for r in rows]!=list(range(820001,822049)):
    raise ValueError("Collection does not have the registered episode IDs and distribution")
if len({(r["reset_seed"],r["lane"]) for r in rows})!=2048:
    raise ValueError("Reset reuse across workers")
from pathlib import Path
if any(sha(Path(r["path"]))!=r["sha256"] for r in rows):
    raise ValueError("A collection shard failed its checksum")
atomic(root/"environment.json",envs[0])
atomic(root/"complete.json",dict(episodes=2048,transitions=sum(r["frames"] for r in rows),
    seconds=max(p["seconds"] for p in parts),workers=3,shards=rows))
