"""Download only the pinned pretrain encoder/config and verify published hashes."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "configs/dependencies.json").read_text())["xela_checkpoint"]
base = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/"
dest = ROOT / "checkpoints/tactile-jepa-xela"
dest.mkdir(parents=True, exist_ok=True)


def download(name):
    target = dest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(base + name, timeout=120) as source, partial.open("wb") as out:
        while block := source.read(1024 * 1024):
            out.write(block)
    partial.replace(target)
    return target


manifest = download("SHA256SUMS")
hashes = {}
for line in manifest.read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    hashes[name.lstrip("*./")] = digest
for name in ("pretrain/encoder.safetensors", "pretrain/training_config.yaml"):
    if name not in hashes:
        raise RuntimeError(f"No published checksum for {name}")
    target = dest / name
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != hashes[name]:
        target = download(name)
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != hashes[name]:
        raise RuntimeError(f"Checksum mismatch: {name}")
    print(f"Verified {name}: {actual}")
(dest / "revision.txt").write_text(spec["revision"] + "\n")
