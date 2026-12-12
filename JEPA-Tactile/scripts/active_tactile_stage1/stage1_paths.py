"""Stage 1 paths, immutable publication, and stock cube rotation conventions."""
import hashlib
import json
from pathlib import Path

ROOT=Path("runs/active-tactile-distillation/stage1")
TEACHER=Path("runs/four-workstreams-v2/B/training/B2-native/checkpoints/update-20250.pt")
MODALITIES=("rgb","f6","joint_pos","joint_vel","previous")
GROUPS=("broad","hold","small5","small15","small30","explore")
HORIZONS=(0,16,32,64,128,256,512)


def atomic(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
        return h.hexdigest()
