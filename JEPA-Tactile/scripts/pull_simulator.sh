#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export APPTAINER_CACHEDIR="$ROOT/.cache/apptainer"
export APPTAINER_TMPDIR="${SLURM_TMPDIR:-/tmp}"
export APPTAINER_MKSQUASHFS_PROCS=4
mkdir -p "$APPTAINER_CACHEDIR" "$ROOT/containers" "$ROOT/logs"
python3 - "$ROOT" "$APPTAINER_TMPDIR" <<'PY'
import shutil, sys
for path, gib in ((sys.argv[1], 12), (sys.argv[2], 32)):
    free = shutil.disk_usage(path).free / 2**30
    if free < gib:
        raise SystemExit(f'{path}: {free:.1f} GiB free; need at least {gib} GiB for this pull')
PY
apptainer pull --disable-cache "$ROOT/containers/isaac-sim-5.1.0.sif" \
  docker://nvcr.io/nvidia/isaac-sim@sha256:93b0f99635ab126fb5b33298d513c11520f119f0ee60ff8414ccef67ea977829
sha256sum "$ROOT/containers/isaac-sim-5.1.0.sif" > "$ROOT/logs/simulator-sif.sha256"
