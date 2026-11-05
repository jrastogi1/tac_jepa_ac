#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export APPTAINER_CACHEDIR="$ROOT/.cache/apptainer"
export APPTAINER_TMPDIR="${SLURM_TMPDIR:-/tmp}"
export APPTAINER_MKSQUASHFS_PROCS=4
mkdir -p "$ROOT/containers" "$ROOT/logs" "$APPTAINER_CACHEDIR"
python3 - "$ROOT" "$APPTAINER_TMPDIR" <<'PY'
import shutil, sys
for path, gib in ((sys.argv[1], 16), (sys.argv[2], 40)):
    free = shutil.disk_usage(path).free / 2**30
    if free < gib:
        raise SystemExit(f'{path}: {free:.1f} GiB free; need at least {gib} GiB')
PY
apptainer pull --disable-cache "$ROOT/containers/isaac-sim-6.0.0.sif" \
  docker://nvcr.io/nvidia/isaac-sim@sha256:a9d06fb72cc2b39b2bf1cacc002e9f7cd1a5bbe3c3cfbbcf2e6de3a1d726d101
sha256sum "$ROOT/containers/isaac-sim-6.0.0.sif" > "$ROOT/logs/renderer-sif.sha256"
