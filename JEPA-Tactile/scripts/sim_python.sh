#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v nvidia-smi >/dev/null; then
  echo 'Run this script on an allocated RTX GPU node.' >&2
  exit 1
fi
mkdir -p "$ROOT/.cache/sim-home" "$ROOT/.cache/kit" "$ROOT/.sim-site" \
  "$ROOT/.cache/kit-data/documents/Kit/shared" "$ROOT/.cache/kit-logs"
exec apptainer exec --nv --cleanenv \
  --home "$ROOT/.cache/sim-home:/root" \
  --bind "$ROOT:/workspace" \
  --bind "$ROOT/.cache/kit:/isaac-sim/kit/cache" \
  --bind "$ROOT/.cache/kit-data:/isaac-sim/kit/data" \
  --bind "$ROOT/.cache/kit-logs:/isaac-sim/kit/logs" \
  "$ROOT/containers/isaac-sim-5.1.0.sif" \
  bash -c '
    set -euo pipefail
    export ACCEPT_EULA=Y
    export PRIVACY_CONSENT=N
    export PYTHONUNBUFFERED=1
    export PYTHONPATH="/workspace:/workspace/.sim-site:/workspace/external/IsaacLab/source/isaaclab:/workspace/external/IsaacLab/source/isaaclab_assets:/workspace/external/IsaacLab/source/isaaclab_tasks:/workspace/external/IsaacLab/source/isaaclab_contrib:${PYTHONPATH:-}"
    cd /workspace
    exec /isaac-sim/python.sh "$@"
  ' bash "$@"
