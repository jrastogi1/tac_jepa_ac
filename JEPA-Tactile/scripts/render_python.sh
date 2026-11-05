#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v nvidia-smi >/dev/null; then
  echo 'Run on an allocated RTX GPU node.' >&2
  exit 1
fi
# Python 3.12 renderer: do not inject the Python 3.11 Lab packages or .sim-site.
mkdir -p "$ROOT/.cache/render-home" "$ROOT/.cache/render-kit" \
  "$ROOT/.cache/render-data/documents/Kit/shared" "$ROOT/.cache/render-logs"
exec apptainer exec --nv --cleanenv \
  --home "$ROOT/.cache/render-home:/root" --bind "$ROOT:/workspace" \
  --bind "$ROOT/.cache/render-kit:/isaac-sim/kit/cache" \
  --bind "$ROOT/.cache/render-data:/isaac-sim/kit/data" \
  --bind "$ROOT/.cache/render-logs:/isaac-sim/kit/logs" \
  "$ROOT/containers/isaac-sim-6.0.0.sif" bash -c '
    set -euo pipefail
    export ACCEPT_EULA=Y PRIVACY_CONSENT=N PYTHONUNBUFFERED=1
    cd /workspace
    exec /isaac-sim/python.sh "$@"
  ' bash "$@"
