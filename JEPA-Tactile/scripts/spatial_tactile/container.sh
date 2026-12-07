#!/usr/bin/env bash
# Match the verified Isaac Sim image and code binds, with process-local Kit state.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
command -v nvidia-smi >/dev/null
state=$(mktemp -d "/tmp/tactile-isaac-${SLURM_JOB_ID:-local}-XXXXXX")
trap 'rm -rf -- "$state"' EXIT
mkdir -p "$state/home" "$state/cache" "$state/data/documents/Kit/shared" "$state/logs" "$state/tmp"
temp_mount="/tmp/spatial-runtime-$(basename "$state")"
export APPTAINERENV_TMPDIR="$temp_mount"
# Do not send core files from simulator startup faults to the workspace.
ulimit -c 0
apptainer exec --nv --cleanenv \
  --home "$state/home:/root" \
  --bind "$root:/workspace" \
  --bind "$state/cache:/isaac-sim/kit/cache" \
  --bind "$state/data:/isaac-sim/kit/data" \
  --bind "$state/logs:/isaac-sim/kit/logs" \
  --bind "$state/tmp:$temp_mount" \
  "$root/containers/isaac-sim-5.1.0.sif" \
  bash -c '
    set -euo pipefail
    export ACCEPT_EULA=Y PRIVACY_CONSENT=N PYTHONUNBUFFERED=1
    export PYTHONPATH="/workspace:/workspace/.sim-site:/workspace/external/IsaacLab/source/isaaclab:/workspace/external/IsaacLab/source/isaaclab_assets:/workspace/external/IsaacLab/source/isaaclab_tasks:/workspace/external/IsaacLab/source/isaaclab_contrib:${PYTHONPATH:-}"
    cd /workspace
    exec /isaac-sim/python.sh "$@"
  ' bash "$@"
