#!/bin/bash
# Stage the Isaac Gym binary package onto node-local disk and put it first on
# PYTHONPATH. Needed because carb's plugin loader segfaults when the bindings
# live on NFS (readdir returns d_type=0 -> "unknown type for the object ..." then
# SIGSEGV). Source this (after env.sh) on every node that imports isaacgym:
#   source scripts/nexus/stage_isaacgym.sh
SRC=${ISAACGYM_ROOT:-/fs/gamma-scratch/glcai/tac_jepa_ac/IsaacGym_Preview_TacSL_Package}
LOCAL_ISAACGYM=""
for base in /scratch0 /scratch1 /scratch2 /tmp; do
    if [ -d "$base" ] && [ -w "$base" ]; then
        LOCAL_ISAACGYM="$base/$(whoami)/IsaacGym_Preview_TacSL_Package"
        break
    fi
done
if [ -z "$LOCAL_ISAACGYM" ]; then
    echo "[stage_isaacgym] no writable local disk found; using NFS copy (may crash)" >&2
    export ISAACGYM_LOCAL="$SRC"
else
    mkdir -p "$(dirname "$LOCAL_ISAACGYM")"
    # rsync is incremental: ~8 s for the first copy, <1 s afterwards.
    if ! rsync -a --delete "$SRC/" "$LOCAL_ISAACGYM/" 2>/dev/null; then
        echo "[stage_isaacgym] rsync failed; using NFS copy" >&2
        LOCAL_ISAACGYM="$SRC"
    fi
    export ISAACGYM_LOCAL="$LOCAL_ISAACGYM"
fi
export PYTHONPATH="$ISAACGYM_LOCAL/isaacgym/python:${PYTHONPATH:-}"
echo "[stage_isaacgym] isaacgym from $ISAACGYM_LOCAL"
