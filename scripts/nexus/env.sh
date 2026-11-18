#!/bin/bash
# Source this on the UMIACS Nexus cluster (login or compute node) before running
# anything in this repo:   source scripts/nexus/env.sh
#
# Layout (home quota is ~30 GB and nearly full, so everything heavy lives on
# gamma-scratch):
#   $TACJEPA_REPO  git checkout (this repo)                 /nfshomes/glcai/tac_jepa_ac
#   $TACJEPA_WORK  venv, Isaac Gym binary, caches, data, runs, videos
export TACJEPA_REPO=${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}
export TACJEPA_WORK=${TACJEPA_WORK:-/fs/gamma-scratch/glcai/tac_jepa_ac}
export ISAACGYM_ROOT=${ISAACGYM_ROOT:-$TACJEPA_WORK/IsaacGym_Preview_TacSL_Package}

# Environment modules (python 3.8 is required by the Isaac Gym Preview binary).
if [ -f /usr/share/Modules/init/bash ]; then
    source /usr/share/Modules/init/bash
    module load Python3/3.8.19 >/dev/null 2>&1
    module load ffmpeg/7.1 >/dev/null 2>&1 || true
fi

# Keep every cache off the (full) home directory.
export PIP_CACHE_DIR=$TACJEPA_WORK/cache/pip
export HF_HOME=$TACJEPA_WORK/cache/hf
export TORCH_EXTENSIONS_DIR=$TACJEPA_WORK/cache/torch_extensions
export MPLCONFIGDIR=$TACJEPA_WORK/cache/mpl
export XDG_CACHE_HOME=$TACJEPA_WORK/cache/xdg
export PYTHONNOUSERSITE=1

# Isaac Gym's gym_38.so links against libpython3.8.so.1.0 (shipped by the module).
export LD_LIBRARY_PATH=/opt/local/stow/Python3-3.8.19/lib:$TACJEPA_WORK/env/lib:${LD_LIBRARY_PATH:-}

# Vulkan ICD for headless rendering on GPU nodes (camera sensors / viewer frames).
# Nexus GPU nodes ship the NVIDIA driver without a system ICD manifest, so fall
# back to a generated manifest that points at the driver's Vulkan library.
unset VK_ICD_FILENAMES
for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json \
           /etc/vulkan/icd.d/nvidia_icd.x86_64.json /usr/share/vulkan/icd.d/nvidia_icd.x86_64.json; do
    if [ -f "$icd" ]; then export VK_ICD_FILENAMES=$icd; break; fi
done
if [ -z "${VK_ICD_FILENAMES:-}" ]; then
    mkdir -p "$TACJEPA_WORK/vulkan"
    if [ ! -f "$TACJEPA_WORK/vulkan/nvidia_icd.json" ]; then
        cat > "$TACJEPA_WORK/vulkan/nvidia_icd.json" <<'JSON'
{
    "file_format_version" : "1.0.0",
    "ICD": {
        "library_path": "libGLX_nvidia.so.0",
        "api_version" : "1.3.277"
    }
}
JSON
    fi
    export VK_ICD_FILENAMES=$TACJEPA_WORK/vulkan/nvidia_icd.json
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Repos importable without installing (tactile_jepa_adapter.py lives at the
# manifeel-isaacgymenvs root; tactile_ssl at the tactile root; jepa_tactile - the
# ForceJEPA classes merged from merged-shane-jai - at the JEPA-Tactile root).
export PYTHONPATH=$TACJEPA_REPO/manifeel-isaacgymenvs:$TACJEPA_REPO/tactile:$TACJEPA_REPO/JEPA-Tactile:${PYTHONPATH:-}

if [ -f "$TACJEPA_WORK/env/bin/activate" ]; then
    # shellcheck disable=SC1090
    source "$TACJEPA_WORK/env/bin/activate"
fi
