#!/bin/bash
# One-shot (idempotent) environment setup on the Nexus cluster login node.
#   bash scripts/nexus/setup_env.sh
# Creates $TACJEPA_WORK/env (python 3.8 venv), installs pinned deps, the
# Isaac Gym TacSL python bindings, and the repo packages in editable mode.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$TACJEPA_WORK"/{cache/pip,cache/hf,cache/torch_extensions,cache/mpl,cache/xdg,runs,data,videos,logs}
if [ ! -f "$TACJEPA_WORK/env/bin/activate" ]; then
    python3 -m venv "$TACJEPA_WORK/env"
fi
# shellcheck disable=SC1090
source "$TACJEPA_WORK/env/bin/activate"
python -m pip install --upgrade "pip<24.1" wheel "setuptools<70"
python -m pip install -r "$TACJEPA_REPO/scripts/nexus/requirements-nexus.txt"
# repo packages (deps already pinned above)
python -m pip install --no-deps -e "$TACJEPA_REPO/manifeel-isaacgymenvs"
# tactile_ssl declares python>=3.10 but carries a local py3.8 compat patch
python -m pip install --no-deps --ignore-requires-python -e "$TACJEPA_REPO/tactile"
if [ -d "$ISAACGYM_ROOT/isaacgym/python" ]; then
    python -m pip install --no-deps -e "$ISAACGYM_ROOT/isaacgym/python"
else
    echo "[setup] Isaac Gym package not found at $ISAACGYM_ROOT - run download_isaacgym.sh, then re-run this script."
fi
python - <<'PY'
try:
    import isaacgym  # noqa  (must precede torch)
    from isaacgym import gymapi  # noqa
    print("isaacgym import OK (gymtorch extension builds on first use)")
except Exception as e:
    print("isaacgym import failed:", type(e).__name__, e)
import torch, numpy, gym, hydra, omegaconf, rl_games, safetensors, einops
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("numpy", numpy.__version__, "gym", gym.__version__, "hydra", hydra.__version__)
import tactile_ssl.model.xela_transformer  # py3.8-compat clone
print("tactile_ssl import OK")
PY
echo "[setup] done: $TACJEPA_WORK/env"
