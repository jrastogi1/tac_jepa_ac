# Sourced by every sbatch job in this directory.
set -euo pipefail
export TACJEPA_REPO=${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}
source "$TACJEPA_REPO/scripts/nexus/env.sh"
source "$TACJEPA_REPO/scripts/nexus/stage_isaacgym.sh"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1   # stage logs are read live (monitoring); block-buffered stdout hides progress for minutes
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$TACJEPA_WORK/logs"
cd "$TACJEPA_REPO/manifeel-isaacgymenvs"
echo "== $(date) host=$(hostname) job=${SLURM_JOB_ID:-none} cwd=$(pwd)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
ls /etc/vulkan/icd.d/ 2>/dev/null || true
echo "VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-unset}"
python -c "import isaacgym; from isaacgym import gymapi; import torch; print('isaacgym', isaacgym.__file__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
