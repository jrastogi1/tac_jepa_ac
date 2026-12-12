#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
export APPTAINER_BINDPATH="$out:$out"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_OPENBLAS_NUM_THREADS=2
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv -l 5 > "$out/logs/gpu-cooldown-$SLURM_JOB_ID.csv" &
gpu_logger=$!
trap 'kill "$gpu_logger" 2>/dev/null || true' EXIT
bash scripts/spatial_tactile/container.sh -m scripts.tp_vjepa21.cooldown "$out"
test -s "$out/cooldown-decision.json"
