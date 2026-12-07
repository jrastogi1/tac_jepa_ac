#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=12:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
phase="${2:?}"
export APPTAINER_BINDPATH="$out:$out"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID:?}"
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_OPENBLAS_NUM_THREADS=2
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv -l 5 > "$out/logs/gpu-$phase-$SLURM_JOB_ID.csv" &
gpu_logger=$!
trap 'kill "$gpu_logger" 2>/dev/null || true' EXIT
if [[ "$phase" == smoke ]]; then
    bash scripts/spatial_tactile/container.sh -m unittest discover -s scripts/tp_vjepa21/tests -v
fi
bash scripts/spatial_tactile/container.sh -m scripts.tp_vjepa21.train "$phase" --output "$out"
if [[ "$phase" == smoke ]]; then
    test -s "$out/training/smoke-pass.json"
else
    test -s "$out/training/complete.json"
fi
