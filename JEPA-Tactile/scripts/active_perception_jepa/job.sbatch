#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G
#SBATCH --time=01:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
diag=/fs/nexus-scratch/shane10j/r-lewm-diagnostics
rotation=/fs/nexus-scratch/shane10j/rotation-supervised-lewm
export APPTAINER_BINDPATH="$out:$out,$diag:$diag,$rotation:$rotation"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
bash scripts/spatial_tactile/container.sh -m scripts.active_perception_jepa.teacher measure --output "$out" --shard "$SLURM_ARRAY_TASK_ID"
test -s "$out/shard-$SLURM_ARRAY_TASK_ID.json"
