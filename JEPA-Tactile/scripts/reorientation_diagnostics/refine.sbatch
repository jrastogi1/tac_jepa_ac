#!/bin/bash
#SBATCH --job-name=rl-refine-sensor
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:35:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
original=/fs/nexus-scratch/shane10j/rotation-supervised-lewm
export APPTAINER_BINDPATH="$root:$root,$original:$original"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=2
runner=scripts/spatial_tactile/container.sh
if [[ ! -s "$root/absolute-diverse/complete.json" ]]; then
    bash "$runner" -m scripts.reorientation_diagnostics.probe absolute --diverse --updates 1200 \
        --output "$root/absolute-diverse" --prior "$root/absolute/best.pt"
fi
exec bash "$runner" -m scripts.reorientation_diagnostics.sensor_rollout --continuity \
    --output "$root/sensor-rollout-refined" --prior "$root/absolute-diverse/best.pt"
