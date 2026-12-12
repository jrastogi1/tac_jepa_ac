#!/bin/bash
#SBATCH --job-name=rl-position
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
if [[ ! -s "$root/position/complete.json" ]]; then
    bash "$runner" -m scripts.reorientation_diagnostics.position --output "$root/position" --prior "$root/absolute-diverse/best.pt"
fi
bash "$runner" -m scripts.reorientation_diagnostics.sensor_rollout --continuity --confidence-cutoff .008 \
    --output "$root/sensor-rollout-position" --prior "$root/absolute-diverse/best.pt" \
    --position-checkpoint "$root/position/best.pt"
test -s "$root/sensor-rollout-position/complete.json"
