#!/bin/bash
#SBATCH --job-name=rl-action-effects
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
shift
export APPTAINER_BINDPATH="$root:$root"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
if [[ $# == 0 ]]; then set -- --output "$root/action-effects"; fi
exec bash scripts/spatial_tactile/container.sh -m scripts.reorientation_diagnostics.intervention "$@"
