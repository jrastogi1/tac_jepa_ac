#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
export APPTAINER_BINDPATH="$out:$out"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
bash scripts/spatial_tactile/container.sh -m scripts.tp_vjepa21.audit_sim "$out/articulation.json"
test -s "$out/articulation.json"
