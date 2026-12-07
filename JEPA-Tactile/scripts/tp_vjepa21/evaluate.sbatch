#!/bin/bash
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="${1:?}"
shift
legacy=/fs/nexus-scratch/shane10j/multimodal-representation-qualification
export APPTAINER_BINDPATH="$out:$out,$legacy:$legacy"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export APPTAINERENV_OMP_NUM_THREADS=2 APPTAINERENV_OPENBLAS_NUM_THREADS=2
if [[ "${1:-}" == smoke-suite ]]; then
    for name in ema raw S0 J1 E3; do
        bash scripts/spatial_tactile/container.sh -m scripts.tp_vjepa21.evaluate --output "$out" --step 0 --model "$name" --smoke
        test -s "$out/probes/$name-00000-smoke/complete.json"
    done
else
    bash scripts/spatial_tactile/container.sh -m scripts.tp_vjepa21.evaluate --output "$out" "$@"
fi
