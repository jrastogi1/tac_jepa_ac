#!/bin/bash
#SBATCH --job-name=pusht-seed-protocol
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -euo pipefail
export JEPA_TACTILE_ROOT="${JEPA_TACTILE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
root="${1:?}"
out="${2:?}"
cd "${3:?}"
runtime=${JEPA_TACTILE_ROOT}/data/tactile-pusht-lewam
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
for method in B D; do
    for bank in regular ood; do
        "$runtime/transfer/bin/python" -u -m scripts.final_multiseed.task evaluate "$root" "$out" 42 "$method" --bank "$bank" --mode deterministic --smoke
    done
done
"$runtime/transfer/bin/python" -u -m scripts.final_multiseed.mask_check "$root" "$out"
