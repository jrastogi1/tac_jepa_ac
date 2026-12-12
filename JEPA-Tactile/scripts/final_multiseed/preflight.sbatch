#!/bin/bash
#SBATCH --job-name=pusht-seed-check
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:35:00
set -euo pipefail
export JEPA_TACTILE_ROOT="${JEPA_TACTILE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${SLURM_SUBMIT_DIR:?}"
root="$PWD/runs/tactile-pusht"
out="${1:?}"
python=${JEPA_TACTILE_ROOT}/data/tactile-pusht-lewam/transfer/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
export MPLCONFIGDIR="$out/.matplotlib"
nvidia-smi
for mode in progressive abrupt; do
    flags=()
    if [[ "$mode" == abrupt ]]; then flags=(--abrupt); fi
    for task in collect merge; do
        for stage in -1 0; do
            "$python" -u -m benchmarks.tactile_lewam.curriculum_dagger "$task" "$root" "$out/$mode" --integration-start --seed 123 --collection-workers 1 --smoke --stage "$stage" "${flags[@]}"
        done
    done
    "$python" -u -m benchmarks.tactile_lewam.curriculum_dagger train "$root" "$out/$mode" --integration-start --seed 123 --smoke --stage 0 "${flags[@]}"
done
for bank in expert ood; do
    "$python" -u -m benchmarks.tactile_lewam.curriculum_dagger evaluate "$root" "$out/abrupt" --integration-start --seed 123 --smoke --bank "$bank" --mode best_of_k --eval-step 1
done
