#!/bin/bash
#SBATCH --job-name=pusht-expert-heldout
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
out="${2:?}"
python=${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
mkdir -p "$out/logs" "$out/smoke" "$MPLCONFIGDIR"
"$python" -u -m benchmarks.tactile_pusht.expert_bank "$root" "$out" \
    "$PUSHT_DATA/pusht_expert_train.h5" \
    ${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam/datasets/pusht.h5
"$python" -u -m benchmarks.tactile_pusht.expert_report "$root" "$out" --audit
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#gpus[@]} == 4 ]]
dispatch() {
    local destination="$1"
    shift
    local gpu status=0
    local -a pids=()
    for gpu in "${gpus[@]}"; do
        CUDA_VISIBLE_DEVICES="$gpu" "$python" -u -m benchmarks.tactile_pusht.heldout_queue \
            "$root" "$destination" --expert "$@" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=$?
    done
    return "$status"
}
if [[ ! -e "$out/smoke-passed" ]]; then
    ln -sfn "$out/bank.json" "$out/smoke/bank.json"
    ln -sfn "$out/trajectories.h5" "$out/smoke/trajectories.h5"
    dispatch "$out/smoke" --smoke
    date -Is > "$out/smoke-passed"
fi
dispatch "$out"
"$python" -m benchmarks.tactile_pusht.expert_report "$root" "$out"
