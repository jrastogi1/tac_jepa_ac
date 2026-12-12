#!/bin/bash
#SBATCH --job-name=pusht-heldout-diagnostics
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
out="${2:?}"
python=${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
mkdir -p "$out/logs" "$out/smoke"
if [[ ! -s "$out/contact-bank.json" ]]; then
    "$python" -u -m benchmarks.tactile_pusht.heldout_diagnostics "$root" "$out" bank
fi
ln -sf "$out/contact-bank.json" "$out/smoke/contact-bank.json"
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#gpus[@]} == 4 ]]
dispatch() {
    local destination="$1"
    shift
    local gpu status=0
    local -a pids=()
    for gpu in "${gpus[@]}"; do
        CUDA_VISIBLE_DEVICES="$gpu" "$python" -u -m benchmarks.tactile_pusht.heldout_queue "$root" "$destination" "$@" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=$?
    done
    return "$status"
}
if [[ ! -e "$out/smoke-passed" ]]; then
    dispatch "$out/smoke" --smoke
    date -Is > "$out/smoke-passed"
fi
dispatch "$out"
"$python" -m benchmarks.tactile_pusht.heldout_report "$root" "$out"
