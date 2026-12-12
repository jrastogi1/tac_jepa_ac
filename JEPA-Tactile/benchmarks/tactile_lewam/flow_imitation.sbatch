#!/bin/bash
#SBATCH --job-name=pusht-flow-imitation
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa4000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
out="${2:?}"
python=${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam/transfer/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
mkdir -p "$out/logs" "$out/configs" "$out/checkpoints" "$out/dagger_data" "$out/evaluations" "$MPLCONFIGDIR"
IFS=, read -r gpu0 gpu1 <<< "${CUDA_VISIBLE_DEVICES:?}"
run() {
    local gpu="$1" destination="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" "$python" -u -m benchmarks.tactile_lewam.flow_imitation "$root" "$destination" "$@"
}
if [[ ! -e "$out/smoke-passed" ]]; then
    run "$gpu0" "$out/smoke" smoke
    date -Is > "$out/smoke-passed"
fi
run "$gpu0" "$out" train --step 5000
baseline() {
    local gpu="$1" name="$2"
    run "$gpu" "$out" train --name "$name"
    run "$gpu" "$out" evaluate --name "$name" --step 12000
    run "$gpu" "$out" evaluate --name "$name" --step 17000
}
baseline "$gpu0" bc-flow >"$out/logs/bc-flow-$SLURM_JOB_ID.log" 2>&1 &
bc=$!
baseline "$gpu1" dagger-flow >"$out/logs/dagger-flow-$SLURM_JOB_ID.log" 2>&1 &
dagger=$!
status=0
wait "$bc" || status=$?
wait "$dagger" || status=$?
run "$gpu0" "$out" report
exit "$status"
