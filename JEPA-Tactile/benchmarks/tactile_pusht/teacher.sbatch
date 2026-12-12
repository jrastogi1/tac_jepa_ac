#!/bin/bash
#SBATCH --job-name=pusht-teacher
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=2-00:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?Pass the absolute experiment directory}"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME}"
data="${PUSHT_DATA:?Set PUSHT_DATA}/pusht_expert_train.h5"
python="$runtime/.venv/bin/python"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$root/.matplotlib"
checkpoint="$runtime/Fast-lewm_pusht_object.ckpt"
mkdir -p "$root"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [[ ! -s "$root/instrumented/measurements.json" ]]; then
    "$python" -u -m benchmarks.tactile_pusht.official_metrics "$runtime" cuda \
        --tactile-instrumented --config-name=pusht "eval.dataset_path=$data" \
        "eval.ckpt_path=$checkpoint" "hydra.run.dir=$root/instrumented"
fi
"$python" -m benchmarks.tactile_pusht.gates \
    --baseline "$root/baseline/default/measurements.json" \
    --instrumented "$root/instrumented/measurements.json" --output "$root/teacher-gate.json"
for attempt in $(seq 1 180); do
    if [[ -s "$root/replay/validation.json" ]]; then break; fi
    sleep 10
done
test -s "$root/replay/validation.json"
if [[ ! -s "$root/smoke-diagnostics.json" ]]; then
    echo "CPU smoke workflow has not completed" >&2
    exit 1
fi
common=(--runtime "$runtime" --replay "$root/replay" --gate "$root/teacher-gate.json")
"$python" -u -m benchmarks.tactile_pusht.train adapt "${common[@]}" --output "$root/teacher-adapt"
"$python" -u -m benchmarks.tactile_pusht.train joint "${common[@]}" --output "$root/teacher-joint" \
    --initialize "$root/teacher-adapt/best.pt"
teacher="$root/teacher-joint/best.pt"
evaluation=(--runtime "$runtime" --source "$data" --replay "$root/replay" --split "$root/splits.json")
"$python" -u -m benchmarks.tactile_pusht.evaluate full "${evaluation[@]}" --protocol official \
    --checkpoint "$teacher" --output "$root/teacher-qualification"
"$python" -u -m benchmarks.tactile_pusht.diagnose "${evaluation[@]}" --mode full \
    --checkpoint "$teacher" --output "$root/teacher-qualification/diagnostics.json"
"$python" -m benchmarks.tactile_pusht.gates \
    --baseline "$root/baseline/default/measurements.json" --instrumented "$root/instrumented/measurements.json" \
    --teacher "$root/teacher-qualification/measurements.json" \
    --diagnostics "$root/teacher-qualification/diagnostics.json" --output "$root/student-gate.json"
