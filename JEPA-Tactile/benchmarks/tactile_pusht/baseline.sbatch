#!/bin/bash
#SBATCH --job-name=pusht-baseline
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
set -euo pipefail
export PUSHT_RUNTIME="${PUSHT_RUNTIME:-${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht}"
export PUSHT_DATA="${PUSHT_DATA:-${SLURM_SUBMIT_DIR:-$PWD}/data}"
cd "${SLURM_SUBMIT_DIR:?}"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME}"
data="${PUSHT_DATA:?Set PUSHT_DATA}"
output="${1:?Provide the absolute baseline output directory}"
checkpoint="$runtime/Fast-lewm_pusht_object.ckpt"
python="$runtime/.venv/bin/python"
mkdir -p "$output"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$python" -m benchmarks.tactile_pusht.source verify "$runtime" --device cuda
"$python" -m benchmarks.tactile_pusht.source inspect "$data/pusht_expert_train.h5" "$output/source-data.json"
cp "$runtime/environment.lock.txt" "$output/environment.lock.txt"
printf '%s\n' "${SLURM_JOB_ID:?}" > "$output/slurm-job-id.txt"
for variant in default consistency; do
    weight=0
    if [[ "$variant" = consistency ]]; then
        weight=1
    fi
    "$python" -u -m benchmarks.tactile_pusht.official_metrics "$runtime" cuda \
        --config-name=pusht "eval.dataset_path=$data/pusht_expert_train.h5" \
        "eval.ckpt_path=$checkpoint" "hydra.run.dir=$output/$variant" \
        "plan_config.consistency_loss_weight=$weight"
done
"$python" -m benchmarks.tactile_pusht.report --run "Fast-LeWM" "$output/default/measurements.json" \
    --run "Fast-LeWM + consistency" "$output/consistency/measurements.json" --output "$output/summary"
"$python" -m benchmarks.tactile_pusht.gates \
    --baseline "$output/default/measurements.json" --output "$output/qualification.json"
