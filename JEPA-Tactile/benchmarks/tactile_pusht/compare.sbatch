#!/bin/bash
#SBATCH --job-name=pusht-compare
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
root="${1:?Pass the absolute experiment directory}"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME}"
data="${PUSHT_DATA:?Set PUSHT_DATA}/pusht_expert_train.h5"
python="$runtime/.venv/bin/python"
seed="${PUSHT_TRAIN_SEED:-42}"
teacher="$root/teacher-joint/best.pt"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$root/.matplotlib"
evaluation=(--runtime "$runtime" --source "$data" --replay "$root/replay" --split "$root/splits.json" --protocol test)
"$python" -u -m benchmarks.tactile_pusht.evaluate vision "${evaluation[@]}" --output "$root/vision-test"
"$python" -u -m benchmarks.tactile_pusht.evaluate full "${evaluation[@]}" --checkpoint "$teacher" --output "$root/teacher-test"
labels=("Blind from scratch" "Abrupt distillation" "Fixed visual dropout" "Progressive masking" "Blind self-prediction" "Tactile only" "Proprioception only")
variants=(scratch abrupt fixed curriculum blind-self tactile proprio)
rows=(--run "Official checkpoint reference" "$root/vision-test/measurements.json" --run "Multimodal teacher" "$root/teacher-test/measurements.json")
training=(--training "Teacher adaptation" "$root/teacher-adapt/metrics.jsonl" --training "Teacher joint" "$root/teacher-joint/metrics.jsonl")
diagnostics=(--diagnostics "Teacher" "$root/teacher-qualification/diagnostics.json")
for i in "${!variants[@]}"; do
    where="$root/${variants[i]}-$seed"
    rows+=(--run "${labels[i]}" "$where/test/measurements.json")
    training+=(--training "${labels[i]}" "$where/metrics.jsonl")
    diagnostics+=(--diagnostics "${labels[i]}" "$where/diagnostics.json")
done
"$python" -m benchmarks.tactile_pusht.report "${rows[@]}" --output "$root/comparison-$seed"
shopt -s nullglob
progress=()
for stage in "$root/curriculum-$seed"/stages/*/measurements.json; do
    progress+=(--evaluation "$stage")
done
"$python" -m benchmarks.tactile_pusht.figures "${training[@]}" "${diagnostics[@]}" "${progress[@]}" --output "$root/comparison-$seed"
