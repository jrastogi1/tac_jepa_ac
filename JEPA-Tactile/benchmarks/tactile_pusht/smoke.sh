#!/usr/bin/env bash
set -euo pipefail
python="${PUSHT_SMOKE_PYTHON:-${PUSHT_RUNTIME:?}/.venv/bin/python}"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME}"
data="${PUSHT_DATA:?Set PUSHT_DATA}/pusht_expert_train.h5"
out="${1:?Provide an output directory}"
device="${2:-cpu}"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$out"
"$python" -m unittest discover -s benchmarks/tactile_pusht -t . -v
if [[ ! -f "$out/replay-smoke/validation.json" ]]; then
    "$python" -m benchmarks.tactile_pusht.source inspect "$data" "$out/source-data.json"
    "$python" -m benchmarks.tactile_pusht.source select "$data" "$out/splits-smoke.json" \
        --train 12 --validation 4 --test 4 --seed 43
    "$python" -m benchmarks.tactile_pusht.replay --smoke --source "$data" \
        --source-report "$out/source-data.json" --split "$out/splits-smoke.json" --output "$out/replay-smoke"
    "$python" -m benchmarks.tactile_pusht.validate --smoke --root "$out/replay-smoke" \
        --split "$out/splits-smoke.json" --source-report "$out/source-data.json"
fi
common=(--smoke --device "$device" --steps 2 --batch-size 2 --runtime "$runtime" --replay "$out/replay-smoke")
"$python" -m benchmarks.tactile_pusht.train adapt "${common[@]}" --output "$out/smoke-adapt"
"$python" -m benchmarks.tactile_pusht.train joint "${common[@]}" --output "$out/smoke-joint" \
    --initialize "$out/smoke-adapt/best.pt"
teacher="$out/smoke-joint/best.pt"
for variant in abrupt curriculum fixed scratch blind-self tactile proprio; do
    args=()
    case "$variant" in
        scratch) ;;
        blind-self) args=(--initialize "$teacher");;
        *) args=(--initialize "$teacher" --teacher "$teacher");;
    esac
    "$python" -m benchmarks.tactile_pusht.train "$variant" "${common[@]}" --output "$out/smoke-$variant" "${args[@]}"
done
"$python" -m benchmarks.tactile_pusht.evaluate blind --smoke --device "$device" --episodes 2 \
    --runtime "$runtime" --source "$data" --replay "$out/replay-smoke" --split "$out/splits-smoke.json" \
    --checkpoint "$out/smoke-abrupt/best.pt" --teacher "$teacher" --output "$out/smoke-blind-eval"
"$python" -m benchmarks.tactile_pusht.diagnose --device "$device" --batches 2 --counterfactuals 2 \
    --runtime "$runtime" --source "$data" --replay "$out/replay-smoke" --split "$out/splits-smoke.json" \
    --checkpoint "$out/smoke-abrupt/best.pt" --teacher "$teacher" --output "$out/smoke-diagnostics.json"
"$python" -m benchmarks.tactile_pusht.report --run "Blind smoke" "$out/smoke-blind-eval/measurements.json" \
    --output "$out/smoke-figures"
