#!/bin/bash
#SBATCH --job-name=lewam-cdagger
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa4000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="${1:?}"
out="${2:?}"
variant=()
target=12000
if [[ "${3:-}" == "--integration-start" ]]; then
    variant=(--integration-start)
    target=15000
fi
runtime=${SLURM_SUBMIT_DIR:-$PWD}/data/tactile-pusht-lewam
python="$runtime/transfer/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy MPLCONFIGDIR="$out/.matplotlib"
mkdir -p "$out"/{logs,profiling,configs,.matplotlib,source}
cp benchmarks/tactile_lewam/{curriculum_dagger.py,curriculum_dagger_report.py,curriculum_dagger.sbatch,flow_imitation.py,model.py} "$out/source/"
printf '%s\n' "$SLURM_JOB_ID" >> "$out/logs/slurm-jobs.txt"
IFS=, read -r -a gpu <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#gpu[@]} == 4 ]]
SECONDS=0
record_allocation() {
    printf '{"seconds": %s, "gpus": 4}\n' "$SECONDS" > "$out/profiling/allocation-$SLURM_JOB_ID.json"
}
trap record_allocation EXIT
module=benchmarks.tactile_lewam.curriculum_dagger
run() {
    local task="$1" dest="$2"
    shift 2
    "$python" -u -m "$module" "$task" "$root" "$dest" "${variant[@]}" "$@"
}
join() {
    local p status=0
    for p in "$@"; do wait "$p" || status=$?; done
    return "$status"
}
collect() {
    local dest="$1" stage="$2"
    shift 2
    local folder="$dest/dataset/stage-$((stage+1))"
    [[ "$stage" != -1 ]] || folder="$dest/dataset/validation"
    if [[ -f "$folder/manifest.json" && -f "$folder/cache-manifest.json" ]]; then return; fi
    local worker
    local -a pids=()
    for worker in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="${gpu[$worker]}" run collect "$dest" --stage "$stage" --worker "$worker" "$@" \
            > "$dest/logs/collect-$stage-worker-$worker-$SLURM_JOB_ID.log" 2>&1 &
        pids+=("$!")
    done
    join "${pids[@]}"
    run merge "$dest" --stage "$stage" "$@"
}
train() {
    local size="$1" dest="$2" stage="$3"
    shift 3
    local devices
    devices="$(IFS=,; echo "${gpu[*]:0:size}")"
    if [[ "$size" == 1 ]]; then
        CUDA_VISIBLE_DEVICES="$devices" run train "$dest" --stage "$stage" "$@"
    else
        CUDA_VISIBLE_DEVICES="$devices" "$python" -u -m torch.distributed.run --standalone --nproc_per_node "$size" \
            --module "$module" train "$root" "$dest" --stage "$stage" "${variant[@]}" "$@"
    fi
}
run config "$out"
smoke="$out/smoke"
mkdir -p "$smoke/logs"
if [[ ! -f "$smoke/checkpoints/step-1.pt" ]]; then
    collect "$smoke" -1 --smoke
    collect "$smoke" 0 --smoke
    train 1 "$smoke" 0 --smoke
fi
collect "$out" -1
collect "$out" 0
if [[ ! -f "$out/profiling/training-gpus.json" ]]; then
    for n in 1 2 4; do
        if ! train "$n" "$out" 0 --benchmark > "$out/logs/benchmark-$n-$SLURM_JOB_ID.log" 2>&1; then
            if [[ "$n" == 1 ]]; then exit 1; fi
            echo "Benchmark for $n GPUs failed. See benchmark log."
        fi
    done
    "$python" - "$out" <<'PY'
import json
from pathlib import Path
import sys
folder=Path(sys.argv[1])/"profiling"
scores=[json.loads(p.read_text()) for p in folder.glob("ddp-*.json")]
best=max(scores,key=lambda x:x["steps_per_second"])
(folder/"training-gpus.json").write_text(json.dumps({**best,"benchmarks":scores})+"\n")
PY
fi
size="$("$python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["gpus"])' "$out/profiling/training-gpus.json")"
for stage in 0 1 2 3 4 5; do
    collect "$out" "$stage"
    train "$size" "$out" "$stage"
done
"$python" - "$out" "$target" <<'PY'
import json
from pathlib import Path
import sys
import torch
out=Path(sys.argv[1])
target=int(sys.argv[2])
state=torch.load(out/f"checkpoints/step-{target}.pt",map_location="cpu",weights_only=True,mmap=True)
assert state["step"]==target
(out/"training-complete.json").write_text(json.dumps({"step":state["step"],"optimization_seconds":state["optimization_seconds"]})+"\n")
PY
evaluate() {
    local bank="$1" mode="$2" worker="$3"
    CUDA_VISIBLE_DEVICES="${gpu[$worker]}" run evaluate "$out" --bank "$bank" --mode "$mode" \
        > "$out/logs/eval-$bank-$mode-$SLURM_JOB_ID.log" 2>&1
}
evaluate expert grad 0 & a=$!
evaluate ood grad 1 & b=$!
( evaluate expert best_of_k 2 && evaluate expert direct 2 ) & c=$!
( evaluate ood best_of_k 3 && evaluate ood direct 3 ) & d=$!
join "$a" "$b" "$c" "$d"
record_allocation
"$python" -u -m benchmarks.tactile_lewam.curriculum_dagger_report "$root" "$out"
