#!/usr/bin/env bash
#SBATCH --job-name=lewm-followup
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/lewm-followup-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
recovery=${1:?Pass the completed expert collection directory}
shift
task=${SLURM_ARRAY_TASK_ID:?}
manifest=runs/lewm-train-8489968/expert-manifest.json
targeted=(runs/lewm-expert-8493793 runs/lewm-expert-8493852 "$recovery")
interventions=(runs/lewm-interventions-8493045)
rounds=10
if [[ $# == 5 ]]; then
    collection=$1
    targeted+=("runs/lewm-expert-$2" "runs/lewm-expert-$3" "runs/lewm-expert-$4")
    interventions+=("runs/lewm-interventions-$5")
    rounds=20
    previous_manifest=
    if [[ -n ${LEWM_SCALE_FROM:-} ]]; then
        previous_manifest="$LEWM_SCALE_FROM/expert-manifest.json"
        rounds=30
    fi
    work=".cache/lewm-${SLURM_JOB_ID:?}"
    mkdir -p "$work"
    manifest="$work/doubled-manifest.json"
    sacct -j "$collection" -nX -P --format=JobID,JobIDRaw,State > "$work/collection-jobs.txt"
    python - "$collection" "$work/collection-jobs.txt" "$previous_manifest" > "$manifest" <<'PYJOB'
import json
from pathlib import Path
import sys

job, accounting, previous_manifest = sys.argv[1:]
rows = {}
for line in Path(accounting).read_text().splitlines():
    task, raw, state = line.split('|')
    prefix, separator, suffix = task.partition('_')
    if prefix == job and separator and suffix.isdigit() and state == 'COMPLETED':
        rows[int(suffix)] = f'runs/lewm-expert-{raw}'
if set(rows) != set(range(1, 25)):
    raise SystemExit(f'Expected 24 completed expert collection tasks, got {sorted(rows)}')
base = json.loads(Path('runs/lewm-train-8489968/expert-manifest.json').read_text())
if previous_manifest:
    previous = json.loads(Path(previous_manifest).read_text())
    if previous[:len(base)] != base or len(previous) != len(base) + 24 + 6:
        raise SystemExit('Unexpected 2× expert manifest layout')
    base = previous[:-6]
print(json.dumps(base + [rows[i] for i in sorted(rows)]))
PYJOB
    if [[ -n $previous_manifest ]]; then
        targeted+=(runs/lewm-expert-8498119 runs/lewm-expert-8498120 runs/lewm-expert-8498121)
        interventions+=(runs/lewm-interventions-8498122)
    fi
fi
args=()
if (( task % 2 )); then
    args+=(--lewm-interventions "${interventions[@]}")
fi
if (( task >= 2 )); then
    args+=(--lewm-opening-horizon 10 --lewm-predict-steps 10)
fi
bash scripts/fit_lewm.sbatch "$manifest" runs/lewm-expert-8489952 \
    --lewm-extra-experts "${targeted[@]}" \
    --lewm-updates 600 --lewm-offline-rounds "$rounds" --lewm-population 64 --lewm-iterations 3 "${args[@]}"
run="runs/lewm-train-${SLURM_JOB_ID:?}"
export APPTAINERENV_TMPDIR="/workspace/.cache/lewm-$SLURM_JOB_ID"
for mode in cem hold-after-crossing mpc-after-crossing; do
    control=(--lewm-controller "$mode")
    if [[ $mode == hold-after-crossing ]]; then
        control=(--lewm-controller cem --lewm-hold-after-crossing)
    elif [[ $mode == mpc-after-crossing ]]; then
        control=(--lewm-controller cem --lewm-mpc-after-crossing --planner-horizon 3
                 --planner-width 10 --population 48 --local-fit --joint-residual-scale .70)
    fi
    bash scripts/sim_python.sh scripts/train_mpc_scaffold.py \
        --output "$run/fresh-$mode" --evaluate-lewm "$run/best-lewm.pt" \
        --eval-split validation --eval-angles 15 -15 30 -30 45 -45 60 -60 90 -90 120 -120 150 -150 180 \
        --envs 96 --repeats 2 --seed 24117 "${control[@]}"
done
