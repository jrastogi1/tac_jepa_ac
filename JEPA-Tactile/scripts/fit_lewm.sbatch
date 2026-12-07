#!/usr/bin/env bash
#SBATCH --job-name=lewm-train
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/lewm-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output="runs/lewm-train-$SLURM_JOB_ID"
work=".cache/lewm-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
if [[ $1 == smoke ]]; then
    folder=$2
    shift 2
    python -c 'import json,sys; print(json.dumps([sys.argv[1]]))' "$folder" > "$work/train.json"
    set -- --lewm-smoke --envs 24 --lewm-offline-rounds 1 --lewm-updates 12 \
        --lewm-population 24 --lewm-iterations 2 --batch 32 "$@"
else
    array=$1
    reference=$2
    shift 2
    if [[ -f $array ]]; then
        cp "$array" "$work/train.json"
    else
        sacct -j "$array" -nX -P --format=JobID,JobIDRaw,State > "$work/collection-jobs.txt"
        python - "$array" "$work/collection-jobs.txt" > "$work/train.json" <<'PY'
import json
from pathlib import Path
import sys

parent, accounting = sys.argv[1:]
rows = {}
for line in Path(accounting).read_text().splitlines():
    job, raw, state = line.split('|')
    if job.startswith(parent + '_') and job.partition('_')[2].isdigit() and state == 'COMPLETED':
        rows[int(job.partition('_')[2])] = f'runs/lewm-expert-{raw}'
if len(rows) != 24:
    raise SystemExit(f'Expected 24 completed collection tasks, found {len(rows)}')
print(json.dumps([rows[i] for i in sorted(rows)]))
PY
    fi
    set -- --lewm-reference "$reference" --envs 96 --batch 256 "$@"
fi
bash scripts/sim_python.sh scripts/train_mpc_scaffold.py --output "$output" \
    --lewm-train-manifest "$work/train.json" --rich --hold 2 --synergy-scale .48 \
    --joint-residual-scale .70 --extra-grasps runs/mpc-scaffold-grasps-8485189/stable-grasps.pt "$@"
