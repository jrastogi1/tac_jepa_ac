#!/usr/bin/env bash
#SBATCH --job-name=lewm-expert
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=logs/lewm-expert-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
seed=$((${LEWM_COLLECTION_SEED_BASE:-41000}+${SLURM_ARRAY_TASK_ID:-0}))
mkdir -p ".cache/lewm-$SLURM_JOB_ID"
export APPTAINERENV_TMPDIR="/workspace/.cache/lewm-$SLURM_JOB_ID"
output="runs/lewm-expert-$SLURM_JOB_ID"
resume_source=
extra=()
if [[ -n ${LEWM_REUSE_FIRST_SHARD:-} ]] && (( SLURM_ARRAY_TASK_ID <= 4 )); then
    resume_source="runs/lewm-expert-$((LEWM_REUSE_FIRST_SHARD+SLURM_ARRAY_TASK_ID-1))"
    test -s "$resume_source/episodes-00000.npz"
    extra=(--collect-lewm 80)
fi
bash scripts/sim_python.sh scripts/train_mpc_scaffold.py --output "$output" \
  --planner-only --collect-lewm 160 --rich --hold 2 \
  --joint-residual-scale .70 --synergy-scale .48 \
  --robust-planner --adaptive-planner --local-fit --settling-steps 8 \
  --opening-horizon 10 --correlated-commands \
  --initialize runs/mpc-scaffold-8485587/policy.pt \
  --envs 80 --planner-width 12 --population 128 --planner-iterations 6 \
  --planner-horizon 5 --repeats 2 --seed "$seed" "$@" "${extra[@]}"
if [[ -n $resume_source ]]; then
    .venv/bin/python - "$output" "$resume_source" <<'PYREUSE'
import json
from pathlib import Path
import shutil
import sys

import numpy as np

output, source = map(Path, sys.argv[1:])
meta_path = output/'collection.json'
meta = json.loads(meta_path.read_text())
old_settings = json.loads((source/'settings.json').read_text())
new_settings = json.loads((output/'settings.json').read_text())
for key in ('rich', 'hold', 'synergy_scale', 'joint_residual_scale',
            'collection_split', 'population', 'planner_iterations', 'planner_horizon', 'opening_horizon'):
    if old_settings[key] != new_settings[key]:
        raise ValueError(f'Incompatible saved collection setting: {key}')
shard = source/'episodes-00000.npz'
with np.load(shard) as saved, np.load(output/'episodes-00000.npz') as new:
    if set(saved.files) != set(new.files) or len(saved['cases']) != 80 or meta['episodes'] != 80:
        raise ValueError('Expected two compatible 80-episode shards')
    if any(saved[key].shape != new[key].shape for key in new.files):
        raise ValueError('Saved shard arrays do not match')
shutil.copyfile(shard, output/'episodes-00001.npz')
meta['episodes'] += 80
meta['reused_shard'] = str(shard)
pending = meta_path.with_suffix('.tmp')
pending.write_text(json.dumps(meta, indent=2))
pending.replace(meta_path)
print(f'Preserved 80 saved episodes in {output}', flush=True)
PYREUSE
fi
