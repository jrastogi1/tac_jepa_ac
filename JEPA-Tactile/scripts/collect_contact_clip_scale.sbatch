#!/usr/bin/env bash
#SBATCH --job-name=tactile-scale-data
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --output=logs/tactile-scale-data-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="runs/contact-clip-data-${SLURM_JOB_ID:?}"
mkdir -p "$root/tmp"
export APPTAINERENV_TMPDIR="/workspace/$root/tmp"
case "${1:?Specify observations or demonstrations}" in
observations)
    bash scripts/sim_python.sh scripts/reorientation_physics.py collect \
        --output "$root/data" --num-envs 128 --transitions 40000 --seed 1200 \
        --config configs/reorientation-v1.json \
        --snapshots runs/reorientation-bootstrap-v2/stable-grasps.pt
    bash scripts/sim_python.sh scripts/build_reorientation_temporal_index.py \
        --data "$root/data/transitions.npz" --output "$root/index"
    ;;
demonstrations)
    bash scripts/sim_python.sh scripts/autoresearch_collect_rotation_paths.py \
        --split train --seed 19200 --output "$root/new"
    .venv/bin/python - "$root" <<'PYMERGE'
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
old = Path('runs/autoresearch-v1/rotation-paths/train')
new = root/'new'
out = root/'merged'
out.mkdir()
metadata = [json.loads((p/'results.json').read_text()) for p in (old, new)]
assert all(m['split'] == 'train' for m in metadata)
assert metadata[0]['states'] == metadata[1]['states'] == 1840
assert all(m.get('action_scale', .15) == .15 for m in metadata)
with np.load(old/'counterfactuals.npz') as a, np.load(new/'counterfactuals.npz') as b:
    assert set(a.files).issubset(b.files)
    np.savez_compressed(out/'counterfactuals.npz', **{
        key: np.concatenate((a[key], b[key])) for key in a.files
    })
(out/'results.json').write_text(json.dumps(dict(split='train', states=3680, action_scale=.15,
                                                sources=[str(old), str(new)]), indent=2))
PYMERGE
    ;;
*) exit 2 ;;
esac
