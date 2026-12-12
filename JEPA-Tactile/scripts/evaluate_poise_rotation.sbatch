#!/usr/bin/env bash
#SBATCH --job-name=poise-sweep
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/poise-sweep-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="runs/poise-sweep-$SLURM_JOB_ID"
work=".cache/poise-$SLURM_JOB_ID"
mkdir -p "$root" "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
checkpoint=${1:?Pass the trained POISE checkpoint}
cp "$checkpoint" "$root/frozen.pt"
bash scripts/sim_python.sh scripts/train_poise_rotation.py \
    --output "$root/validation" --checkpoint "$root/frozen.pt" --eval-only \
    --num-envs 192 --dense --repeats 2 --seed 51791
if python - "$root" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
rows = (root/'validation/evaluation.jsonl').read_text().splitlines()
r = json.loads(rows[-1])
counts = r['long']['per_angle']
per_angle = r['long']['episodes'] // len(counts)
qualified = all(count / per_angle >= .95 for count in counts.values())
(root/'qualification.json').write_text(json.dumps(dict(qualified=qualified,
    horizon_ticks=r['long_ticks'], minimum_success_fraction=.95, per_angle=counts),indent=2))
sys.exit(0 if qualified else 1)
PY
then
    bash scripts/sim_python.sh scripts/train_poise_rotation.py \
        --output "$root/test" --checkpoint "$root/frozen.pt" --eval-only --test \
        --num-envs 192 --dense --repeats 3 --seed 51792
fi
