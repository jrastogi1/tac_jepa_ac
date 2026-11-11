#!/usr/bin/env bash
#SBATCH --job-name=force-residual-v2
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/force-v2-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
bash scripts/sim_python.sh scripts/train_force_improvements.py
bash scripts/sim_python.sh scripts/evaluate_force_pipeline.py --run runs/force-jepa-v1 --device cuda:0 --horizon 8 --extra-replay data/progress-v2 --skip-fusion-check --no-status --report runs/force-jepa-v2/prediction-v1-h8.json
bash scripts/sim_python.sh scripts/evaluate_force_pipeline.py --run runs/force-jepa-v2 --device cuda:0 --horizon 8 --extra-replay data/progress-v2 --skip-fusion-check --no-status --report runs/force-jepa-v2/prediction-v2-h8.json
.venv-jai/bin/python - <<'PY'
import json
from pathlib import Path
r=Path('runs/force-jepa-v2');c=json.loads((r/'config.json').read_text());c['planner']['prior_only']=True
(r/'prior-only.json').write_text(json.dumps(c,indent=2)+'\n')
PY
