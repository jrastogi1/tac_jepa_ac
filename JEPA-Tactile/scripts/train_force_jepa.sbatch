#!/usr/bin/env bash
#SBATCH --job-name=force-jepa-stages
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/force-jepa-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
out=runs/force-jepa-v1
bash scripts/sim_python.sh scripts/train_force_jepa.py --device cuda:0 --output "$out"
bash scripts/sim_python.sh scripts/evaluate_force_pipeline.py --device cuda:0 --run "$out"
for task in grasp door valve; do
    timeout 480 bash scripts/sim_python.sh scripts/pipeline.py --config "$out/config.json" --device cuda:0 evaluate --task "$task" --episodes 1 --steps 60 --seed 10000 --checkpoint "$out/world.pt" --output "$out/cem-$task"
    timeout 480 bash scripts/sim_python.sh scripts/pipeline.py --config "$out/config.json" --device cuda:0 online --task "$task" --episodes 1 --steps 24 --seed 20000 --checkpoint "$out/world.pt" --replay data/proposal-v1/replay --updates-per-step 1 --output "$out/online-$task"
done
.venv-jai/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('runs/force-jepa-v1/status.json')
x=json.loads(p.read_text());x.update(stage='pilot_complete',completed=True,
    note='All three offline training stages, held-out predictions, CEM and one online-update episode per task completed. See reports for actual performance; no successful-policy claim.')
p.write_text(json.dumps(x,indent=2)+'\n')
PY
