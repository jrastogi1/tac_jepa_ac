#!/usr/bin/env bash
#SBATCH --job-name=tactile-transfer-data
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/tactile-transfer-data-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
task=${SLURM_ARRAY_TASK_ID:?}
root="runs/contact-clip-transfer-${SLURM_ARRAY_JOB_ID:?}/domain-$task"
mkdir -p "$root/tmp"
export APPTAINERENV_TMPDIR="/workspace/$root/tmp"
seed=$(python - "$task" "$root" <<'PY'
import json
from pathlib import Path
import sys

index, output = sys.argv[1:]
root = Path(output)
manifest = Path('configs/contact-clip-transfer.json')
(root / 'manifest.json').write_bytes(manifest.read_bytes())
domain = json.loads(manifest.read_text())['training'][int(index)]
config = json.loads(Path('configs/reorientation-v1.json').read_text())
config.update(size=domain['size'], friction=domain['friction'])
(root / 'physics.json').write_text(json.dumps(config, indent=2))
print(domain['seed'])
PY
)
bash scripts/sim_python.sh scripts/reorientation_physics.py bootstrap \
    --output "$root/grasps" --config "$root/physics.json" --num-envs 4096 --seed "$seed"
bash scripts/sim_python.sh scripts/reorientation_physics.py collect \
    --output "$root/data" --config "$root/physics.json" --num-envs 128 --seed "$((seed + 1))" \
    --snapshots "$root/grasps/stable-grasps.pt" --transitions "${1:-20000}"
