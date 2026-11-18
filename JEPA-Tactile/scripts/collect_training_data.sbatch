#!/usr/bin/env bash
#SBATCH --job-name=tactile-data-v1
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-7%3
#SBATCH --output=logs/data-v1-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
# Two independent scenes per GPU; replay files are saved after every episode.
# Generate arguments as structured subprocess arguments, with no shell interpolation.
.venv-jai/bin/python - <<'PY'
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
plan = json.loads(Path('configs/data-collection-v1.json').read_text())
entries = plan['entries']
if 'SLURM_ARRAY_TASK_ID' in os.environ:
    start = int(os.environ.get('COLLECTION_OFFSET', '0')) + 2 * int(os.environ['SLURM_ARRAY_TASK_ID'])
    entries = entries[start:start + 2]
def collect(entry):
    cmd = ['timeout', '1100', 'bash', 'scripts/sim_python.sh',
           'scripts/collect_training_data.py', '--task', entry['task'],
           '--env-config', entry['env_config'], '--seeds',
           *map(str, entry['seeds']), '--output',
           'data/proposal-v1/' + entry['partition'], '--steps', str(plan['steps'])]
    subprocess.run(cmd, check=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(collect, entries))
PY
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    .venv-jai/bin/python scripts/prepare_training_dataset.py audit
fi
