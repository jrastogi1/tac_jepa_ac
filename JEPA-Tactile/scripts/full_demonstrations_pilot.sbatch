#!/usr/bin/env bash
#SBATCH --job-name=full-bc-pilot
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/full-bc-pilot-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
RUN="${FULL_BC_RUN:-full-bc-${SLURM_JOB_ID}}"
if [[ -n "${FULL_BC_SMOKE:-}" ]]; then
  .venv-jai/bin/python - "$FULL_BC_SMOKE" <<'PYSMOKE'
import json,sys
from pathlib import Path
p=Path('data')/f'full-bc-smoke-{sys.argv[1]}'/'results.json'
r=json.loads(p.read_text())
if r['accepted']<1:raise SystemExit('Smoke teacher produced no successful placement; production collection is gated off')
PYSMOKE
fi
# Fifty-attempt teacher pilot, followed by independent validation collection.
bash scripts/sim_python.sh scripts/collect_full_demonstrations.py --output "data/$RUN/train" --attempts 50 --target 40 --steps 600 --seed 41000
.venv-jai/bin/python - "$RUN" <<'PYGATE'
import json,sys
from pathlib import Path
path=Path('data')/sys.argv[1]/'train/results.json'
report=json.loads(path.read_text())
if report['accepted']<10:
    raise SystemExit(f"Teacher pilot accepted {report['accepted']}/{len(report['attempts'])}; stop and repair teacher before BC/DAgger")
PYGATE
bash scripts/sim_python.sh scripts/collect_full_demonstrations.py --output "data/$RUN/validation" --attempts 12 --target 10 --steps 600 --seed 51000 --split validation
.venv-jai/bin/python scripts/train_recurrent_bc.py --data "data/$RUN/train" "data/$RUN/validation" --output "runs/$RUN/bc"
bash scripts/sim_python.sh scripts/collect_full_demonstrations.py --output "data/$RUN/eval-bc" --attempts 10 --target 10 --steps 600 --seed 61000 --split test --policy "runs/$RUN/bc/bc.pt" --beta 0
for ROUND in 1 2; do
  PREVIOUS="runs/$RUN/bc/bc.pt"
  if [[ "$ROUND" == 2 ]]; then PREVIOUS="runs/$RUN/dagger-1/bc.pt"; fi
  bash scripts/sim_python.sh scripts/collect_full_demonstrations.py --output "data/$RUN/dagger-$ROUND" --attempts 20 --target 15 --steps 600 --seed "$((71000+1000*ROUND))" --policy "$PREVIOUS" --beta .7
  SOURCES=("data/$RUN/train" "data/$RUN/validation" "data/$RUN/dagger-1")
  if [[ "$ROUND" == 2 ]]; then SOURCES+=("data/$RUN/dagger-2"); fi
  .venv-jai/bin/python scripts/train_recurrent_bc.py --data "${SOURCES[@]}" --output "runs/$RUN/dagger-$ROUND"
  bash scripts/sim_python.sh scripts/collect_full_demonstrations.py --output "data/$RUN/eval-dagger-$ROUND" --attempts 10 --target 10 --steps 600 --seed 61000 --split test --policy "runs/$RUN/dagger-$ROUND/bc.pt" --beta 0
done
