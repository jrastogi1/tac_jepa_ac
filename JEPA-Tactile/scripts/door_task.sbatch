#!/usr/bin/env bash
#SBATCH --job-name=jepa-door-check
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/door-check-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the JEPA-Tactile project root}"
.venv-jai/bin/python scripts/validate_door_contract.py
timeout 300 bash scripts/sim_python.sh scripts/validate_door_sim.py
timeout 300 bash scripts/sim_python.sh scripts/validate_door_touch.py
timeout 240 bash scripts/sim_python.sh scripts/run_door.py --steps 30
