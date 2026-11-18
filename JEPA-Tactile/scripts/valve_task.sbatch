#!/usr/bin/env bash
#SBATCH --job-name=jepa-valve-check
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/valve-check-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the JEPA-Tactile project root}"
.venv-jai/bin/python scripts/validate_valve_contract.py
timeout 300 bash scripts/sim_python.sh scripts/validate_valve_sim.py
timeout 300 bash scripts/sim_python.sh scripts/validate_valve_touch.py
timeout 240 bash scripts/sim_python.sh scripts/run_valve.py --steps 30
timeout 240 bash scripts/sim_python.sh scripts/run_valve.py --config configs/valve-dextouch.json --steps 5 --output logs/valve-baseline.npz
