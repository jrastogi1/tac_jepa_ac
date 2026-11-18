#!/usr/bin/env bash
#SBATCH --job-name=jepa-tactile-smoke
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/gpu-smoke-%j.log
set -euo pipefail
# Submit from the project root: sbatch scripts/gpu_smoke.sbatch
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Slurm may execute a spooled copy; SLURM_SUBMIT_DIR is the project root.
cd "${SLURM_SUBMIT_DIR:-$ROOT}"
bash scripts/preflight.sh
bash scripts/sim_python.sh scripts/smoke_simulator.py
bash scripts/sim_python.sh scripts/smoke_allegro.py
bash scripts/sim_python.sh scripts/smoke_tacsl.py
