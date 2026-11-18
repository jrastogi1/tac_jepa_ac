#!/usr/bin/env bash
#SBATCH --job-name=force-separated-v3
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/force-v3-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
bash scripts/sim_python.sh scripts/train_force_improvements.py --detach-auxiliary-latents --steps 1000 --output runs/force-jepa-v3
bash scripts/sim_python.sh scripts/evaluate_force_pipeline.py --run runs/force-jepa-v3 --device cuda:0 --horizon 8 --extra-replay data/progress-v2 --skip-fusion-check --no-status --report runs/force-jepa-v3/prediction-v3-h8.json
