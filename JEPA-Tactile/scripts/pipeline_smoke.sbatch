#!/usr/bin/env bash
#SBATCH --job-name=tactile-ac-smoke
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/pipeline-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the JEPA-Tactile project root}"
.venv-jai/bin/python scripts/setup_pipeline.py
.venv-jai/bin/python scripts/validate_pipeline.py
for task in grasp door valve; do
    timeout 300 bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 collect --task "$task" --episodes 4 --steps 8 --output data/pipeline-smoke
done
.venv-jai/bin/python scripts/audit_replay.py data/pipeline-smoke
timeout 180 bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 pretrain --replay data/pipeline-smoke --steps 3 --output runs/pipeline-smoke/fusion.pt
timeout 180 bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 train --replay data/pipeline-smoke --checkpoint runs/pipeline-smoke/fusion.pt --steps 4 --output runs/pipeline-smoke/world.pt
for task in grasp door valve; do
    timeout 300 bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 evaluate --task "$task" --episodes 1 --steps 3 --seed 1000 --checkpoint runs/pipeline-smoke/world.pt --output logs/pipeline-eval
done
timeout 300 bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 online --task valve --episodes 1 --steps 4 --seed 2000 --checkpoint runs/pipeline-smoke/world.pt --replay data/pipeline-smoke --output runs/pipeline-smoke/online
