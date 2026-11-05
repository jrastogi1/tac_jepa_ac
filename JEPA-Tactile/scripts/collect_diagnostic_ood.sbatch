#!/usr/bin/env bash
#SBATCH --job-name=diagnostic-ood
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/diagnostic-ood-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for diagnostic_object in large aspect; do
 bash scripts/sim_python.sh scripts/reorientation_physics.py collect --output "data/diagnostic-unseen-$diagnostic_object-matched-v1" --num-envs 128 --config "configs/diagnostic-unseen-$diagnostic_object.json" --snapshots runs/reorientation-bootstrap-v2/stable-grasps.pt --transitions 2000 --seed 1200
done
