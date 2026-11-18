#!/usr/bin/env bash
#SBATCH --job-name=full-grasp-calibration
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/full-grasp-calibration-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
CALIBRATION_DX=(-.025 -.035 -.045)
CALIBRATION_DZ=(.075 .085 .095 .105)
CALIBRATION_INDEX="${SLURM_ARRAY_TASK_ID:?}"
CALIBRATION_X="${CALIBRATION_DX[$((CALIBRATION_INDEX/4))]}"
CALIBRATION_Z="${CALIBRATION_DZ[$((CALIBRATION_INDEX%4))]}"
bash scripts/sim_python.sh scripts/collect_full_demonstrations.py \
  --output "data/full-grasp-calibration-$SLURM_ARRAY_JOB_ID/$CALIBRATION_INDEX" \
  --attempts 1 --steps 600 --seed 41000 --max-recoveries 1 \
  --config configs/full-demonstrations-mounted-pilot.json \
  --grasp-offset "$CALIBRATION_X" -.055 "$CALIBRATION_Z"
