#!/usr/bin/env bash
#SBATCH --job-name=force-v2-control
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-2%3
#SBATCH --time=01:00:00
#SBATCH --output=logs/force-v2-control-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from JEPA-Tactile}"
tasks=(grasp door valve)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
read -r -a comparisons <<< "${COMPARISONS:-hybrid prior}"
for kind in "${comparisons[@]}"; do
    config=runs/force-jepa-v2/config.json
    if [[ "$kind" == prior ]]; then config=runs/force-jepa-v2/prior-only.json; fi
    timeout 1600 bash scripts/sim_python.sh scripts/pipeline.py --config "$config" --device cuda:0 evaluate --task "$task" --episodes 1 --steps 200 --seed 10000 --checkpoint runs/force-jepa-v2/world.pt --save-replay --output "runs/force-jepa-v2/evaluation/$task/$kind"
done
