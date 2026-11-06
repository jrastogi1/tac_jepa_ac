#!/usr/bin/env bash
#SBATCH --job-name=reorient-models
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=logs/reorientation-train-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
index=${SLURM_ARRAY_TASK_ID:-3}
seed=$(( index / 4 + 1 ))
sizes=(2500 5000 10000 20000)
size=${sizes[$(( index % 4 ))]}
data=${REORIENT_DATA:-data/reorientation-shared-v1/transitions.npz}
outroot=${REORIENT_OUTPUT:-runs/reorientation-v3}
for kind in raw random ae mae jepa jepa_shuffled; do
 bash scripts/sim_python.sh scripts/train_reorientation_models.py --data "$data" --output "$outroot/size-$size/seed-$seed/$kind" --kind "$kind" --seed "$seed" --size "$size" --device cuda
done
