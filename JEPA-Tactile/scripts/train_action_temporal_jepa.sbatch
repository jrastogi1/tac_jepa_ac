#!/usr/bin/env bash
#SBATCH --job-name=action-temporal-jepa
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=logs/action-temporal-train-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
reorient_seed=${SLURM_ARRAY_TASK_ID:?}
reorient_experiment=${ACTION_TEMPORAL_RUN:-runs/action-temporal-jepa-v1}
reorient_dataset=${ACTION_TEMPORAL_DATA:-data/reorientation-shared-v1/transitions.npz}
reorient_index=${ACTION_TEMPORAL_INDEX:-data/reorientation-temporal-v1/index.npz}
reorient_baselines=${ACTION_TEMPORAL_BASELINES:-runs/reorientation-v3/size-20000}
for reorient_variant in jepa_action_k1 jepa_action_multi jepa_pretrain_shuffled; do
 reorient_root="$reorient_experiment/models/seed-$reorient_seed/$reorient_variant"
 reorient_pretrain="$reorient_experiment/pretraining/seed-$reorient_seed/$reorient_variant"
 bash scripts/sim_python.sh scripts/pretrain_action_temporal_jepa.py --data "$reorient_dataset" --index "$reorient_index" --output "$reorient_pretrain" --variant "$reorient_variant" --seed "$reorient_seed" --updates 1500 --batch 256 --device cuda --normalization-from "$reorient_baselines/seed-$reorient_seed/jepa/model.pt"
 bash scripts/sim_python.sh scripts/train_reorientation_models.py --data "$reorient_dataset" --output "$reorient_root" --kind jepa --size 20000 --seed "$reorient_seed" --pretrained-encoder "$reorient_pretrain/pretraining.pt" --dynamics-updates 2500 --batch 256 --device cuda
done

bash scripts/sim_python.sh scripts/diagnose_action_temporal_models.py --models "$reorient_experiment/models/seed-$reorient_seed" --data "$reorient_dataset" --output "$reorient_experiment/diagnostics/seed-$reorient_seed.json"
