#!/usr/bin/env bash
#SBATCH --job-name=gym-equiv-data-jepa
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/gym-equivalent-prepare-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
RUN=runs/gym-equivalent-v1
# Bootstrap is the preceding dependent job, with seed 1101 and 1024 candidates.
bash scripts/jai_gpu_python.sh scripts/validate_gym_contact_forces.py
bash scripts/jai_gpu_python.sh scripts/gym_reorientation_physics.py collect \
  --output "$RUN/shared" --num-envs 128 --seed 1200 --transitions 20000 \
  --snapshots "$RUN/bootstrap/stable-grasps.pt"
bash scripts/jai_python.sh scripts/prepare_gym_equivalent_protocol.py --root "$RUN"
bash scripts/jai_python.sh scripts/build_reorientation_temporal_index.py \
  --data "$RUN/shared/transitions.npz" --output "$RUN/temporal"
bash scripts/jai_gpu_python.sh scripts/pretrain_gym_terminal_jepa.py \
  --data "$RUN/shared/transitions.npz" --index "$RUN/temporal/index.npz" \
  --output "$RUN/pretraining/seed-1/terminal-residual" \
  --target terminal --residual --seed 1 --updates 1500 --batch 256 --device cuda:0
for SPLIT in train validation; do
  bash scripts/jai_gpu_python.sh scripts/collect_gym_rotation_paths.py \
    --bank "$RUN/bootstrap/stable-grasps.pt" --protocol "$RUN/protocol.json" \
    --output "$RUN/rotation-paths/$SPLIT" --split "$SPLIT" \
    --seed 9200 --action-scale 0.15 --candidates 32 --search-iterations 1
  bash scripts/jai_python.sh scripts/audit_gym_rotation_paths.py \
    --run "$RUN/rotation-paths/$SPLIT" --protocol "$RUN/protocol.json"
done
