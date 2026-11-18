#!/usr/bin/env bash
#SBATCH --job-name=physics-cause-variants
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/physics-cause-variants-%j.log
set -euo pipefail
PROJECT="${SLURM_SUBMIT_DIR:?}"
cd /cmlscratch/shane10j/WorldModels/JEPA-Tactile
APPTAINER_BINDPATH="$(dirname "$PROJECT"):/audit" bash scripts/sim_python.sh \
  /audit/JEPA-Tactile/scripts/audit_reorientation_physics.py \
  --backend lab --project /workspace \
  --audit-root /audit/JEPA-Tactile/runs/physics-cause-audit-v1 \
  --output /audit/JEPA-Tactile/runs/physics-cause-audit-v1/lab-mechanics --modes properties
cd "$PROJECT"
bash scripts/jai_gpu_python.sh scripts/run_physics_cause_variants.py
