#!/usr/bin/env bash
#SBATCH --job-name=reorient-cause-audit
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/physics-cause-audit-%j.log
set -euo pipefail
PROJECT="${SLURM_SUBMIT_DIR:?}"
ORIGINAL=/cmlscratch/shane10j/WorldModels/JEPA-Tactile
REPO="$(dirname "$PROJECT")"
OUTPUT="runs/physics-cause-audit-v1/repeat-${SLURM_JOB_ID:?}"
cd "$ORIGINAL"
APPTAINER_BINDPATH="$REPO:/audit" bash scripts/sim_python.sh \
  /audit/JEPA-Tactile/scripts/audit_reorientation_physics.py \
  --backend lab --project /workspace \
  --audit-root /audit/JEPA-Tactile/runs/physics-cause-audit-v1 \
  --output "/audit/JEPA-Tactile/$OUTPUT/lab"
cd "$PROJECT"
bash scripts/jai_gpu_python.sh scripts/audit_reorientation_physics.py \
  --backend gym --project "$PROJECT" --audit-root runs/physics-cause-audit-v1 \
  --output "$OUTPUT/gym"
