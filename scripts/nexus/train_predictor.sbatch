#!/bin/bash
#SBATCH --job-name=tacjepa-train-predictor
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# S2b+S3: precompute_latents.py then train_predictor.py --exp v1 --steps 20000 -> $TACJEPA_WORK/runs/predictor/v1/predictor.pt.
# Submit:  sbatch scripts/nexus/train_predictor.sbatch          (or as part of run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/train_predictor.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-train-predictor-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_train_predictor
echo "== [$(date '+%F %T')] tacjepa-train-predictor finished OK"
