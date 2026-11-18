#!/bin/bash
#SBATCH --job-name=tacjepa-train-encoder
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# S1b tactile encoder: train_encoder.py (ForceJEPA from JEPA-Tactile on the valve shards in $DATA_DIR)
# -> $TACJEPA_WORK/runs/encoder/$EXP/encoder.pt + metrics.json.  Only part of the chain when ENCODER_KIND=force_jepa.
# Submit:  ENCODER_KIND=force_jepa EXP=v4 DATA_DIR=... sbatch scripts/nexus/train_encoder.sbatch   (or run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc.
# Log: $TACJEPA_WORK/logs/tacjepa-train-encoder-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_train_encoder
echo "== [$(date '+%F %T')] tacjepa-train-encoder finished OK"
