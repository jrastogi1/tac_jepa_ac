#!/bin/bash
#SBATCH --job-name=tacjepa-rot-head
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# 14.11: train the auxiliary valve-rotation head on frozen latents (train_rot_head.py) + 64-env CEM eval with it.
# Submit:  sbatch scripts/nexus/rot_head.sbatch          (standalone)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/rot_head.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-rot-head-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_rot_head
stage_eval_rot
# commanded-angle evaluation ("rotate by X degrees and hold"); RUN_EVAL_TARGET=0 skips it
if [ "${RUN_EVAL_TARGET:-1}" = "1" ]; then stage_eval_target; fi
echo "== [$(date '+%F %T')] tacjepa-rot-head finished OK"
