#!/bin/bash
#SBATCH --job-name=tacjepa-eval
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# S6 evaluation: cem, scripted, random, cem --zero_taxels (+ ppo when a baseline checkpoint exists) -> $TACJEPA_WORK/runs/eval/*.json + summary.md.
# Submit:  sbatch scripts/nexus/eval.sbatch          (or as part of run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/eval.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-eval-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_eval
echo "== [$(date '+%F %T')] tacjepa-eval finished OK"
