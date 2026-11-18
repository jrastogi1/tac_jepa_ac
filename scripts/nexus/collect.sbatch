#!/bin/bash
#SBATCH --job-name=tacjepa-collect
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# S1 data collection: 2048 envs x 1200 steps, shard_steps 100, mixed policy -> $TACJEPA_WORK/data/valve (~9 GB).
# Submit:  sbatch scripts/nexus/collect.sbatch          (or as part of run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/collect.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-collect-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_collect
echo "== [$(date '+%F %T')] tacjepa-collect finished OK"
