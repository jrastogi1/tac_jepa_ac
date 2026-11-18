#!/bin/bash
#SBATCH --job-name=tacjepa-videos
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# S7 demo videos: record_demo.py for cem + scripted, 4 envs x 300 steps -> $TACJEPA_WORK/videos/{cem_v1,scripted}/ (tiled.mp4 copied to demo_videos/ when COPY_DEMOS=1).
# Submit:  sbatch scripts/nexus/videos.sbatch          (or as part of run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/videos.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-videos-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_videos
echo "== [$(date '+%F %T')] tacjepa-videos finished OK"
