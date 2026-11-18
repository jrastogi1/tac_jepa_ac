#!/bin/bash
#SBATCH --job-name=tacjepa-video-ppo
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# Demo video of the PPO baseline (record_demo.py --policy ppo) -> $TACJEPA_WORK/videos/${VIDEO_PREFIX}ppo/ (tiled.mp4 copied to demo_videos/ when COPY_DEMOS=1).
# Submit:  sbatch scripts/nexus/video_ppo.sbatch          (standalone)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/video_ppo.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-video-ppo-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_video_ppo
echo "== [$(date '+%F %T')] tacjepa-video-ppo finished OK"
