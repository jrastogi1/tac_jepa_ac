#!/bin/bash
#SBATCH --job-name=tacjepa-ppo-baseline
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# RL baseline: train.py task=AllegroKukaXelaValve train=AllegroKukaXelaValvePPO headless=True num_envs=4096 max_iterations=3000 experiment=valve_ppo.
# Submit:  sbatch scripts/nexus/ppo_baseline.sbatch          (or as part of run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/ppo_baseline.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-ppo-baseline-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_ppo_baseline
echo "== [$(date '+%F %T')] tacjepa-ppo-baseline finished OK"
