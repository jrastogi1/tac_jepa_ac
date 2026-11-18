#!/bin/bash
#SBATCH --job-name=tacjepa-smoke-valve
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# S0 acceptance test: smoke_test_valve.py --num_envs 16 --steps 300 (must print SMOKE TEST PASSED).
# Submit:  sbatch scripts/nexus/smoke_valve.sbatch          (or as part of run_pipeline.sh)
# Sizes/paths: environment variables documented in stages.inc, e.g.
#   EXP=v2 sbatch scripts/nexus/smoke_valve.sbatch
# Log: $TACJEPA_WORK/logs/tacjepa-smoke-valve-<jobid>.out  (run_pipeline.sh passes --output explicitly;
# the #SBATCH default above is the hard-coded production path because sbatch does not expand $TACJEPA_WORK).
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"
source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
stage_smoke_valve
echo "== [$(date '+%F %T')] tacjepa-smoke-valve finished OK"
