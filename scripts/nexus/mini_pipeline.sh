#!/bin/bash
#SBATCH --job-name=tacjepa-mini-pipeline
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
# End-to-end validation of the valve pipeline as ONE GPU job with tiny sizes
# (same stage functions as the production sbatch scripts, see stages.inc):
#   smoke_valve (16 envs x 300 steps) -> collect (64 envs x 60 steps, 3 shards of 20)
#   -> train_latent (60 steps) -> precompute + train_predictor (60 steps)
#   [-> online, 1 round, only with MINI_ONLINE=1] -> eval (8 envs x 60 steps:
#   cem, scripted, random, cem --zero_taxels) -> videos (1 env x 60 steps, cem + scripted)
# and prints "MINI PIPELINE PASSED" at the end (any stage failure aborts the job).
#
# Submit and forget:        sbatch scripts/nexus/mini_pipeline.sh
# Submit, wait, print log:  bash scripts/nexus/run_gpu.sh --time 01:30:00 --name tacjepa-mini-pipeline -- \
#                               bash scripts/nexus/mini_pipeline.sh
# Login-node dry run (prints every command, runs nothing):
#                           STAGES_DRY_RUN=1 bash scripts/nexus/mini_pipeline.sh
# MINI_TO=<stage> stops after that stage (smoke_valve collect train_encoder train_latent train_predictor online eval videos),
# e.g. MINI_TO=train_predictor sbatch scripts/nexus/mini_pipeline.sh while eval/record modules are missing.
# Outputs (never touch the production paths): $TACJEPA_WORK/data/valve_mini,
# runs/latent/mini, runs/predictor/mini, runs/eval/mini_*.json, videos/mini_*.
source "${TACJEPA_REPO:-/nfshomes/glcai/tac_jepa_ac}/scripts/nexus/common.sbatch.inc"

export EXP=${EXP:-mini}
export DATA_DIR=${DATA_DIR:-$TACJEPA_WORK/data/valve_mini}
export SMOKE_NUM_ENVS=${SMOKE_NUM_ENVS:-16} SMOKE_STEPS=${SMOKE_STEPS:-300}
if [ "${ENCODER_KIND:-jepa}" = "force_jepa" ]; then
    # the encoder stage needs in-contact windows, and the scripted policy first touches the wheel around
    # step 80 of an episode: 60 steps (the default below) contain no contact at all
    export COLLECT_STEPS=${COLLECT_STEPS:-180} COLLECT_SHARD_STEPS=${COLLECT_SHARD_STEPS:-60}
fi
export COLLECT_NUM_ENVS=${COLLECT_NUM_ENVS:-64} COLLECT_STEPS=${COLLECT_STEPS:-60} COLLECT_SHARD_STEPS=${COLLECT_SHARD_STEPS:-20}
export COLLECT_EXTRA_ARGS=${COLLECT_EXTRA_ARGS:---overwrite}
# ENCODER_KIND=force_jepa adds the encoder stage (ForceJEPA on the mini shards) between collect and train_latent
export ENCODER_STEPS=${ENCODER_STEPS:-60} ENCODER_BATCH=${ENCODER_BATCH:-32}
export ENCODER_EXTRA_ARGS=${ENCODER_EXTRA_ARGS:---warmup 10 --eval_every 30 --eval_batches 2 --log_every 10 --probe_windows 2000 --batches_per_shard 20}
export LATENT_STEPS=${LATENT_STEPS:-60} LATENT_BATCH=${LATENT_BATCH:-64}
export LATENT_EXTRA_ARGS=${LATENT_EXTRA_ARGS:---warmup 10 --val_every 30 --ckpt_every 30 --log_every 10 --num_workers 2}
export PRED_STEPS=${PRED_STEPS:-60} PRED_BATCH=${PRED_BATCH:-32}
export PRED_EXTRA_ARGS=${PRED_EXTRA_ARGS:---warmup 10 --val_every 30 --ckpt_every 30 --log_every 10 --num_workers 2}
export ONLINE_ROUNDS=${ONLINE_ROUNDS:-1} ONLINE_NUM_ENVS=${ONLINE_NUM_ENVS:-8} ONLINE_STEPS=${ONLINE_STEPS:-60}
export ONLINE_SHARD_STEPS=${ONLINE_SHARD_STEPS:-20} ONLINE_TRAIN_STEPS=${ONLINE_TRAIN_STEPS:-30}
export ONLINE_EVAL_ENVS=${ONLINE_EVAL_ENVS:-8} ONLINE_EVAL_STEPS=${ONLINE_EVAL_STEPS:-60}
export ONLINE_DATA_DIR=${ONLINE_DATA_DIR:-$TACJEPA_WORK/data/valve_${EXP}_online}
export ONLINE_EXTRA_ARGS=${ONLINE_EXTRA_ARGS:---train_batch_size 32 --train_warmup 5}
export EVAL_NUM_ENVS=${EVAL_NUM_ENVS:-8} EVAL_STEPS=${EVAL_STEPS:-60} EVAL_PREFIX=${EVAL_PREFIX:-mini_}
export VIDEO_NUM_ENVS=${VIDEO_NUM_ENVS:-1} VIDEO_STEPS=${VIDEO_STEPS:-60} VIDEO_PREFIX=${VIDEO_PREFIX:-mini_}
export COPY_DEMOS=${COPY_DEMOS:-0}
# MINI_ROT=1 sizes (set before stages.inc assigns its production defaults)
export ROT_HEAD_STEPS=${ROT_HEAD_STEPS:-60} TARGET_ANGLES_DEG=${TARGET_ANGLES_DEG:-45} TARGET_EVAL_TRUE_POSE=${TARGET_EVAL_TRUE_POSE:-1}
MINI_ONLINE=${MINI_ONLINE:-0}
MINI_TO=${MINI_TO:-videos}

source "$TACJEPA_REPO/scripts/nexus/stages.inc"
print_stage_config
T0=$(date +%s)
lap() { echo "== [$(date '+%F %T')] $1 done after $(( $(date +%s) - T0 )) s"; }
# stop_after <stage>: exit (successfully) once MINI_TO has been reached
stop_after() {
    if [ "$1" = "$MINI_TO" ]; then
        echo "== stopping after stage $1 (MINI_TO=$MINI_TO)"
        echo "MINI PIPELINE PASSED (up to $1)"
        exit 0
    fi
}

stage_smoke_valve;      lap smoke_valve;      stop_after smoke_valve
stage_collect;          lap collect;          stop_after collect
if [ "${ENCODER_KIND:-jepa}" = "force_jepa" ]; then stage_train_encoder; lap train_encoder; fi
stop_after train_encoder
stage_train_latent;     lap train_latent;     stop_after train_latent
stage_train_predictor;  lap train_predictor;  stop_after train_predictor
if [ "$MINI_ONLINE" = "1" ]; then stage_online; lap online; else echo "== online stage skipped (MINI_ONLINE=1 enables it)"; fi
stop_after online
# MINI_ROT=1: rotation head on the mini latents + one commanded-angle eval (exercises the target_* path)
if [ "${MINI_ROT:-0}" = "1" ]; then
    stage_rot_head; lap rot_head
    stage_eval_rot; lap eval_rot
    stage_eval_target; lap eval_target
fi
stage_eval;             lap eval;             stop_after eval
stage_videos;           lap videos

echo "== mini outputs:"
ls -la "$DATA_DIR" "$LATENT_RUN_DIR" "$PRED_RUN_DIR" "$VIDEO_DIR"/"${VIDEO_PREFIX}"* 2>/dev/null | head -60 || true
ls -la "$EVAL_DIR"/"${EVAL_PREFIX}"*.json 2>/dev/null || true
echo "MINI PIPELINE PASSED"
