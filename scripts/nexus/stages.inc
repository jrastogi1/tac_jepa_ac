# Stage commands of the valve pipeline (docs/valve_pipeline_design.md, section 1),
# shared by the per-stage sbatch scripts (<stage>.sbatch), mini_pipeline.sh and
# run_gpu.sh one-offs.  Source it AFTER common.sbatch.inc (it needs TACJEPA_REPO,
# TACJEPA_WORK and the cwd manifeel-isaacgymenvs):
#
#   source "$TACJEPA_REPO/scripts/nexus/common.sbatch.inc"
#   source "$TACJEPA_REPO/scripts/nexus/stages.inc"
#   stage_collect            # or stage_train_latent, stage_eval, ...
#
# Every stage_* function runs exactly one pipeline stage with the production
# arguments of the design doc.  Sizes, names and paths are plain environment
# variables with production defaults (block below), so the same functions run a
# reduced pipeline when the caller exports smaller values (mini_pipeline.sh) or
# when a job is submitted with e.g.  EXP=v2 COLLECT_NUM_ENVS=512 sbatch collect.sbatch
# (sbatch exports the submitter's environment).  <STAGE>_EXTRA_ARGS strings are
# appended verbatim to the corresponding python command line.
#
# Module CLIs are invoked by FILE PATH (python isaacgymenvs/.../<module>.py); the
# `python -m isaacgymenvs.tasks.allegro_kuka.predictor_pipeline.<module>` form of the
# design doc is equivalent (isaacgymenvs/tasks/__init__.py imports isaacgym first).
#
# STAGES_DRY_RUN=1 makes every stage only print its command lines (no python
# is run and missing files are reported instead of aborting) - used to check
# the composition on the login node.

# ---------------------------------------------------------------- settings --
PP=isaacgymenvs/tasks/allegro_kuka/predictor_pipeline   # module dir, relative to manifeel-isaacgymenvs

: "${EXP:=v1}"                        # run tag: runs/latent/$EXP and runs/predictor/$EXP
: "${SEED:=42}"
: "${TASK:=AllegroKukaXelaValve}"
: "${DEVICE:=cuda:0}"
: "${DATA_DIR:=$TACJEPA_WORK/data/valve}"        # S1 shards (+ meta.json)

# S0 smoke test (section 2.6)
: "${SMOKE_NUM_ENVS:=16}" "${SMOKE_STEPS:=300}"
# S1 collect (section 3): 2048 envs x 1200 steps = 2.46 M transitions
: "${COLLECT_NUM_ENVS:=2048}" "${COLLECT_STEPS:=1200}" "${COLLECT_SHARD_STEPS:=100}" "${COLLECT_POLICY:=mixed}"
# collect behaviour (design doc 14.15): COLLECT_PROFILE = scripted.COLLECT_PROFILES key (default | diverse: fast strokes,
# stop-and-hold, reverse strokes, nominal-pose approaches); COLLECT_STAGGER=1 starts every env's episode timer at a
# random step so the shards mix all phases of an episode.  Both only change the command line when set.
: "${COLLECT_PROFILE:=default}" "${COLLECT_STAGGER:=0}"
# gain on the taxel windows before the frozen Tactile-JEPA encoder (recorded in meta.json, stored in
# latent.pt and reused by precompute/eval/videos/online; 1.0 leaves the sim latents constant to fp16 resolution)
: "${ENCODER_INPUT_SCALE:=100}"
# Tactile encoder (the front end of every later stage):
#   jepa        frozen pretrained Tactile-JEPA Xela encoder (magnetic domain) with the ENCODER_INPUT_SCALE gain
#   force_jepa  ForceJEPA (JEPA-Tactile, merged from merged-shane-jai) trained on the collected valve shards by
#               stage_train_encoder -> $ENCODER_CKPT; train_latent stores it in latent.pt and precompute, the
#               planner, online collection, eval and videos pick it up from there (no gain)
: "${ENCODER_KIND:=jepa}"
case "$ENCODER_KIND" in
    jepa|force_jepa) ;;
    *) echo "[stages] ERROR: unknown ENCODER_KIND='$ENCODER_KIND' (jepa|force_jepa)" >&2; return 64 2>/dev/null || exit 64;;
esac
# S1b encoder training (ENCODER_KIND=force_jepa only): ENCODER_DATA_DIRS = extra raw shard dirs besides DATA_DIR
: "${ENCODER_STEPS:=20000}" "${ENCODER_BATCH:=256}" "${ENCODER_DATA_DIRS:=}"
# encoder that writes z_tac during the offline collection.  With force_jepa the encoder does not exist yet when
# the data is collected, so z_tac is left at zero (train_latent takes the tactile statistics from its tokenizer).
if [ -z "${COLLECT_ENCODER:-}" ]; then
    if [ "$ENCODER_KIND" = "force_jepa" ]; then COLLECT_ENCODER=none; else COLLECT_ENCODER=jepa; fi
fi
# Scene-variation profile: space-separated hydra task overrides applied to smoke, collect, online and (with the
# held-out placement seed) eval / videos, e.g.
#   TASK_OVERRIDES="task.env.valvePosNoise=[0.03,0.02,0.03] task.env.valveTiltNoiseDeg=[8,8]"
# The valve start angle is always uniform over the full circle (valveInitAngleRandom) and the arm/hand start
# pose is re-drawn on every reset (resetDofPosRandomInterval*); position and axis tilt are per env index, drawn
# from valvePlacementSeed.  EVAL_PLACEMENT_SEED (if set) gives eval / videos placements the data never saw.
: "${TASK_OVERRIDES:=}" "${EVAL_PLACEMENT_SEED:=}"
# S2 latent (section 6)
: "${LATENT_STEPS:=15000}" "${LATENT_BATCH:=512}"
# S3 predictor (section 7)
: "${PRED_STEPS:=20000}" "${PRED_BATCH:=256}"
# S5 online fine-tuning (section 9): R rounds of (CEM rollouts in ONLINE_NUM_ENVS envs x
# ONLINE_STEPS steps -> precompute -> ONLINE_TRAIN_STEPS predictor steps -> eval on ONLINE_EVAL_ENVS envs)
: "${ONLINE_ROUNDS:=3}" "${ONLINE_NUM_ENVS:=256}" "${ONLINE_STEPS:=300}" "${ONLINE_SHARD_STEPS:=100}"
: "${ONLINE_TRAIN_STEPS:=4000}" "${ONLINE_EVAL_ENVS:=64}" "${ONLINE_EVAL_STEPS:=300}"
# cheaper CEM during the online rounds (256-env collect at the full 256x3 CEM costs ~15 s/step on an A4000)
if [ -z "${ONLINE_CEM_CFG:-}" ]; then ONLINE_CEM_CFG='{"n_samples": 128, "n_iters": 2}'; fi
# round_{r}/ shards.  EXP-specific: a shared directory lets two experiments overwrite each other's rounds
# (v1 used $TACJEPA_WORK/data/valve_online and v2 data/valve_v2_online: export ONLINE_DATA_DIR to revisit them)
: "${ONLINE_DATA_DIR:=$TACJEPA_WORK/data/valve_online_$EXP}"
# S6 evaluation (section 10) - EVAL_PREFIX is prepended to every run name
: "${EVAL_NUM_ENVS:=64}" "${EVAL_STEPS:=300}" "${EVAL_SEED:=0}" "${EVAL_PREFIX:=}"
# S7 videos (section 11) - VIDEO_PREFIX is prepended to the output dir names
: "${VIDEO_NUM_ENVS:=4}" "${VIDEO_STEPS:=300}" "${VIDEO_FPS:=30}" "${VIDEO_WIDTH:=640}" "${VIDEO_HEIGHT:=480}" "${VIDEO_PREFIX:=}"
: "${COPY_DEMOS:=1}"                  # copy tiled.mp4 of every video run into $TACJEPA_REPO/demo_videos/
: "${COPY_DEMOS_MAX_MB:=50}"          # ... unless the file is larger than this (home quota is nearly full)
# PPO baseline (section 2.5).  PPO_TRAIN_CFG=AllegroKukaXelaValvePPOAsym with
# PPO_EXTRA_ARGS="task.env.policyObservation=touch_proprio" trains a policy that sees only proprio + taxels
# (privileged state for the critic only; design doc 14.16).
: "${PPO_NUM_ENVS:=4096}" "${PPO_MAX_ITERS:=3000}" "${PPO_EXP:=valve_ppo}"
# derived paths (override individually if needed)
: "${ENCODER_RUN_DIR:=$TACJEPA_WORK/runs/encoder/$EXP}"
: "${ENCODER_CKPT:=$ENCODER_RUN_DIR/encoder.pt}"
: "${LATENT_RUN_DIR:=$TACJEPA_WORK/runs/latent/$EXP}"
: "${LATENT_CKPT:=$LATENT_RUN_DIR/latent.pt}"
: "${LATENTS_DIR:=$LATENT_RUN_DIR/latents}"
: "${PRED_RUN_DIR:=$TACJEPA_WORK/runs/predictor/$EXP}"
: "${PRED_CKPT:=$PRED_RUN_DIR/predictor.pt}"
: "${PRED_ONLINE_CKPT:=$PRED_RUN_DIR/predictor_online.pt}"
# The baseline rows (scripted / random / ppo) have no EXP in their names.  With a scene profile they depend on
# the experiment, so its evals get a directory of their own (report.py looks there first).
if [ -z "${EVAL_DIR:-}" ]; then
    if [ -n "$TASK_OVERRIDES" ] || [ -n "$EVAL_PLACEMENT_SEED" ]; then
        EVAL_DIR=$TACJEPA_WORK/runs/eval_$EXP
    else
        EVAL_DIR=$TACJEPA_WORK/runs/eval
    fi
fi
: "${VIDEO_DIR:=$TACJEPA_WORK/videos}"
: "${STAGES_DRY_RUN:=0}"

# ----------------------------------------------------------------- helpers --
# Print and run a command (the job log then shows the exact invocation).
pp_run() {
    echo "== [$(date '+%F %T')] CMD: $*"
    if [ "$STAGES_DRY_RUN" = "1" ]; then return 0; fi
    "$@"
}

# override_args [extra override ...] : fills the array OV_ARGS with "--override <o>" for every entry of
# $TASK_OVERRIDES plus the extra ones (noglob: the values contain [..] lists).
override_args() {
    OV_ARGS=()
    local o
    set -f
    # shellcheck disable=SC2086
    for o in $TASK_OVERRIDES "$@"; do
        [ -n "$o" ] && OV_ARGS+=(--override "$o")
    done
    set +f
}
# eval_override_args : OV_ARGS for eval / videos = the variation profile + the held-out placement seed
eval_override_args() {
    if [ -n "$EVAL_PLACEMENT_SEED" ]; then
        override_args "task.env.valvePlacementSeed=$EVAL_PLACEMENT_SEED"
    else
        override_args
    fi
}

# require_file <path> <hint> : abort the stage (return 1) when a prerequisite is missing.
require_file() {
    if [ -s "$1" ]; then return 0; fi
    if [ "$STAGES_DRY_RUN" = "1" ]; then echo "[stages] (dry run) missing $1 - $2"; return 0; fi
    echo "[stages] ERROR: missing $1 - $2" >&2
    return 1
}

# The planner/eval/video stages use the online-fine-tuned predictor when the
# online stage has produced one, otherwise the offline predictor.
best_predictor_ckpt() {
    # a predictor_online.pt left behind by an earlier run of the same EXP (latent / predictor re-trained since,
    # online stage not re-run) lives in the OLD latent space: only use it when it is the newest of the three
    if [ -s "$PRED_ONLINE_CKPT" ] && [ "$PRED_ONLINE_CKPT" -nt "$PRED_CKPT" ] && [ "$PRED_ONLINE_CKPT" -nt "$LATENT_CKPT" ]; then
        echo "$PRED_ONLINE_CKPT"
    else
        if [ -s "$PRED_ONLINE_CKPT" ]; then
            echo "[stages] WARNING: ignoring $PRED_ONLINE_CKPT (older than the latent model or the offline predictor)" >&2
        fi
        echo "$PRED_CKPT"
    fi
}

# Newest rl_games checkpoint of the PPO baseline ($PPO_CHECKPOINT overrides).
# train.py writes $TACJEPA_WORK/runs/<PPO_EXP>_<date>/nn/<PPO_EXP>.pth (best) and
# last_<PPO_EXP>_ep_<n>_rew_<r>.pth (periodic).  Prints nothing when there is none.
find_ppo_checkpoint() {
    if [ -n "${PPO_CHECKPOINT:-}" ]; then echo "$PPO_CHECKPOINT"; return 0; fi
    local f
    f=$(ls -t "$TACJEPA_WORK"/runs/"$PPO_EXP"*/nn/"$PPO_EXP".pth 2>/dev/null | head -1 || true)
    [ -n "$f" ] || f=$(ls -t "$TACJEPA_WORK"/runs/"$PPO_EXP"*/nn/last_*.pth 2>/dev/null | head -1 || true)
    echo "$f"
}

# Pretty-print a metrics.json (first 60 lines) if it exists.
show_metrics() {
    if [ -s "$1" ]; then
        echo "-- $1"
        # truncate inside python: "| head" under pipefail turns the resulting BrokenPipeError into a failed stage
        python -c "import json,sys; print('\\n'.join(json.dumps(json.load(open(sys.argv[1])), indent=1).splitlines()[:60]))" "$1" || true
    fi
}

print_stage_config() {
    cat <<EOF
== pipeline settings: EXP=$EXP SEED=$SEED TASK=$TASK DEVICE=$DEVICE
   encoder ${ENCODER_KIND} (z_tac at collection: ${COLLECT_ENCODER}; force_jepa: ${ENCODER_STEPS} steps B=${ENCODER_BATCH} -> $ENCODER_CKPT)
   variation: ${TASK_OVERRIDES:-<task defaults>} | eval placement seed ${EVAL_PLACEMENT_SEED:-<same as data>}
   DATA_DIR=$DATA_DIR
   LATENT_CKPT=$LATENT_CKPT  LATENTS_DIR=$LATENTS_DIR
   PRED_CKPT=$PRED_CKPT  PRED_ONLINE_CKPT=$PRED_ONLINE_CKPT
   collect ${COLLECT_NUM_ENVS}x${COLLECT_STEPS} (shard ${COLLECT_SHARD_STEPS}, policy ${COLLECT_POLICY}, encoder_input_scale ${ENCODER_INPUT_SCALE}) | latent ${LATENT_STEPS} steps (B=${LATENT_BATCH}) | predictor ${PRED_STEPS} steps (B=${PRED_BATCH})
   online ${ONLINE_ROUNDS} rounds x (${ONLINE_NUM_ENVS}x${ONLINE_STEPS} CEM steps + ${ONLINE_TRAIN_STEPS} train steps) -> $ONLINE_DATA_DIR
   eval ${EVAL_NUM_ENVS}x${EVAL_STEPS} seed ${EVAL_SEED} (names ${EVAL_PREFIX}*) | videos ${VIDEO_NUM_ENVS}x${VIDEO_STEPS} @${VIDEO_FPS}fps ${VIDEO_WIDTH}x${VIDEO_HEIGHT} (dirs ${VIDEO_PREFIX}*)
EOF
}

# ------------------------------------------------------------------ stages --
# S0: GPU acceptance test of the env + scripted policy (prints SMOKE TEST PASSED).
stage_smoke_valve() {
    echo "### stage smoke_valve: ${SMOKE_NUM_ENVS} envs x ${SMOKE_STEPS} steps"
    # shellcheck disable=SC2086  # *_EXTRA_ARGS are intentionally word-split
    override_args
    pp_run python smoke_test_valve.py --num_envs "$SMOKE_NUM_ENVS" --steps "$SMOKE_STEPS" --seed "$SEED" "${OV_ARGS[@]}" ${SMOKE_EXTRA_ARGS:-}
}

# S1: replay-buffer collection -> $DATA_DIR/shard_*.npz + meta.json
# (COLLECT_EXTRA_ARGS=--overwrite replaces existing shards in DATA_DIR).
stage_collect() {
    echo "### stage collect: ${COLLECT_NUM_ENVS} envs x ${COLLECT_STEPS} steps, shard_steps ${COLLECT_SHARD_STEPS}, policy ${COLLECT_POLICY} (profile ${COLLECT_PROFILE}, stagger ${COLLECT_STAGGER}) -> $DATA_DIR"
    mkdir -p "$DATA_DIR"
    local enc_args=()
    if [ "$COLLECT_ENCODER" = "force_jepa" ]; then
        require_file "$ENCODER_CKPT" "COLLECT_ENCODER=force_jepa needs a trained valve encoder (train_encoder stage)"
        enc_args=(--encoder_ckpt "$ENCODER_CKPT")
    fi
    override_args
    local beh_args=()
    [ "$COLLECT_PROFILE" != "default" ] && beh_args+=(--collect_profile "$COLLECT_PROFILE")
    [ "$COLLECT_STAGGER" = "1" ] && beh_args+=(--stagger_starts)
    # shellcheck disable=SC2086
    pp_run python $PP/collect_valve_data.py --task "$TASK" --num_envs "$COLLECT_NUM_ENVS" --total_steps "$COLLECT_STEPS" \
        --shard_steps "$COLLECT_SHARD_STEPS" --out_dir "$DATA_DIR" --seed "$SEED" --device "$DEVICE" \
        --policy "$COLLECT_POLICY" --work_dir "$TACJEPA_WORK" --encoder_input_scale "$ENCODER_INPUT_SCALE" \
        --encoder "$COLLECT_ENCODER" "${enc_args[@]}" "${beh_args[@]}" "${OV_ARGS[@]}" ${COLLECT_EXTRA_ARGS:-}
    require_file "$DATA_DIR/meta.json" "collect_valve_data.py did not write meta.json"
    echo "### collect done: $(ls "$DATA_DIR"/shard_*.npz 2>/dev/null | wc -l) shards, $(du -sh "$DATA_DIR" 2>/dev/null | cut -f1) in $DATA_DIR"
}

# S1b: tactile JEPA encoder trained on the valve shards (ForceJEPA: masked-taxel prediction, EMA teacher)
# -> $ENCODER_RUN_DIR/encoder.pt (force-jepa-v1) + metrics.json (collapse gates, linear probes).
# Exit code 3 = collapsed representation (the chain then stops before train_latent).
stage_train_encoder() {
    echo "### stage train_encoder: exp=$EXP, ${ENCODER_STEPS} steps, batch ${ENCODER_BATCH}, data $DATA_DIR ${ENCODER_DATA_DIRS}"
    require_file "$DATA_DIR/meta.json" "no collected data; run the collect stage first"
    # shellcheck disable=SC2086
    pp_run python $PP/train_encoder.py --work_dir "$TACJEPA_WORK" --data_dir "$DATA_DIR" $ENCODER_DATA_DIRS --exp "$EXP" \
        --run_dir "$ENCODER_RUN_DIR" --steps "$ENCODER_STEPS" --batch_size "$ENCODER_BATCH" --seed "$SEED" \
        --device "$DEVICE" ${ENCODER_EXTRA_ARGS:-}
    require_file "$ENCODER_CKPT" "train_encoder.py did not write encoder.pt"
    if [ "$STAGES_DRY_RUN" != "1" ]; then
        python -c "import json,sys; m=json.load(open(sys.argv[1])); print('-- encoder gates', m['gates']); print('-- final', {k: (round(v,5) if isinstance(v,float) else v) for k,v in m['final'].items()}); print('-- probes (held-out R2)', {k: (round(v,3) if isinstance(v,float) else v) for k,v in m['probes'].items()})" "$ENCODER_RUN_DIR/metrics.json" || true
    fi
}

# S2: latent encoder (InfoNCE + readouts) -> $LATENT_RUN_DIR/latent.pt, metrics.json, tb/
stage_train_latent() {
    local tok_args=() prev_kind=""
    echo "### stage train_latent: exp=$EXP, ${LATENT_STEPS} steps, batch ${LATENT_BATCH}, data $DATA_DIR, encoder ${ENCODER_KIND}"
    require_file "$DATA_DIR/meta.json" "no collected data; run the collect stage first"
    # an existing latent.pt of this EXP was trained on the OTHER tactile encoder: almost always a forgotten
    # ENCODER_KIND in a new shell, which would silently replace the experiment's models (ALLOW_ENCODER_CHANGE=1 overrides)
    if [ -s "$LATENT_CKPT" ] && [ "$STAGES_DRY_RUN" != "1" ] && [ "${ALLOW_ENCODER_CHANGE:-0}" != "1" ]; then
        prev_kind=$(python -c "import sys, torch; ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); print((ck.get('tokenizer') or {}).get('kind', 'jepa'))" "$LATENT_CKPT" 2>/dev/null || true)
        if [ -n "$prev_kind" ] && [ "$prev_kind" != "$ENCODER_KIND" ]; then
            echo "[stages] ERROR: $LATENT_CKPT was trained with encoder '$prev_kind' but ENCODER_KIND=$ENCODER_KIND; export the right ENCODER_KIND, use another EXP, or set ALLOW_ENCODER_CHANGE=1" >&2
            return 1
        fi
    fi
    if [ "$ENCODER_KIND" = "force_jepa" ]; then
        require_file "$ENCODER_CKPT" "no valve-trained encoder; run the train_encoder stage first"
        tok_args=(--tokenizer force_jepa --encoder_ckpt "$ENCODER_CKPT")
    else
        # explicit gain: shards collected with COLLECT_ENCODER=none / force_jepa record 1.0 in meta.json
        tok_args=(--encoder_input_scale "$ENCODER_INPUT_SCALE")
    fi
    # shellcheck disable=SC2086
    pp_run python $PP/train_latent.py --work_dir "$TACJEPA_WORK" --data_dir "$DATA_DIR" --exp "$EXP" \
        --steps "$LATENT_STEPS" --batch_size "$LATENT_BATCH" --seed "$SEED" "${tok_args[@]}" ${LATENT_EXTRA_ARGS:-}
    require_file "$LATENT_CKPT" "train_latent.py did not write latent.pt"
    show_metrics "$LATENT_RUN_DIR/metrics.json"
}

# S2b: cache z for every shard with the trained latent encoder -> $LATENTS_DIR/shard_*_z.npz
stage_precompute() {
    echo "### stage precompute_latents: $LATENT_CKPT on $DATA_DIR -> $LATENTS_DIR"
    require_file "$LATENT_CKPT" "no latent checkpoint; run the train_latent stage first"
    # shellcheck disable=SC2086
    pp_run python $PP/precompute_latents.py --work_dir "$TACJEPA_WORK" --exp "$EXP" --latent_ckpt "$LATENT_CKPT" \
        --data_dir "$DATA_DIR" --out_dir "$LATENTS_DIR" --seed "$SEED" ${PRECOMPUTE_EXTRA_ARGS:-}
    if [ "$STAGES_DRY_RUN" != "1" ]; then
        local n
        n=$(ls "$LATENTS_DIR"/shard_*_z.npz 2>/dev/null | wc -l || true)
        [ "$n" -gt 0 ] || { echo "[stages] ERROR: no shard_*_z.npz in $LATENTS_DIR" >&2; return 1; }
        echo "### precompute done: $n latent shards in $LATENTS_DIR"
    fi
}

# S3: latent predictor -> $PRED_RUN_DIR/predictor.pt, metrics.json (runs S2b first unless SKIP_PRECOMPUTE=1)
stage_train_predictor() {
    if [ "${SKIP_PRECOMPUTE:-0}" != "1" ]; then stage_precompute; fi
    echo "### stage train_predictor: exp=$EXP, ${PRED_STEPS} steps, batch ${PRED_BATCH}, latents $LATENTS_DIR"
    # shellcheck disable=SC2086
    pp_run python $PP/train_predictor.py --work_dir "$TACJEPA_WORK" --latent_dir "$LATENTS_DIR" --latent_ckpt "$LATENT_CKPT" \
        --exp "$EXP" --steps "$PRED_STEPS" --batch_size "$PRED_BATCH" --seed "$SEED" ${PRED_EXTRA_ARGS:-}
    require_file "$PRED_CKPT" "train_predictor.py did not write predictor.pt"
    show_metrics "$PRED_RUN_DIR/metrics.json"
}

# S5: CEM-in-the-loop fine-tuning -> $PRED_RUN_DIR/predictor_online.pt
# (round data in $ONLINE_DATA_DIR/round_{r}, per-round runs + metrics.json in $PRED_RUN_DIR/online/)
stage_online() {
    echo "### stage online_finetune: ${ONLINE_ROUNDS} rounds (${ONLINE_NUM_ENVS}x${ONLINE_STEPS} CEM steps, ${ONLINE_TRAIN_STEPS} train steps, eval ${ONLINE_EVAL_ENVS}x${ONLINE_EVAL_STEPS}) from $PRED_CKPT"
    require_file "$LATENT_CKPT" "no latent checkpoint; run the train_latent stage first"
    require_file "$PRED_CKPT" "no predictor checkpoint; run the train_predictor stage first"
    override_args
    # shellcheck disable=SC2086
    pp_run python $PP/online_finetune.py --work_dir "$TACJEPA_WORK" --task "$TASK" --latent_exp "$EXP" --pred_exp "$EXP" \
        --latent_ckpt "$LATENT_CKPT" --offline_latent_dir "$LATENTS_DIR" --predictor_ckpt "$PRED_CKPT" \
        --data_dir "$ONLINE_DATA_DIR" --rounds "$ONLINE_ROUNDS" --num_envs "$ONLINE_NUM_ENVS" --steps "$ONLINE_STEPS" \
        --shard_steps "$ONLINE_SHARD_STEPS" --train_steps "$ONLINE_TRAIN_STEPS" --eval_envs "$ONLINE_EVAL_ENVS" \
        --eval_steps "$ONLINE_EVAL_STEPS" --seed "$SEED" --device "$DEVICE" --cem_cfg "$ONLINE_CEM_CFG" "${OV_ARGS[@]}" ${ONLINE_EXTRA_ARGS:-}
    require_file "$PRED_ONLINE_CKPT" "online_finetune.py did not write predictor_online.pt"
    show_metrics "$PRED_RUN_DIR/online/metrics.json"
}

# eval_one <policy> <name> [extra eval_valve.py args]  -> $EVAL_DIR/<name>.json (+ row in summary.md)
eval_one() {
    local policy=$1 name=$2
    shift 2
    eval_override_args
    # shellcheck disable=SC2086
    pp_run python $PP/eval_valve.py --work_dir "$TACJEPA_WORK" --task "$TASK" --device "$DEVICE" --policy "$policy" \
        --num_envs "$EVAL_NUM_ENVS" --max_steps "$EVAL_STEPS" --seed "$EVAL_SEED" --name "$name" --out_dir "$EVAL_DIR" "${OV_ARGS[@]}" "$@" ${EVAL_EXTRA_ARGS:-}
}

# S6: evaluation table: cem, scripted, random, cem --zero_taxels, (cem with the offline
# predictor when an online one exists), ppo when a baseline checkpoint exists.
stage_eval() {
    local ckpt ppo
    ckpt=$(best_predictor_ckpt)
    echo "### stage eval: ${EVAL_NUM_ENVS} envs x ${EVAL_STEPS} steps, seed ${EVAL_SEED}; cem uses $ckpt"
    require_file "$LATENT_CKPT" "no latent checkpoint; run the train_latent stage first"
    require_file "$ckpt" "no predictor checkpoint; run the train_predictor stage first"
    mkdir -p "$EVAL_DIR"
    eval_one cem      "${EVAL_PREFIX}cem_${EXP}"             --latent_ckpt "$LATENT_CKPT" --predictor_ckpt "$ckpt"
    eval_one scripted "${EVAL_PREFIX}scripted"
    eval_one random   "${EVAL_PREFIX}random"
    eval_one cem      "${EVAL_PREFIX}cem_${EXP}_zero_taxels" --latent_ckpt "$LATENT_CKPT" --predictor_ckpt "$ckpt" --zero_taxels
    eval_one cem      "${EVAL_PREFIX}cem_${EXP}_noapproach"  --latent_ckpt "$LATENT_CKPT" --predictor_ckpt "$ckpt" --approach none
    if [ "$ckpt" != "$PRED_CKPT" ]; then
        eval_one cem  "${EVAL_PREFIX}cem_${EXP}_offline"     --latent_ckpt "$LATENT_CKPT" --predictor_ckpt "$PRED_CKPT"
    fi
    ppo=$(find_ppo_checkpoint)
    if [ -n "$ppo" ]; then
        # eval_valve.py may exit 2 ("ppo not implemented"); do not fail the job over the baseline row
        if ! eval_one ppo "${EVAL_PREFIX}ppo" --ppo_checkpoint "$ppo"; then
            echo "[stages] WARNING: ppo evaluation failed or is not implemented (checkpoint $ppo)"
        fi
    else
        echo "[stages] no PPO checkpoint under $TACJEPA_WORK/runs/${PPO_EXP}*/nn - skipping the ppo row (run ppo_baseline.sbatch)"
    fi
    if [ -s "$EVAL_DIR/summary.md" ]; then echo "-- $EVAL_DIR/summary.md"; cat "$EVAL_DIR/summary.md"; fi
}

# video_one <policy> <name> [extra record_demo.py args] -> $VIDEO_DIR/<name>/{env_*.mp4,tiled.mp4,summary.json}
video_one() {
    local policy=$1 name=$2 out
    shift 2
    out="$VIDEO_DIR/$name"
    mkdir -p "$out"
    eval_override_args
    # shellcheck disable=SC2086
    pp_run python $PP/record_demo.py --work_dir "$TACJEPA_WORK" --task "$TASK" --device "$DEVICE" --policy "$policy" \
        --num_envs "$VIDEO_NUM_ENVS" --steps "$VIDEO_STEPS" --fps "$VIDEO_FPS" --out_dir "$out" --width "$VIDEO_WIDTH" --height "$VIDEO_HEIGHT" \
        --seed "$SEED" "${OV_ARGS[@]}" "$@" ${VIDEO_EXTRA_ARGS:-}
    if [ "$STAGES_DRY_RUN" != "1" ]; then
        ls -la "$out"
        [ -n "$(ls "$out"/*.mp4 2>/dev/null || true)" ] || { echo "[stages] ERROR: no mp4 written to $out" >&2; return 1; }
    fi
}

# Copy the tiled demo of a video run into the repo (demo_videos/*.mp4 is the only
# mp4 pattern that is NOT git-ignored).  Skipped when COPY_DEMOS!=1, when the
# file is larger than COPY_DEMOS_MAX_MB or when home has < 200 MB free.
copy_demo() {
    local name=$1 src dst avail_mb size_mb
    [ "$COPY_DEMOS" = "1" ] || return 0
    src="$VIDEO_DIR/$name/tiled.mp4"
    [ -s "$src" ] || src=$(ls "$VIDEO_DIR/$name"/*.mp4 2>/dev/null | head -1 || true)
    [ -n "$src" ] && [ -s "$src" ] || { echo "[stages] copy_demo: no mp4 for $name"; return 0; }
    size_mb=$(( $(stat -c %s "$src") / 1048576 ))
    avail_mb=$(df -Pm "$TACJEPA_REPO" | awk 'NR==2 {print $4}')
    if [ "$size_mb" -gt "$COPY_DEMOS_MAX_MB" ] || [ "${avail_mb:-0}" -lt 200 ]; then
        echo "[stages] copy_demo: NOT copying $src (${size_mb} MB, home has ${avail_mb:-?} MB free)"
        return 0
    fi
    mkdir -p "$TACJEPA_REPO/demo_videos"
    dst="$TACJEPA_REPO/demo_videos/${name}.mp4"
    cp -f "$src" "$dst" && echo "[stages] demo copied to $dst (${size_mb} MB) - commit it with the integrator"
}

# S7: demo videos of the CEM planner and the scripted policy.
stage_videos() {
    local ckpt
    ckpt=$(best_predictor_ckpt)
    echo "### stage videos: ${VIDEO_NUM_ENVS} envs x ${VIDEO_STEPS} steps -> $VIDEO_DIR/${VIDEO_PREFIX}{cem_${EXP},scripted}; cem uses $ckpt"
    require_file "$LATENT_CKPT" "no latent checkpoint; run the train_latent stage first"
    require_file "$ckpt" "no predictor checkpoint; run the train_predictor stage first"
    video_one cem      "${VIDEO_PREFIX}cem_${EXP}" --latent_ckpt "$LATENT_CKPT" --predictor_ckpt "$ckpt"
    video_one scripted "${VIDEO_PREFIX}scripted"
    if [ "$STAGES_DRY_RUN" != "1" ]; then
        copy_demo "${VIDEO_PREFIX}cem_${EXP}"
        copy_demo "${VIDEO_PREFIX}scripted"
    fi
}

# 14.11: auxiliary valve-rotation head on the frozen latents ($LATENTS_DIR + online round latents), written to
# $LATENT_ROT_CKPT (copy of latent.pt + rot_head), then the CEM eval with it (name ${EVAL_PREFIX}cem_${EXP}_rot).
: "${LATENT_ROT_CKPT:=$LATENT_RUN_DIR/latent_rot.pt}"
: "${ROT_HEAD_STEPS:=20000}"
# commanded-rotation targets (deg) and tolerance: used by the rot-head validation and by stage_eval_target
: "${TARGET_ANGLES_DEG:=45 90 135}" "${TARGET_TOL_DEG:=10}" "${TARGET_EVAL_TRUE_POSE:=1}"
# brake hold of the commanded rotation (design doc 14.14): the planner starts braking when its rotation estimate is
# this many degrees before the target (empty = the tolerance); the wheel still travels while the brake acts.
# Passed to the rot-head validation and to the commanded-angle evals.
: "${TARGET_HOLD_MARGIN_DEG:=}"
stage_rot_head() {
    local ckpt dirs=() d
    ckpt=$(best_predictor_ckpt)
    require_file "$LATENT_CKPT" "no latent checkpoint; run the train_latent stage first"
    require_file "$ckpt" "no predictor checkpoint; run the train_predictor stage first"
    # every latents directory must have been written by THIS latent checkpoint (content hash in its meta.json)
    for d in "$LATENTS_DIR" "$ONLINE_DATA_DIR"/round_*/latents; do
        [ -d "$d" ] || continue
        if python -c "
import hashlib, json, os, sys
m = json.load(open(os.path.join(sys.argv[1], 'meta.json')))
fp = m.get('fingerprint')
if fp is None:      # latents written before fingerprints existed: same checkpoint path AND written after it
    import glob
    shards = glob.glob(os.path.join(sys.argv[1], 'shard_*_z.npz'))
    ok = (os.path.realpath(m.get('latent_ckpt', '')) == os.path.realpath(sys.argv[2]) and bool(shards)
          and min(os.path.getmtime(f) for f in shards) >= os.path.getmtime(sys.argv[2]))
else:
    h = hashlib.sha256()
    with open(sys.argv[2], 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    ok = fp.get('latent_sha256') == h.hexdigest()
sys.exit(0 if ok else 1)" "$d" "$LATENT_CKPT" 2>/dev/null; then
            dirs+=(--latent_dir "$d")
        elif [ "$d" = "$LATENTS_DIR" ] && [ "$STAGES_DRY_RUN" != "1" ]; then
            echo "[stages] ERROR: $d was not written by $LATENT_CKPT; re-run the train_predictor stage (precompute)" >&2
            return 1
        elif [ "$d" = "$LATENTS_DIR" ]; then
            dirs+=(--latent_dir "$d")
        else
            echo "[stages] WARNING: skipping $d (its latents were not written by $LATENT_CKPT)"
        fi
    done
    echo "### stage rot_head: ${dirs[*]} -> $LATENT_ROT_CKPT (rollout check with $ckpt)"
    pp_run python $PP/train_rot_head.py --latent_ckpt "$LATENT_CKPT" --predictor_ckpt "$ckpt" "${dirs[@]}" \
        --out "$LATENT_ROT_CKPT" --steps "$ROT_HEAD_STEPS" --device "$DEVICE" \
        --target_deg $TARGET_ANGLES_DEG --target_tol_deg "$TARGET_TOL_DEG" \
        ${TARGET_HOLD_MARGIN_DEG:+--hold_margin_deg $TARGET_HOLD_MARGIN_DEG} ${ROT_HEAD_EXTRA_ARGS:-}
}
stage_eval_rot() {
    local ckpt
    ckpt=$(best_predictor_ckpt)
    require_file "$LATENT_ROT_CKPT" "no rot-head checkpoint; run the rot_head stage first"
    mkdir -p "$EVAL_DIR"
    echo "### stage eval_rot: ${EVAL_NUM_ENVS} envs x ${EVAL_STEPS} steps, seed ${EVAL_SEED}; latent $LATENT_ROT_CKPT, predictor $ckpt"
    eval_one cem "${EVAL_PREFIX}cem_${EXP}_rot" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt" ${EVAL_ROT_EXTRA_ARGS:-}
    # the same planner with the taxels zeroed: how much of the result comes from touch (vs proprioception)
    # hand-over at the prior's GRASP phase instead of the first touch: under scene variation the nominal-pose
    # prior often bumps the wheel on the way in, and "first touch" then hands a bad pose to the planner
    if [ "${EVAL_ROT_GRASP_HANDOVER:-1}" = "1" ]; then
        eval_one cem "${EVAL_PREFIX}cem_${EXP}_rot_graspho" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt" --handover grasp ${EVAL_ROT_EXTRA_ARGS:-}
    fi
    if [ "${EVAL_ROT_ZERO_TAXELS:-1}" = "1" ]; then
        eval_one cem "${EVAL_PREFIX}cem_${EXP}_rot_zero_taxels" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt" --zero_taxels ${EVAL_ROT_EXTRA_ARGS:-}
    fi
    # with a scene profile: the same planner with the approach prior given the TRUE valve pose (privileged, as if
    # the pose came from vision).  The difference to the row above is what the blind nominal-pose approach costs
    # (v3 planner in the v4 scene: 0.77 success with the nominal pose, 0.89 with the true pose, design doc 14.14)
    if [ "${EVAL_ROT_TRUE_POSE:-auto}" = "1" ] || { [ "${EVAL_ROT_TRUE_POSE:-auto}" = "auto" ] && { [ -n "$TASK_OVERRIDES" ] || [ -n "$EVAL_PLACEMENT_SEED" ]; }; }; then
        eval_one cem "${EVAL_PREFIX}cem_${EXP}_rot_truepose" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt" --approach_pose true ${EVAL_ROT_EXTRA_ARGS:-}
    fi
}

# Commanded rotation: "turn the wheel by X degrees and hold it" for every X in TARGET_ANGLES_DEG with the
# rotation head (latent_rot.pt) and the commanded-angle objective of cem.py -> ${EVAL_PREFIX}cem_${EXP}_target<X>
# (target_* metrics: final-angle error, within-tolerance rate, over/undershoot, error of the planner's own
# rotation estimate) and, for reference, the same targets with the approach prior given the TRUE valve pose.
# rot_head_warnings : the commanded-angle planner stops on its own rotation estimate (rot_est: the odometer head,
# or the rotation head, summed over the episode).  Print what the rot-head stage's validation on held-out
# CEM-driven episodes says about it: the share of the wheel motion it reads, and the targets it does not get to
# or gets to late.  Informational only: the closed-loop eval is the measurement.
rot_head_warnings() {
    # shellcheck disable=SC2086
    python - "${LATENT_ROT_CKPT%.pt}_rot_head_metrics.json" "$TARGET_TOL_DEG" $TARGET_ANGLES_DEG <<'PY' || true
import json, sys
try:
    m = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(0)
keys = ["val_online_all"] if "val_online_all" in m else sorted(k for k in m if k.startswith("val_online"))
for key in keys:
    integ = (m[key] or {}).get("integral") or {}
    g, gf = integ.get("gain_moving"), integ.get("gain_fast")
    if g is not None and (g < 0.85 or (gf is not None and gf < 0.7)):
        print("[stages] WARNING: the rotation estimate reads {:.0%} of the wheel motion on held-out CEM-driven episodes "
              "({} on steps >= 6.9 deg): expect it to lag a fast wheel".format(g, "n/a" if gf is None else "{:.0%}".format(gf)))
    if g is not None and g > 1.15:
        print("[stages] WARNING: the rotation estimate reads {:.0%} of the wheel motion on held-out CEM-driven episodes: "
              "it runs ahead of the wheel, expect the hold to begin early (undershoot)".format(g))
    for x in sys.argv[3:]:
        t = integ.get("target{:g}".format(float(x)))
        if not t:
            continue
        n = t.get("true_crosses_n", 0)
        if n < 5:
            print("[stages] note: rotation estimate vs target {} deg on {}: only {} held-out episode(s) cross it - no statement".format(x, key[4:], n))
            continue
        # "never": judged where the planner's brake hold begins when the file has it (14.14), else at the target
        never = t.get("est_never_latches", t.get("est_never_reaches")) or 0.0
        late, early = t.get("true_past_tol_when_est_reaches") or 0.0, t.get("true_short_tol_when_est_reaches") or 0.0
        ok = t.get("true_within_tol_when_est_reaches")
        if never > 0.25 or late > 0.25 or early > 0.25 or (ok is not None and ok < 0.75):
            print("[stages] WARNING: rotation estimate vs target {} deg on {} (n={}): never gets there in {:.0%}; when it says "
                  "target the true wheel is more than {} deg past in {:.0%}, short in {:.0%}{} - expect misses in the "
                  "commanded-angle runs".format(x, key[4:], n, never, sys.argv[2], late, early,
                                                "" if ok is None else ", within tolerance in {:.0%} of the crossing episodes".format(ok)))
PY
}
stage_eval_target() {
    local ckpt a
    ckpt=$(best_predictor_ckpt)
    require_file "$LATENT_ROT_CKPT" "no rot-head checkpoint; run the rot_head stage first"
    require_file "$ckpt" "no predictor checkpoint; run the train_predictor stage first"
    mkdir -p "$EVAL_DIR"
    echo "### stage eval_target: targets ${TARGET_ANGLES_DEG} deg (+-${TARGET_TOL_DEG}), ${EVAL_NUM_ENVS} envs x ${EVAL_STEPS} steps; latent $LATENT_ROT_CKPT, predictor $ckpt"
    rot_head_warnings
    for a in $TARGET_ANGLES_DEG; do
        # shellcheck disable=SC2086
        eval_one cem "${EVAL_PREFIX}cem_${EXP}_target${a}" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt" \
            --target_angle_deg "$a" --target_tol_deg "$TARGET_TOL_DEG" ${TARGET_HOLD_MARGIN_DEG:+--target_hold_margin_deg $TARGET_HOLD_MARGIN_DEG}
        if [ "$TARGET_EVAL_TRUE_POSE" = "1" ]; then
            # shellcheck disable=SC2086
            eval_one cem "${EVAL_PREFIX}cem_${EXP}_target${a}_truepose" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt" \
                --target_angle_deg "$a" --target_tol_deg "$TARGET_TOL_DEG" --approach_pose true \
                ${TARGET_HOLD_MARGIN_DEG:+--target_hold_margin_deg $TARGET_HOLD_MARGIN_DEG}
        fi
    done
    # commanded-rotation runs have their own table (summary.md's success_rate means "ever >= 45 deg")
    if [ -s "$EVAL_DIR/summary_target.md" ]; then echo "-- $EVAL_DIR/summary_target.md"; cat "$EVAL_DIR/summary_target.md"; fi
}

# 14.11: demo video of the CEM planner with the valve-rotation head -> $VIDEO_DIR/${VIDEO_PREFIX}cem_${EXP}_rot.
stage_video_rot() {
    local ckpt
    ckpt=$(best_predictor_ckpt)
    require_file "$LATENT_ROT_CKPT" "no rot-head checkpoint; run the rot_head stage first"
    require_file "$ckpt" "no predictor checkpoint; run the train_predictor stage first"
    echo "### stage video_rot: ${VIDEO_NUM_ENVS} envs x ${VIDEO_STEPS} steps -> $VIDEO_DIR/${VIDEO_PREFIX}cem_${EXP}_rot; latent $LATENT_ROT_CKPT, predictor $ckpt"
    video_one cem "${VIDEO_PREFIX}cem_${EXP}_rot" --latent_ckpt "$LATENT_ROT_CKPT" --predictor_ckpt "$ckpt"
    if [ "$STAGES_DRY_RUN" != "1" ]; then copy_demo "${VIDEO_PREFIX}cem_${EXP}_rot"; fi
}

# Demo video of the PPO baseline ($PPO_CHECKPOINT overrides the newest checkpoint) -> $VIDEO_DIR/${VIDEO_PREFIX}ppo.
stage_video_ppo() {
    local ckpt
    ckpt=$(find_ppo_checkpoint)
    echo "### stage video_ppo: ${VIDEO_NUM_ENVS} envs x ${VIDEO_STEPS} steps -> $VIDEO_DIR/${VIDEO_PREFIX}ppo; checkpoint $ckpt"
    require_file "$ckpt" "no PPO checkpoint; run the ppo_baseline stage first or set PPO_CHECKPOINT"
    video_one ppo "${VIDEO_PREFIX}ppo" --ppo_checkpoint "$ckpt"
    if [ "$STAGES_DRY_RUN" != "1" ]; then copy_demo "${VIDEO_PREFIX}ppo"; fi
}

# Baseline: rl_games PPO on the valve task (checkpoints in $TACJEPA_WORK/runs/<PPO_EXP>_<date>/nn/).
stage_ppo_baseline() {
    local ov=() o ckpt
    # the scene profile as plain hydra overrides (train.py does not know --override)
    set -f
    # shellcheck disable=SC2086
    for o in $TASK_OVERRIDES; do ov+=("$o"); done
    set +f
    echo "### stage ppo_baseline: ${PPO_NUM_ENVS} envs, ${PPO_MAX_ITERS} iterations, experiment ${PPO_EXP}, scene overrides: ${TASK_OVERRIDES:-none}"
    # shellcheck disable=SC2086
    pp_run python isaacgymenvs/train.py task="$TASK" train="${PPO_TRAIN_CFG:-AllegroKukaXelaValvePPO}" headless=True \
        num_envs="$PPO_NUM_ENVS" max_iterations="$PPO_MAX_ITERS" experiment="$PPO_EXP" "${ov[@]}" ${PPO_EXTRA_ARGS:-}
    ckpt=$(find_ppo_checkpoint)
    echo "### ppo checkpoint: $ckpt"
    # training scene of this run: report.py compares it with the scene of the ppo eval row
    if [ -n "$ckpt" ] && [ "$STAGES_DRY_RUN" != "1" ]; then
        python -c "import json, sys; json.dump({'overrides': sys.argv[2:]}, open(sys.argv[1], 'w'))" \
            "$(dirname "$(dirname "$ckpt")")/scene_overrides.json" "${ov[@]}" || true
    fi
}
