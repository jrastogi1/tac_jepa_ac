#!/bin/bash
# Submit the valve pipeline as a chain of dependent Slurm jobs on gamma:
#   smoke_valve -> collect -> [train_encoder] -> train_latent -> train_predictor -> online -> [rot_head] -> eval -> videos
# train_encoder (ForceJEPA trained on the collected valve shards) is part of the chain only when
# ENCODER_KIND=force_jepa is exported; rot_head (valve-rotation head + commanded-angle evals) only with --with-rot-head.
# Each job starts only when the previous one COMPLETED (--dependency=afterok) and
# is cancelled automatically when a predecessor fails (--kill-on-invalid-dep=yes).
#
# Usage:
#   bash scripts/nexus/run_pipeline.sh [options]
#     --dry-run         print the sbatch commands instead of submitting
#     --skip-online     leave out the online fine-tuning stage
#     --from STAGE      start the chain at STAGE (earlier stages must have run before)
#     --to STAGE        stop the chain after STAGE
#     --after JOBID     make the first submitted job depend on an existing job
#     --with-ppo        also submit ppo_baseline.sbatch (after smoke_valve, not a dependency of eval)
#     --with-rot-head   add rot_head.sbatch after the online stage (rotation head, cem_<EXP>_rot and the
#                       commanded-angle evals cem_<EXP>_target<X>)
#     --exp NAME        experiment tag (default v1); any other size/path variable of
#                       stages.inc can be exported before calling, e.g.
#                       COLLECT_NUM_ENVS=512 COLLECT_STEPS=600 bash scripts/nexus/run_pipeline.sh
# Job ids are printed and appended to $TACJEPA_WORK/logs/pipeline_jobs.txt;
# logs go to $TACJEPA_WORK/logs/tacjepa-<stage>-<jobid>.out (see status.sh).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TACJEPA_REPO=${TACJEPA_REPO:-$(cd "$HERE/../.." && pwd)}
export TACJEPA_WORK=${TACJEPA_WORK:-/fs/gamma-scratch/glcai/tac_jepa_ac}

STAGES=(smoke_valve collect train_encoder train_latent train_predictor online rot_head eval videos)
DRY_RUN=0; SKIP_ONLINE=0; FROM=""; TO=""; AFTER=""; WITH_PPO=0; WITH_ROT_HEAD=0
usage() { sed -n '2,25p' "${BASH_SOURCE[0]}"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift;;
        --skip-online) SKIP_ONLINE=1; shift;;
        --from) FROM=$2; shift 2;;
        --to) TO=$2; shift 2;;
        --after) AFTER=$2; shift 2;;
        --with-ppo) WITH_PPO=1; shift;;
        --with-rot-head) WITH_ROT_HEAD=1; shift;;
        --exp) export EXP=$2; shift 2;;
        -h|--help) usage; exit 0;;
        *) echo "unknown option: $1" >&2; usage; exit 64;;
    esac
done
stage_known() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
for s in $FROM $TO; do
    stage_known "$s" || { echo "unknown stage '$s' (stages: ${STAGES[*]})" >&2; exit 64; }
done
export EXP=${EXP:-v1}
export ENCODER_KIND=${ENCODER_KIND:-jepa}
case "$ENCODER_KIND" in
    jepa|force_jepa) ;;
    *) echo "unknown ENCODER_KIND='$ENCODER_KIND' (jepa|force_jepa)" >&2; exit 64;;
esac
# stage_in_chain <stage>: optional stages that are not part of this run
stage_in_chain() {
    case "$1" in
        online) [ "$SKIP_ONLINE" = "0" ];;
        train_encoder) [ "$ENCODER_KIND" = "force_jepa" ];;
        rot_head) [ "$WITH_ROT_HEAD" = "1" ];;
        *) return 0;;
    esac
}

# --from / --to must name a stage that is part of this run: silently skipping it would start (or stop) the chain
# somewhere else than asked, e.g. "--from train_encoder" without ENCODER_KIND=force_jepa
for s in $FROM $TO; do
    stage_in_chain "$s" || {
        echo "stage '$s' is not part of this chain (train_encoder needs ENCODER_KIND=force_jepa, rot_head needs --with-rot-head, online is dropped by --skip-online)" >&2
        exit 64
    }
done

JOBS_FILE=$TACJEPA_WORK/logs/pipeline_jobs.txt
if [ "$DRY_RUN" = "0" ]; then
    mkdir -p "$TACJEPA_WORK/logs"
    echo "# $(date '+%F %T') run_pipeline.sh EXP=$EXP encoder=$ENCODER_KIND from=${FROM:-start} to=${TO:-end} skip_online=$SKIP_ONLINE with_ppo=$WITH_PPO with_rot_head=$WITH_ROT_HEAD overrides='${TASK_OVERRIDES:-}'" >> "$JOBS_FILE"
fi

# submit <stage> <script> <dependency-jobid-or-empty>  -> prints the job id (or a placeholder in dry runs)
submit() {
    local stage=$1 script=$2 dep=$3 jid
    local cmd=(sbatch --parsable --export=ALL --output="$TACJEPA_WORK/logs/%x-%j.out")
    if [ -n "$dep" ]; then cmd+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes); fi
    cmd+=("$HERE/$script")
    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] ${cmd[*]}" >&2
        echo "<$stage>"
        return 0
    fi
    jid=$("${cmd[@]}")
    jid=${jid%%;*}                     # --parsable may append ";cluster"
    [ -n "$jid" ] || { echo "sbatch failed for $stage" >&2; return 1; }
    echo "$(date '+%F %T') $stage $jid dep=${dep:-none}" >> "$JOBS_FILE"
    echo "$jid"
}

echo "== run_pipeline: EXP=$EXP  encoder=$ENCODER_KIND  repo=$TACJEPA_REPO  work=$TACJEPA_WORK  dry_run=$DRY_RUN"
echo "== variation overrides: ${TASK_OVERRIDES:-<task defaults>}  eval placement seed: ${EVAL_PLACEMENT_SEED:-<same as data>}"
prev=$AFTER
started=0; [ -z "$FROM" ] && started=1
smoke_jid=""
submitted=()
for stage in "${STAGES[@]}"; do
    [ "$stage" = "$FROM" ] && started=1
    if [ "$started" = "1" ] && stage_in_chain "$stage"; then
        jid=$(submit "$stage" "$stage.sbatch" "$prev")
        printf '  %-16s job %-14s depends on %s\n' "$stage" "$jid" "${prev:-nothing}"
        submitted+=("$stage=$jid")
        [ "$stage" = "smoke_valve" ] && smoke_jid=$jid
        prev=$jid
    fi
    [ "$stage" = "$TO" ] && break
done
if [ "$WITH_PPO" = "1" ]; then
    jid=$(submit ppo_baseline ppo_baseline.sbatch "${smoke_jid:-$AFTER}")
    printf '  %-16s job %-14s depends on %s\n' "ppo_baseline" "$jid" "${smoke_jid:-${AFTER:-nothing}}"
    submitted+=("ppo_baseline=$jid")
fi
[ "${#submitted[@]}" -gt 0 ] || { echo "nothing to submit (check --from/--to)"; exit 64; }
if [ "$DRY_RUN" = "0" ]; then
    echo "== job ids recorded in $JOBS_FILE; monitor with: bash $HERE/status.sh"
    echo "== cancel the whole chain with: scancel ${submitted[*]//*=/}"
fi
