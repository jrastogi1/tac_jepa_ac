#!/bin/bash
# Pipeline status: the user's Slurm queue, the job ids recorded by
# run_pipeline.sh, the tail of the newest log of every stage and the outputs
# that exist so far under $TACJEPA_WORK.
#
# Usage:
#   bash scripts/nexus/status.sh [-n LINES] [-s STAGE ...] [--no-queue]
#     -n LINES    lines of each log to show (default 12)
#     -s STAGE    only this stage (repeatable); names as in run_pipeline.sh
#                 (smoke_valve collect train_latent train_predictor online eval videos
#                  ppo_baseline mini_pipeline smoke_base)
set -uo pipefail
export TACJEPA_WORK=${TACJEPA_WORK:-/fs/gamma-scratch/glcai/tac_jepa_ac}
LOGS=$TACJEPA_WORK/logs
N=12; ONLY=(); QUEUE=1
while [ $# -gt 0 ]; do
    case "$1" in
        -n) N=$2; shift 2;;
        -s) ONLY+=("${2//_/-}"); shift 2;;
        --no-queue) QUEUE=0; shift;;
        -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0;;
        *) echo "unknown option: $1" >&2; exit 64;;
    esac
done
STAGES=(smoke-base smoke-valve collect train-encoder train-latent train-predictor online rot-head eval videos ppo-baseline mini-pipeline)
[ "${#ONLY[@]}" -gt 0 ] && STAGES=("${ONLY[@]}")

if [ "$QUEUE" = "1" ]; then
    echo "== squeue -u $USER"
    squeue -u "$USER" -o "%.10i %.26j %.10T %.10M %.11l %.5D %.20R %E" 2>&1
    if [ -s "$LOGS/pipeline_jobs.txt" ]; then
        echo "== $LOGS/pipeline_jobs.txt (last 10 lines)"
        tail -n 10 "$LOGS/pipeline_jobs.txt"
    fi
fi

for stage in "${STAGES[@]}"; do
    log=$(ls -t "$LOGS"/tacjepa-"$stage"-[0-9]*.out 2>/dev/null | head -1)
    if [ -z "$log" ]; then echo "-- $stage: no log yet"; continue; fi
    jid=${log##*-}; jid=${jid%.out}
    state=$(sacct -j "$jid" -n -o State,Elapsed -X 2>/dev/null | head -1 | tr -s ' ' || true)
    echo "-- $stage: $log  [job $jid:${state:- ?}]"
    # drop the carb "unknown type for the object" spam that Isaac Gym prints on NFS
    grep -v "unknown type for the object" "$log" | tail -n "$N" | cut -c1-220
done

echo "== outputs under $TACJEPA_WORK"
EXP=${EXP:-v1}
d=$TACJEPA_WORK/data/valve
if [ -d "$d" ]; then
    echo "   data/valve: $(ls "$d"/shard_*.npz 2>/dev/null | wc -l) shards, $(du -sh "$d" 2>/dev/null | cut -f1)"
fi
for f in runs/latent/$EXP/latent.pt runs/latent/$EXP/metrics.json runs/predictor/$EXP/predictor.pt \
         runs/predictor/$EXP/predictor_online.pt runs/predictor/$EXP/metrics.json; do
    [ -s "$TACJEPA_WORK/$f" ] && echo "   $f  ($(du -h "$TACJEPA_WORK/$f" | cut -f1), $(date -r "$TACJEPA_WORK/$f" '+%F %H:%M'))"
done
nz=$(ls "$TACJEPA_WORK"/runs/latent/"$EXP"/latents/shard_*_z.npz 2>/dev/null | wc -l)
[ "$nz" -gt 0 ] && echo "   runs/latent/$EXP/latents: $nz latent shards"
ppo=$(ls -t "$TACJEPA_WORK"/runs/valve_ppo*/nn/*.pth 2>/dev/null | head -1)
[ -n "$ppo" ] && echo "   ppo checkpoint: $ppo"
if [ -s "$TACJEPA_WORK/runs/eval/summary.md" ]; then
    echo "   runs/eval/summary.md:"; tail -n 8 "$TACJEPA_WORK/runs/eval/summary.md" | sed 's/^/      /'
fi
if [ -d "$TACJEPA_WORK/videos" ]; then
    vids=$(ls "$TACJEPA_WORK"/videos/*/*.mp4 2>/dev/null | wc -l)
    [ "$vids" -gt 0 ] && echo "   videos: $vids mp4 files in $(ls -d "$TACJEPA_WORK"/videos/*/ 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
fi
exit 0
