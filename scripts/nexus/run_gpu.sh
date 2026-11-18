#!/bin/bash
# Run a command on a gamma GPU node through sbatch and WAIT for it, streaming
# the log at the end. Usage:
#   bash scripts/nexus/run_gpu.sh [--time HH:MM:SS] [--mem 32G] [--cpus 8] [--name tag] -- <command ...>
# The command runs from $TACJEPA_REPO/manifeel-isaacgymenvs with the venv, the
# node-local Isaac Gym copy and HF_HUB_OFFLINE=1 (see common.sbatch.inc).
# Exit code = the command's exit code. Log: $TACJEPA_WORK/logs/<name>-<jobid>.out
TIME=00:30:00; MEM=48G; CPUS=8; NAME=tacjepa-gpu
while [ $# -gt 0 ]; do
    case "$1" in
        --time) TIME=$2; shift 2;;
        --mem) MEM=$2; shift 2;;
        --cpus) CPUS=$2; shift 2;;
        --name) NAME=$2; shift 2;;
        --) shift; break;;
        *) echo "unknown option $1" >&2; exit 64;;
    esac
done
[ $# -gt 0 ] || { echo "no command given" >&2; exit 64; }
WORK=${TACJEPA_WORK:-/fs/gamma-scratch/glcai/tac_jepa_ac}
mkdir -p "$WORK/logs"
CMD="$*"
SCRIPT=$(mktemp "$WORK/logs/${NAME}.XXXXXX.sbatch")
cat > "$SCRIPT" <<SB
#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem=$MEM
#SBATCH --time=$TIME
#SBATCH --output=$WORK/logs/%x-%j.out
source /nfshomes/glcai/tac_jepa_ac/scripts/nexus/common.sbatch.inc
echo "== CMD: $CMD"
$CMD
SB
JOBID=$(sbatch --parsable "$SCRIPT") || { echo "sbatch failed" >&2; exit 1; }
LOG="$WORK/logs/${NAME}-${JOBID}.out"
echo "[run_gpu] submitted job $JOBID ($NAME); log: $LOG"
while true; do
    STATE=$(squeue -j "$JOBID" -h -o "%T" 2>/dev/null || true)
    if [ -z "$STATE" ]; then break; fi
    sleep 15
done
sleep 2
STATE=$(sacct -j "$JOBID" -n -o State -X 2>/dev/null | head -1 | tr -d ' ')
CODE=$(sacct -j "$JOBID" -n -o ExitCode -X 2>/dev/null | head -1 | tr -d ' ' | cut -d: -f1)
echo "[run_gpu] job $JOBID finished: state=$STATE exit=$CODE"
echo "=================== LOG (last 200 lines) ==================="
tail -n 200 "$LOG" 2>/dev/null | grep -v "^\[Warning\] \[carb\] unknown type"
echo "============================================================"
echo "[run_gpu] full log: $LOG"
[ "$STATE" = "COMPLETED" ] && [ "${CODE:-1}" = "0" ]
