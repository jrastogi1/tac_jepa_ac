#!/usr/bin/env bash
#SBATCH --job-name=lewm-recovery-sweep
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --output=logs/lewm-recovery-sweep-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="runs/lewm-recovery-sweep-$SLURM_JOB_ID"
work=".cache/lewm-$SLURM_JOB_ID"
mkdir -p "$root" "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
sacct -j "${1:?Missing training job},${2:?Missing corrected training job}" -nX -P \
    --format=JobID,JobIDRaw,State > "$root/training-jobs.txt"
checkpoint=$(python - "$root" "$1" "$2" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

out, primary, corrected = sys.argv[1:]
root = Path(out)
expected = {f'{primary}_0', f'{corrected}_1', f'{corrected}_2', f'{corrected}_3'}
results = []
for line in (root/'training-jobs.txt').read_text().splitlines():
    job, raw, state = line.split('|')
    if job not in expected or state != 'COMPLETED':
        continue
    run = Path(f'runs/lewm-train-{raw}')
    path = run/'best-lewm.pt'
    data = json.loads((run/'fresh-default/evaluation.json').read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != data['checkpoint_sha256']:
        raise ValueError(f'Checkpoint hash mismatch for {job}')
    summary = data['summary']
    per_goal = summary['per_goal']
    hard = [v for a, v in per_goal.items() if abs(int(a)) >= 90]
    score = [min(per_goal.values()), sum(hard), summary['success'], -summary['drops']]
    progress = [json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()]
    handed_off = any(row.get('stage') == 'lewm_handoff' for row in progress)
    results.append(dict(job=job, checkpoint=str(path), sha256=digest, score=score,
                        self_training_gate_passed=handed_off, summary=summary))
if {row['job'] for row in results} != expected:
    raise SystemExit('Expected four complete fresh evaluations')
selected = max(results, key=lambda row: row['score'])
(root/'selection.json').write_text(json.dumps(dict(selected=selected, candidates=results), indent=2))
print(selected['checkpoint'])
PY
)
cp "$checkpoint" "$root/selected-lewm.pt"
mapfile -t angles < <(seq -175 5 180)
bash scripts/sim_python.sh scripts/train_mpc_scaffold.py \
    --output "$root/dense-validation" --evaluate-lewm "$root/selected-lewm.pt" \
    --eval-split validation --eval-angles "${angles[@]}" --envs 96 --repeats 2 --seed 55117
if python - "$root/dense-validation/evaluation.json" "$root/selection.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    summary = json.load(handle)['summary']
with open(sys.argv[2]) as handle:
    passed = json.load(handle)['selected']['self_training_gate_passed']
sys.exit(0 if passed and summary['success'] == 1 and summary['drops'] == 0 else 1)
PY
then
    bash scripts/sim_python.sh scripts/train_mpc_scaffold.py \
        --output "$root/dense-test" --evaluate-lewm "$root/selected-lewm.pt" \
        --eval-split test --eval-angles "${angles[@]}" --envs 96 --repeats 3 --seed 55118
fi
