#!/usr/bin/env bash
#SBATCH --job-name=can-bc-reset-check
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/pregrasp-package-check-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
for i in $(seq 1 150); do
  if [ -f data/pregrasp-can-bc-v1/collection-report.json ]; then break; fi
  sleep 2
done
.venv-jai/bin/python - <<'PY'
import json,subprocess
from pathlib import Path
root=Path.cwd();dataset=root/'data/pregrasp-can-bc-v1'
assert (dataset/'collection-report.json').exists(),'Package was not finalized'
results=[]
for split in ('train','validation'):
 entries=json.loads((dataset/f'{split}-manifest.json').read_text())
 selected=max(entries,key=lambda e:e['metadata']['final_lift'])
 sample=Path(selected['path']).relative_to(root);output=dataset/f'replay-{split}.json'
 subprocess.run(['bash','scripts/sim_python.sh','scripts/replay_pregrasp.py',str(sample),'--output',str(output.relative_to(root))],check=True)
 result=json.loads(output.read_text());result['split']=split;results.append(result)
report={'checks':results,'all_successful':all(x['success']for x in results),'scope':'Two representative high-margin samples; not an exhaustive replay-success benchmark.'}
(dataset/'replay-verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
PY
