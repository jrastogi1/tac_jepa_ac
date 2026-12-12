#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="${PUSHT_RUNTIME:?Set PUSHT_RUNTIME}"
data="${PUSHT_DATA:?Set PUSHT_DATA}"
output="${1:?Provide an absolute Hydra output directory}"
shift
for override in "$@"; do
    case "${override%%=*}" in
        *eval.ckpt_path|*policy|*cache_dir)
            echo "The official command requires the checksum-pinned checkpoint" >&2
            exit 2
            ;;
    esac
done
python="$runtime/.venv/bin/python"
checkpoint="$runtime/Fast-lewm_pusht_object.ckpt"
"$python" - "$here/sources.json" "$checkpoint" "$runtime/Fast-LeWorldModel" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
if hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() != manifest["checkpoint_sha256"]:
    raise SystemExit("Checkpoint digest mismatch")
revision = subprocess.check_output(["git", "-C", sys.argv[3], "rev-parse", "HEAD"], text=True).strip()
if revision != manifest["source_commit"]:
    raise SystemExit("Fast-LeWorldModel revision mismatch")
PY
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$runtime/Fast-LeWorldModel"
exec "$python" -u eval.py --config-name=pusht \
    "eval.dataset_path=$data/pusht_expert_train.h5" "eval.ckpt_path=$checkpoint" \
    "hydra.run.dir=$output" "$@"
