# JEPA-Tactile Push-T thesis reproduction

## Run the abrupt Push-T model

The exported checkpoint contains the inference weights for method C (abrupt
LeWAM with DAgger), seed 42 at 15,000 student updates. It tied for the highest
regular-bank best-of-32 success (76%, 76 of 100 episodes) in the final
three-seed comparison and had the highest regular-bank direct success (74%).
On the OOD bank it recorded 15% with best-of-32. The model uses a goal image at
the start and tactile, proprioception and executed actions during the rollout.

Use Linux x86-64, CPython 3.10.14, Git, curl, zstd, and host GL/GLib libraries
(for example, Ubuntu packages `libgl1` and `libglib2.0-0`). Inference uses an
NVIDIA GPU and a driver compatible with the pinned CUDA 12.8 PyTorch wheels.
Bank preparation can run on CPU. These commands run from the `JEPA-Tactile/`
directory of Jai's `Final_Submission` checkout.

### Set up the runtime and checkpoint

The [inference checkpoint](checkpoints/abrupt/abrupt-seed42-step15000.pt)
is included in the checkout at `checkpoints/abrupt/abrupt-seed42-step15000.pt`.
The setup verifies its hash and downloads the pinned public LeWAM weights and
configuration used to construct the original architecture.

```bash
set -e
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
runtime="$PWD/data/tactile-pusht-lewam"
run="$PWD/runs/tactile-pusht/abrupt-inference"
checkpoint="$PWD/checkpoints/abrupt/abrupt-seed42-step15000.pt"
mkdir -p "$runtime/checkpoints/lewam-pusht" "$run"

printf '%s  %s\n' 2eb5d6b9702f33cdaaaaf71ceb0c818b3c7004a74ecc646b0c00e652cd161263 \
  "$checkpoint" | sha256sum -c -

python3.10 --version
python3.10 -m venv "$runtime/transfer"
python="$runtime/transfer/bin/python"
"$python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r benchmarks/tactile_pusht/environment.lock.txt
"$python" -m pip check

if [ ! -d "$runtime/upstream/.git" ]; then
  git clone https://github.com/MinghaoFu/lewam.git "$runtime/upstream"
fi
git -C "$runtime/upstream" checkout --detach 85f014f2c7b503dedd2cb2cd195ce573b1c7737a
export PYTHONPATH="$runtime/upstream${PYTHONPATH:+:$PYTHONPATH}"

public="$runtime/checkpoints/lewam-pusht"
for file in lewam_best.pt lewam_config.json; do
  curl -fL --retry 3 "https://huggingface.co/LeWAM/lewam-pusht/resolve/d8e7039c6e3d8eaec320ba0d0122a5e9c9ce23c2/$file" \
    -o "$public/$file"
done
printf '%s  %s\n' \
  e649a703b224e4144fa068b73ae6ab3735cf60b81ed2ffe36898c1e26474d5fb "$public/lewam_best.pt" \
  ce62d0964ec1a44ce8b0c5d6438e33f3e9c91c5050cc9595ea91d75a864e7efc "$public/lewam_config.json" \
  | sha256sum -c -
```

### Recreate the evaluation banks

Download the same checksum-pinned 13.1 GB archive and verify the expanded
46.3 GB HDF5. Allow about 60 GB for both files during setup. The expert
bank replays the same archived actions with the original per-episode noise
seeds, reset states, and selected start and goal rows. The OOD bank renders
the same locked synthetic start and goal states. The generated HDF5s retain the
images and action sequences used by inference. Training replay, teacher
checkpoints, and feature caches are unnecessary for this command.

```bash
dataset="$PWD/data/pusht_expert_train.h5"
if [ ! -f "$dataset" ]; then
  manifest_value() {
    "$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
      benchmarks/tactile_pusht/sources.json "$1"
  }
  archive="$dataset.zst"
  if [ ! -f "$archive" ]; then
    curl -fL --retry 3 -C - "$(manifest_value dataset_url)" -o "$archive.part"
    printf '%s  %s\n' "$(manifest_value dataset_archive_sha256)" "$archive.part" | sha256sum -c -
    mv "$archive.part" "$archive"
  else
    printf '%s  %s\n' "$(manifest_value dataset_archive_sha256)" "$archive" | sha256sum -c -
  fi
  zstd -d --memory=2048MiB --force "$archive" -o "$dataset.part"
  printf '%s  %s\n' b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb \
    "$dataset.part" | sha256sum -c -
  mv "$dataset.part" "$dataset"
else
  printf '%s  %s\n' b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb \
    "$dataset" | sha256sum -c -
fi

"$python" -m benchmarks.tactile_lewam.abrupt_inference prepare \
  --bank expert --archive "$dataset" --trajectories "$run/expert.h5"
"$python" -m benchmarks.tactile_lewam.abrupt_inference prepare \
  --bank ood --trajectories "$run/ood.h5"
```

For OOD-only inference, run the second preparation command directly after
setting up the runtime. The OOD bank is synthetic and can be rebuilt without
downloading the expert archive.

### Run closed-loop inference

Verify CUDA, then use a fresh output directory for each evaluation. The command
below runs the published best-of-32 policy with a 50-action budget, replanning
after each five actions, and writes one JSON record per episode.

```bash
"$python" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
results=$(mktemp -d "$run/eval.XXXXXX")
for bank in expert ood; do
  "$python" -m benchmarks.tactile_lewam.abrupt_inference evaluate \
    --bank "$bank" --trajectories "$run/$bank.h5" --runtime "$runtime" \
    --checkpoint "$checkpoint" --mode best_of_k --output "$results/$bank"
done

"$python" - "$results" <<'PY'
import json
from pathlib import Path
import sys

for bank in ("expert", "ood"):
    paths = sorted((Path(sys.argv[1]) / bank / "best_of_k-e5").glob("episode-*.json"))
    rows = [json.loads(path.read_text()) for path in paths]
    assert len(rows) == 100, f"{bank}: expected 100 episodes, found {len(rows)}"
    print(f"{bank}: official {sum(row['success'] for row in rows)}/100, "
          f"object-only {sum(row['object_only_success'] for row in rows)}/100")
PY
```

For a quick GPU check, evaluate either bank with `--smoke` and a separate
output directory. It runs two episodes with a reduced planning and rollout
budget. Use the full run above to compare with the reported scores.

## Full thesis archive

The archive includes the simulator code, the Push-T HDF5 archive, replay and teacher caches, upstream model weights, thesis checkpoints, and evaluation and figure artifacts. The tested platform is Linux x86-64 with CPython 3.10.14. CPU checks work without a GPU. The full LeWAM curriculum and abrupt training, online DAgger, and official upstream evaluation require an NVIDIA GPU and a driver compatible with CUDA 12.8. The cluster launchers also require Slurm and use Nexus-specific scheduler settings that must be edited for another cluster.

## Package and extract

Run this from the parent of `JEPA-Tactile`, with the archive output on a volume with enough free space. Preserve relative symlinks and hidden files, including the Git metadata in the two bundled upstream checkouts. The checkpoint loaders check those Git revisions.

```bash
tar -czf /path/to/export/JEPA-Tactile.tar.gz JEPA-Tactile
# Alternatively, with Info-ZIP on Linux:
zip -r -y /path/to/export/JEPA-Tactile.zip JEPA-Tactile
```

Extract the archive on Linux, then work from the extracted project root. Allow space for both the archive and the extracted tree, plus new outputs. The dataset alone is 43.1 GiB. The raw archive is stored once in `data/pusht_expert_train.h5`. The official LeWAM dataset path is a relative link to it. The retained experiments expect their checkpoints, caches, and evaluation banks in `runs/tactile-pusht/`.

## Recreate the environments

Install Git, a C/C++ build toolchain, SWIG, and the host GL/GLib libraries. For example, on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl swig libgl1 libglib2.0-0 \
  libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
  libffi-dev liblzma-dev libncurses-dev libgdbm-dev uuid-dev
```

Install [CPython 3.10.14](https://www.python.org/downloads/release/python-31014/). If you need to build it from source, run these commands outside the project root:

```bash
curl -fLO https://www.python.org/ftp/python/3.10.14/Python-3.10.14.tgz
tar -xzf Python-3.10.14.tgz
cd Python-3.10.14
./configure --prefix="$HOME/.local/python-3.10.14" --with-ensurepip=install
make -j"$(nproc)"
make install
```

Return to the extracted `JEPA-Tactile` root. The copied virtual environments can contain interpreter links and entry points specific to the original machine. Recreate them in the same relative locations so the thesis launchers can find their interpreters. The commands below move the copied environments aside on the recipient’s machine before building replacements. Choose a different backup suffix if `.bundled` already exists.

```bash
set -e
export JEPA_TACTILE_ROOT="$PWD"
export PUSHT_RUNTIME="$PWD/data/tactile-pusht"
export LEWAM_RUNTIME="$PWD/data/tactile-pusht-lewam"
export PUSHT_DATA="$PWD/data"
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$(mktemp -d)"
PY310="$HOME/.local/python-3.10.14/bin/python3.10"
"$PY310" --version

for env in "$PUSHT_RUNTIME/.venv" "$LEWAM_RUNTIME/transfer" "$LEWAM_RUNTIME/official"; do
  if [ -e "$env" ]; then
    test ! -e "$env.bundled"
    mv "$env" "$env.bundled"
  fi
  "$PY310" -m venv "$env"
done

FAST="$PUSHT_RUNTIME/.venv/bin/python"
TRANSFER="$LEWAM_RUNTIME/transfer/bin/python"
OFFICIAL="$LEWAM_RUNTIME/official/bin/python"

# Install the exact recorded dependency set, with the CUDA wheel index.
"$FAST" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r "$PUSHT_RUNTIME/environment.lock.txt"

# The transfer environment shares the Fast-LeWM packages and imports the bundled LeWAM code.
printf '%s\n' ../../../../../tactile-pusht/.venv/lib/python3.10/site-packages \
  ../../../../upstream > "$LEWAM_RUNTIME/transfer/lib/python3.10/site-packages/dependencies.pth"

# The official evaluator uses its own package overlay ahead of the shared packages.
"$OFFICIAL" -m pip install --no-deps \
  stable-worldmodel==0.1.1 stable-pretraining==0.1.7 timm==1.0.22 \
  decord==0.6.0 deprecation==2.1.0 lance-namespace==0.13.0 \
  lance-namespace-urllib3-client==0.13.0 lancedb==0.41.0 \
  overrides==7.7.0 pylance==15.0.0
cp "$LEWAM_RUNTIME/transfer/lib/python3.10/site-packages/dependencies.pth" \
  "$LEWAM_RUNTIME/official/lib/python3.10/site-packages/dependencies.pth"

"$TRANSFER" -c 'import h5py, lewam, pymunk, torch; print(torch.__version__, torch.cuda.is_available())'
"$OFFICIAL" -c 'from importlib.metadata import version; import stable_worldmodel; assert version("stable-worldmodel") == "0.1.1"'
```

The pinned wheel versions are the ones recorded on the thesis host. See [PyTorch's version and wheel index instructions](https://pytorch.org/get-started/previous-versions/). CPU smoke tests can use the CUDA-enabled wheels on Linux even when CUDA is unavailable.

## Verify the extracted project

With the environment variables above set, run:

```bash
test "$PUSHT_DATA/pusht_expert_train.h5" -ef "$LEWAM_RUNTIME/datasets/pusht.h5"
checksum=$(cut -d' ' -f1 "$LEWAM_RUNTIME/official-dataset.sha256")
printf '%s  %s\n' "$checksum" "$PUSHT_DATA/pusht_expert_train.h5" | sha256sum -c -
git -C "$PUSHT_RUNTIME/Fast-LeWorldModel" rev-parse HEAD
git -C "$LEWAM_RUNTIME/upstream" rev-parse HEAD
"$TRANSFER" -m unittest discover -s benchmarks/tactile_pusht -t .

run_root="$PWD/runs/tactile-pusht"
cpu_out=$(mktemp -d)
"$FAST" -m benchmarks.tactile_pusht.train scratch \
  --runtime "$PUSHT_RUNTIME" --replay "$run_root/replay-smoke" \
  --output "$cpu_out" --device cpu --steps 1 --batch-size 2 --smoke
```

For a **small GPU check** of progressive and abrupt collection, training, and inference, use the multiseed preflight. It writes into a fresh output directory and does a smoke run. On a Linux GPU workstation with no Slurm, run the body of the script directly:

```bash
nvidia-smi
"$TRANSFER" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
gpu_out=$(mktemp -d)
SLURM_SUBMIT_DIR="$PWD" bash scripts/final_multiseed/preflight.sbatch "$gpu_out"
```

On Slurm, edit the partition, account, QoS, and GPU request in the launcher to match the destination cluster. Then submit from the project root:

```bash
gpu_out=$(mktemp -d "$PWD/runs/tactile-pusht/gpu-smoke.XXXXXX")
sbatch --output="$gpu_out/slurm-%j.log" scripts/final_multiseed/preflight.sbatch "$gpu_out"
```

To also test the official upstream models on a GPU:

```bash
official_out=$(mktemp -d)
"$OFFICIAL" -m benchmarks.tactile_lewam.official --runtime "$LEWAM_RUNTIME" \
  --output "$official_out/lewam" --mode direct --smoke
bash benchmarks/tactile_pusht/official.sh "$official_out/fast-lewm" eval.num_eval=2
```

The existing figures are in `thesis-figures/paper_figures/`. To verify the published aggregates and figure exports against the included episode records:

```bash
"$FAST" thesis-figures/paper_figures/scripts/verify_figures.py
```

For full experiments, start from the commands in [the Push-T benchmark guide](benchmarks/tactile_pusht/README.md) and [the LeWAM reproduction notes](runs/tactile-pusht/pusht-lewam-curriculum/REPRODUCE.md). Use fresh output directories where scripts support them. Historical run manifests, captured source snapshots, and cluster launchers can contain original absolute paths and scheduler settings. Check the input paths before resuming a historical run on a new machine.

On the source host, CPU replay, the one-step training smoke, LeWAM planning, BC and DAgger inference, and figure checks passed. The small GPU preflight could not start because the Slurm controller was unreachable. A clean setup on another host remains unverified.
