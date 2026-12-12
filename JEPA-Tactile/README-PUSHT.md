# JEPA-Tactile Push-T thesis reproduction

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
