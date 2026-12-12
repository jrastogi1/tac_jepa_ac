# Tactile Push-T

This benchmark starts with the official Fast-LeWM object checkpoint and the
stable-worldmodel 0.0.6 Pymunk environment. The workspace uses the JEPA-Tactile
research checkout, which contains the Allegro simulation and experiment
workflows.

## Phase A reproduction

From the repository root, choose an isolated runtime and a separate dataset
directory. The source archive is 13.1 GB and expands to a 46.3 GB HDF5 file.
The checksum-verified HDF5 is opened read-only.

```bash
export PUSHT_RUNTIME=/absolute/path/to/pusht-runtime
export PUSHT_DATA=/absolute/path/to/pusht-data
export PUSHT_PYTHON=/opt/local/stow/Python3-3.10.14/bin/python3.10
bash benchmarks/tactile_pusht/setup.sh
mkdir -p "$PWD/runs/tactile-pusht"
sbatch --output="$PWD/runs/tactile-pusht/smoke-%j.log" \
  benchmarks/tactile_pusht/official.sbatch \
  "$PWD/runs/tactile-pusht/official-smoke" eval.num_eval=3
sbatch --output="$PWD/runs/tactile-pusht/baseline-%j.log" \
  benchmarks/tactile_pusht/baseline.sbatch "$PWD/runs/tactile-pusht/baseline"
```

The smoke command executes upstream `eval.py` directly. The full command
records simulator trajectories and solver timings around that same script. It
runs the published default and the paper's consistency variant with weight 1
and a 2+3 block decomposition. Each CEM plan contains 25 raw two-dimensional
commands. Each of the five prefix tokens packs five distinct commands.
The official buffer executes the 25 raw commands once each before replanning.

Upstream passes an offset of 25 to an exclusive HDF5 slice and uses its last
frame as the goal, so the goal is 24 rows after the start. The fixed official
bank preserves this behavior and records both row IDs and states. The original
success flag requires joint pusher and block positional distance below 20
simulator units and angular distance below 20 degrees at any time during the
50-action evaluation. Final error and success therefore measure different
aspects of a trajectory.

The full command writes the official results and rollout MP4s, Hydra config,
action statistics, initial and goal states, final errors, and per-solve
latencies. See `sources.json` for the exact Git commit and Hugging Face
revisions. The isolated runtime records a resolved environment lock.

[Fast LeWorldModel paper](https://arxiv.org/abs/2606.26217v2) ·
[Official implementation](https://github.com/Yuntian-Gao/Fast-LeWorldModel) ·
[Official expert archive](https://huggingface.co/datasets/quentinll/lewm-pusht)

## Official data inspection

The archive has 2,336,736 rows and 18,685 source episodes. It stores 224×224
RGB frames with the Blosc HDF5 filter supplied by `hdf5plugin`. Source state contains
pusher position, block position, block angle and pusher velocity.
Proprioception contains pusher position and velocity.

```bash
python="$PUSHT_RUNTIME/.venv/bin/python"
data="$PUSHT_DATA/pusht_expert_train.h5"
output="$PWD/runs/tactile-pusht"
"$python" -m benchmarks.tactile_pusht.source verify "$PUSHT_RUNTIME"
"$python" -m benchmarks.tactile_pusht.source inspect "$data" "$output/source-data.json"
"$python" -m benchmarks.tactile_pusht.source select "$data" "$output/splits.json"
```

Data inspection tests the two neighboring action alignments against the
original 10-substep pusher controller. The observed canonical alignment
passes with a 99th-percentile position error of 0.000030 simulator units
across 2,299,366 transitions. The official row sampler is kept separately
from the nested training, validation and test splits.

The runtime lives in `$PWD/data/tactile-pusht` and the source archive
lives in `$PWD/data/pusht_expert_train.h5`.

## Sensor, replay and smoke tests

The circular pusher adds a passive 32-taxel ring through the existing
`(0, 0)` Pymunk post-solve callback. Normal and signed tangential channels
are impulses summed over the ten 10 ms physics substeps. The channel basis
is the pusher's local radial and counterclockwise tangential directions.
Each contact is linearly interpolated across adjacent taxels, including
the seam. Pymunk supplies aggregate arbiter impulse. The implementation
shares that impulse among manifold points before projecting it onto nearby
taxels. Occupancy records the largest interpolation weight in the transition.
The stock kinematic pusher and static walls produce no wall reaction impulse
when the solver skips their pair. The sensor exposes solver contacts without
adding collision geometry or force feedback.

Replay restores source row 0 and executes each command once. The reading
from command `t` is in observation `t+1`. The initial tactile observation
is zero and marked invalid. Replayed frames and tactile observations from
the same simulator state are stored together. Byte-identical RGB can use
an HDF5 virtual link to the source. Recorded and replayed privileged state,
contact counts and fidelity errors live in the diagnostic group. The
training reader opens only the sensory group.

```bash
bash benchmarks/tactile_pusht/smoke.sh "$PWD/runs/tactile-pusht" cpu
python="$PUSHT_RUNTIME/.venv/bin/python"
root="$PWD/runs/tactile-pusht"
data="$PUSHT_DATA/pusht_expert_train.h5"
"$python" -m benchmarks.tactile_pusht.replay --source "$data" \
  --source-report "$root/source-data.json" --split "$root/splits.json" \
  --output "$root/replay"
"$python" -m benchmarks.tactile_pusht.validate --root "$root/replay" \
  --split "$root/splits.json" --source-report "$root/source-data.json"
```

The smoke suite checks sensor wraparound and signs, transition timing,
state and pixel parity under paired commands, dense checkpoint compatibility,
and blind planner invariance to inaccessible RGB. It also runs small
training updates for every variant and checks evaluation and diagnostic
outputs. Pass `cuda` to run with the CUDA runtime.

## Gated training and evaluation

The full pilot uses 500 accepted training trajectories and disjoint held-out
source episodes. The 50 official evaluation episodes are excluded from the
nested data splits. The same statistics, architecture, optimizer budget,
history length and planner budget apply to the student comparisons.
CEM keeps the official 25-command planning sequence. `evaluate --execute`
can shorten feedback intervals for separately recorded evaluation runs.

```bash
root="$PWD/runs/tactile-pusht"
teacher_job=$(sbatch --parsable --output="$root/teacher-%j.log" \
  benchmarks/tactile_pusht/teacher.sbatch "$root")
student_job=$(sbatch --parsable --dependency="afterok:$teacher_job" \
  --kill-on-invalid-dep=yes --array=0-1%2 --output="$root/students-%A_%a.log" \
  benchmarks/tactile_pusht/student.sbatch "$root" curriculum abrupt)
controls_job=$(sbatch --parsable --dependency="afterok:$student_job" \
  --kill-on-invalid-dep=yes --array=0-4%2 --output="$root/baselines-%A_%a.log" \
  benchmarks/tactile_pusht/student.sbatch "$root" fixed scratch blind-self tactile proprio)
sbatch --dependency="afterok:$controls_job" --kill-on-invalid-dep=yes \
  --output="$root/comparison-%j.log" benchmarks/tactile_pusht/compare.sbatch "$root"
```

Start the teacher command after the full baseline and data preparation.
The teacher job also executes the official checkpoint in the instrumented
environment and verifies paired parity. The measured 50-episode runs
pin reset seeds for reproducibility because the HDF5 has no seed column.
The unmodified three-episode smoke uses upstream's own reset behavior.

World models keep the checkpoint's ViT, projector, action-prefix encoder,
predictor and prediction projection. New circular convolution and
proprioceptive branches feed a causal Transformer with eight raw steps of
history. A small residual augments the 192-dimensional visual latent.
The history stores only already executed commands. The modality adaptation
stage freezes the backbone for 2,000 updates. Joint adaptation unfreezes
the dynamics for 3,000 updates and applies the original 0.09 SIGReg weight.
The visual backbone remains frozen by default. The frozen multimodal
teacher then supplies dense prefix targets and same-state alignment targets.
The curriculum spends the final quarter of 12,000 updates fully blind.
The fixed-dropout control matches expected cumulative visible patch exposure.
Complete removal bypasses RGB encoding. Patch masking zeros selected
normalized patches before the ViT.

All training commands resolve their settings from `config.json`.
The optimizer uses gradient accumulation to reach the configured batch on
16 GB cards. SIGReg is computed per microbatch. Resume with the same
command and output directory. Each run keeps a resumable `latest.pt` and a
`best.pt` selected by held-out prefix error. For distillation the selection
uses fully blind prefix error, with matched rollout evaluations recorded
separately. The full student campaign begins only after the teacher's
closed-loop performance and sensory sensitivity pass qualification.

```bash
python="$PUSHT_RUNTIME/.venv/bin/python"
root="$PWD/runs/tactile-pusht"
"$python" -m benchmarks.tactile_pusht.evaluate blind \
  --runtime "$PUSHT_RUNTIME" --source "$PUSHT_DATA/pusht_expert_train.h5" \
  --replay "$root/replay" --split "$root/splits.json" --protocol validation \
  --checkpoint "$root/curriculum-42/best.pt" --teacher "$root/teacher-joint/best.pt" \
  --output "$root/curriculum-42/manual-validation"
```

The primary blind task uses a teacher-encoded goal cached before any
policy decisions. The goal reference contains the archived goal image and
desired pusher proprioception, with tactile explicitly unavailable.
`evaluate --goals path/to/goal-latents.pt` reuses that exact bank without
goal-image encoding at deployment. Blind online inputs are restricted to
proprioception, tactile history, and executed commands. The self-supervised
scratch and blind-self controls use an offline goal history projected in
their own latent space. Their goal construction should be reported alongside
their scores. `--contact-initialized` selects a separate held-out protocol
and reaches the initial contact using authentic preceding simulated steps.

`diagnose` saves action-shuffle, zero-action, random-action and persistence
errors by horizon and contact history. It also runs frozen physical probes
and candidate rankings against simulated outcomes. `report` and `figures`
consume measured files. The campaign saves representative videos, the
training and alignment curves, closed-loop curriculum evaluations and
paired test comparisons. Use separate pilot outputs and `PUSHT_TRAIN_SEED`
for additional student seeds. The first pilot uses one seed. Run the
100/1,000/2,000-trajectory studies only after assessing the 500-trajectory
pilot, with independent fit statistics and the same nested source split.
The public visual checkpoint was pretrained on a much larger dataset than
the additional multimodal pilot data.

### Two-GPU teacher training

Set `PUSHT_GPU_COUNT=2` inside a single-node Slurm allocation with two
visible CUDA GPUs. The Nexus `medium` QoS permits this allocation. The
trainer assigns whole microbatches to each GPU and synchronizes their
gradients for one optimizer update. The global batch size, microbatch size,
and validation protocol are shared with the single-GPU run. New metrics
record the GPU count and per-device peak memory. The latest checkpoint
can resume with a different GPU count. Stop any earlier writer before
resuming into the same output directory.

## Local thesis runtime

From the JEPA-Tactile root, use the installed Push-T runtimes:

```bash
export PUSHT_RUNTIME="$PWD/data/tactile-pusht"
export LEWAM_RUNTIME="$PWD/data/tactile-pusht-lewam"
export PUSHT_DATA="$PWD/data"
export SDL_VIDEODRIVER=dummy
"$LEWAM_RUNTIME/transfer/bin/python" -m benchmarks.tactile_lewam.curriculum_dagger --help
"$LEWAM_RUNTIME/transfer/bin/python" -m scripts.abrupt_two_gpu.run --help
```

Submit the thesis Slurm scripts from the repository root. The abrupt and
multiseed scripts also accept `JEPA_TACTILE_ROOT` for jobs that run from
a source snapshot. The installed environments use the host's Python 3.10
installation, and the GPU jobs require CUDA and the configured Slurm resources.

The project stores one copy of the Push-T source archive at
`data/pusht_expert_train.h5`. The upstream LeWAM path
`data/tactile-pusht-lewam/datasets/pusht.h5` is a relative link to the same
file. Both archive names refer to identical HDF5 contents.
