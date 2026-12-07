# JEPA-Tactile

The shared dependency target on `merged-shane-jai` is Jai's
[`requirements.txt`](../requirements.txt), using Python 3.8 and the Isaac Gym
Preview TacSL package. See [runtime setup and migration status](docs/jai-runtime.md).
All top-level JEPA requirement profiles now select these same versions.

The Isaac Lab simulation entry points below describe the previous backend.
They have **not** been ported to Isaac Gym and must not be treated as validated
with the new dependencies. Earlier experiment results were produced by the
legacy runtime recorded in `configs/dependencies.json`.

CMSC848X tactile-only manipulation project. Work and caches stay in this project;
the existing `/cmlscratch/shane10j/.venv` is not modified.

## Environments

- `.venv`: Python 3.11, CPU PyTorch 2.7 / torchvision 0.22, pretrained Xela encoder validation.
- `containers/isaac-sim-5.1.0.sif`: NVIDIA Isaac Sim container, pinned by registry digest.
- `containers/isaac-sim-6.0.0.sif`: separate, verified standalone RTX renderer.
- `external/IsaacLab`: v2.3.2, pinned commit in `configs/dependencies.json`.
- `external/tactile-jepa`: upstream source pinned in the same manifest.
- `.sim-site`: project-local simulator additions; separate from the encoder environment.

The Nexus host and tested A4000 node run RHEL 9 / glibc 2.34. Isaac Sim's
glibc 2.35 requirement is handled by the container. Do not install Isaac Sim
into the host's default Python 3.9 environment.

## Encoder smoke test

```bash
cd /cmlscratch/shane10j/WorldModels/JEPA-Tactile
source .venv/bin/activate
python scripts/smoke_encoder.py
```

The script strictly loads the released EMA encoder, restores checkpoint
normalization, and checks finite, deterministic per-taxel outputs. Inputs are
synthetic magnetic-domain samples shaped `[B, 10, 368, 3]`. This establishes
tensor/checkpoint compatibility only; it does not validate simulated force
calibration, real-data preprocessing, grasp quality, or downstream transfer.

Weights and config are checksum-verified by `python scripts/download_encoder.py`.
That script pins the Hugging Face revision and downloads no training datasets.

To rebuild the CPU environment on Nexus:

```bash
/opt/local/stow/Python3-3.11.11/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements-encoder.lock.txt
```

## GPU and simulation

Verified Nexus allocation settings:

```bash
srun --partition=tron --account=nexus --qos=default \
  --gres=gpu:rtxa4000:1 --cpus-per-task=4 --mem=32G \
  --time=00:30:00 --pty bash
```

On that node:

```bash
cd /cmlscratch/shane10j/WorldModels/JEPA-Tactile
bash scripts/preflight.sh
bash scripts/sim_python.sh scripts/smoke_simulator.py
bash scripts/sim_python.sh scripts/smoke_allegro.py
bash scripts/sim_python.sh scripts/smoke_tacsl.py
```

Alternatively submit from the project root with `sbatch scripts/gpu_smoke.sbatch`.
GPU passthrough was verified using the small Ubuntu 22.04 test container.
Full simulator and robot smoke-test status is recorded in `docs/setup-status.md`.

The force launcher uses a physics-only experience. Standalone RTX rendering is
verified in the separate Sim 6.0 container using `scripts/render_python.sh`.
The tactile test uses a nut: the upstream cube option disables force-field sensing.

The Xela-equipped hand and all 368 taxels are now integrated and verified:

```bash
.venv/bin/python scripts/validate_xela.py
# On an allocated GPU:
bash scripts/sim_python.sh scripts/validate_xela_sim.py
.venv/bin/python scripts/audit_hand_meshes.py --render-only
bash scripts/render_python.sh scripts/validate_rendering.py \
  --scene /workspace/assets/generated/xela-hand-display.usd
```

See [Xela integration](docs/xela-integration.md) for geometry/frame conventions,
validation results, recordings, rendering and calibration limits. Force-to-magnetic
conversion is intentionally unavailable until measured calibration data exist.

## Grasp-and-transport development environment

The UR5e and Xela-equipped Allegro form one 22-joint robot. The scene follows
the public DexTouch video: a ground-mounted arm beside a raised white shelf,
checkerboard floor and low red goal. Twelve textured YCB object variants are
selectable; three cup IDs remain unresolved. Physics runs at 120 Hz, actions
at 10 Hz, and force/q/dq history is resampled to 100 Hz. Object state remains
evaluation/diagnostic-only. The [task guide](docs/grasp-transport.md) documents
inferred dimensions, the 90-value baseline profile, reward/control assumptions
and the distinction between hardware anchors and CAD contact surfaces.

On an allocated GPU:

```bash
bash scripts/sim_python.sh scripts/validate_grasp_transport.py
bash scripts/sim_python.sh scripts/run_grasp_transport.py --steps 30
```

The rollout saves `logs/grasp-transport-rollout.npz` and a measured-pose scene.
This is a single-environment development API; no grasping policy is trained.
An independent [scripted pickup check](docs/scripted-pick-test.md) physically
grasps and transports the existing foam brick to the goal; its video is
`logs/scripted-pick.mp4`.

## Door-opening development environment

The door task implements the published 60° lever turn followed by a 50° pull,
with a passive two-joint door, physical latch and randomized horizontal/vertical
placement. Its dark frame, grey leaf, red lever and grounded arm follow the
public DexTouch video. Dimensions and dynamics remain reconstruction assumptions.
See the [door task guide](docs/door-task.md) for the fidelity limits, baseline
observation profile and validation scope.

```bash
# On an allocated GPU:
bash scripts/sim_python.sh scripts/run_door.py --steps 30
# Or submit validation plus a short recording:
sbatch scripts/door_task.sbatch
```

The recording is `logs/door-rollout.npz`. No door-opening policy is trained.

## Valve-rotation development environment

The last task is a passive rounded cross valve on a white cube, with the
ground-mounted arm and checker floor shown in DexTouch's video. Success requires
more than 135° clockwise rotation from a randomized starting angle. Placement
varies by ±0.30 m in both horizontal plane axes. Both Xela and 87-value baseline
profiles are available. See the [valve task guide](docs/valve-task.md) for
configuration, verification and explicit geometry/dynamics assumptions.

```bash
# On an allocated GPU:
bash scripts/sim_python.sh scripts/run_valve.py --steps 30
# Or submit validation plus recordings:
sbatch scripts/valve_task.sbatch
```

The recording is `logs/valve-rollout.npz`. All three task APIs are implemented;
no successful manipulation policy has been trained.

## Proposal learning and planning pipeline

The [pipeline guide](docs/pipeline.md) covers causal replay collection, InfoNCE
fusion pretraining, the official V-JEPA 2-AC predictor, latent rollout training,
joint-space CEM, alternating online updates and evaluation in all three tasks.
The [source ledger](docs/pipeline-provenance.md) explicitly lists everything
directly imported or adapted from the pinned official code, and all local work.

```bash
.venv/bin/python scripts/setup_pipeline.py
.venv/bin/python scripts/validate_pipeline.py
# Bounded GPU integration test; dependencies must be installed as in the guide:
sbatch scripts/pipeline_smoke.sbatch
```

The primary pretrained-Xela path rejects uncalibrated simulation forces.
An explicitly labelled force-native mode supports development. Short functional
training runs have been verified; they do not establish learned task success.

Minimal Lab runtime additions are installed in `.sim-site`, using the simulator's
bundled Python/build tools:

```bash
apptainer exec --cleanenv --bind "$PWD:/workspace" \
  containers/isaac-sim-5.1.0.sif /isaac-sim/python.sh -m pip install \
  --no-cache-dir --no-build-isolation --target /workspace/.sim-site \
  -r /workspace/requirements-sim-runtime.txt
```

`--no-build-isolation` is required because the older `flatdict` build imports
`pkg_resources`, which current isolated setuptools builds no longer provide.
This installs the headless runtime subset; optional retargeters, RL frameworks,
and the full upstream training dependency set are deferred.

The finite Lab tests clear the simulation singleton before closing the app to
remove its GUI-resume callback. They enable Kit fast shutdown only after all
assertions and output writes succeed, avoiding a PhysX cleanup crash.

If the simulator image must be rebuilt, run `bash scripts/pull_simulator.sh`
on a compute node with sufficient local `/tmp` space. It downloads approximately
7.6 GB compressed and builds the SIF using node-local temporary storage, with
the image cache disabled. The launcher disables NVIDIA telemetry consent and
sets `ACCEPT_EULA=Y` for the installed simulator runtime.

## Layout

| Path | Purpose |
| --- | --- |
| `configs/` | Version pins and experiment configuration |
| `scripts/` | Download, preflight, launch, and smoke-test commands |
| `docs/` | Setup status and outstanding research decisions |
| `external/` | Pinned upstream checkouts |
| `checkpoints/` | Downloaded model weights |
| `data/` | Collected causal trajectories and dataset manifests |
| `runs/` | Future training runs |
| `logs/` | Machine-specific verification results |
| `.cache/` | Container and graphics caches |

Generated artifacts and upstream checkouts are ignored by Git. The proposal PDF
is preserved. Only bounded model/planner smoke training has been run; research
training and successful manipulation policy evaluation remain pending.

## Research requirements before collecting a dataset

1. Geometry, ordering and local frames are verified against the upstream Xela
   hardware description. Nominal contact material still needs hardware validation.
2. Obtain force-to-magnetic calibration or adapt an encoder for simulated forces.
   The adapter rejects missing calibration; matching shape does not establish transfer.
3. Validate the assumed UR5e-to-palm mount and actuator/contact parameters against hardware.
4. Resolve the remaining YCB assets and vectorize the three tasks before large-scale training.
5. Validate the implemented observable planning proxies and contact semantics;
   privileged evaluation state is excluded from controller/replay inputs.
6. Validate the documented InfoNCE pair choices and frozen-target schedule, and
   train matched non-JEPA baselines before substantive comparisons.

## Sources

- [Isaac Lab pinned installation](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/docs/source/setup/installation/pip_installation.rst)
- [TacSL demo](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/scripts/demos/sensors/tacsl_sensor.py)
- [Tactile-JEPA source](https://github.com/E-Kovtun/tactile)
- [Xela encoder release](https://huggingface.co/Tactile-JEPA/tactile-jepa-xela)

## Proposal training-data collection

See [the component-wise data plan](docs/data-collection.md) and executable
`configs/data-collection-v1.json`. The initial collection targets 68 causal
force-domain episodes across 12 objects and all three tasks, with preassigned
reset splits and three held-out objects. Run `sbatch scripts/collect_training_data.sbatch`
and inspect `data/proposal-v1/manifest.json` after auditing. The frozen pretrained
magnetic encoder still requires measured calibration; this dataset supports the
explicit force-native development path.

The initial collection is complete: **68 episodes / 8,996 transitions**.
See [actual coverage and readiness](docs/data-collection-results.md); the
force-native replay has passed real loader and finite-forward checks.

## Force-domain JEPA training

A new force JEPA has completed initial encoder, fusion and dynamics training,
followed by CEM and online updates for all three tasks. See
[the actual results and limitations](docs/force-jepa-results.md). The short
control trials did not solve the tasks; the magnetic checkpoint path remains
separate and still lacks full-hand calibration.

The corrective experiment adds contact-aware task search, grasp confirmation,
robot kinematics and residual dynamics. See [the failure diagnosis and matched
evaluations](docs/force-jepa-improvements.md), including the prior-only comparison.
The gradient-separated predictor in `runs/force-jepa-v3/world.pt` improves
held-out latent errors over persistence; full manipulation remains unsolved.

## Controlled in-hand representation comparison

The fixed-wrist Allegro reorientation experiment compares raw tactile, random,
AE, masked AE, JEPA, and shuffled-action JEPA on one shared force dataset.
See the [protocol and reproduction commands](docs/reorientation-experiment.md)
and the [measured results and figures](docs/reorientation-results.md).
For pose-aware control through 180°, see the [MPC and LeWM experiment report](docs/lewm-reorientation.md).
The 72-model comparison uses four data budgets and three training seeds;
physical action ranking, 50-episode control tests, and held-out conditions are
reported separately from the supervised goal-cost ablation. These use coarse
16-link force histories and do not establish transfer of the pretrained Xela
magnetic encoder.

The [action-conditioned temporal JEPA ablation](docs/action-temporal-jepa-results.md)
compares the existing encoder with one-step action conditioning, 1/3/5-step
action conditioning, and shuffled pretraining actions across three seeds.
See the [alignment, validation, and reproduction protocol](docs/action-temporal-jepa-protocol.md).
