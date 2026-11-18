# Proposal pipeline

The pipeline is implemented from collection through staged training, CEM control,
online replay updates and evaluation in all three environments. Its dynamics
transformer is imported directly from the pinned official V-JEPA 2 repository.
The [source ledger](pipeline-provenance.md) lists every reused component and
every adaptation/new component; `configs/pipeline-provenance.json` records hashes.

**The primary pretrained-encoder path still requires a validated force-to-magnetic
mapping. No calibration data currently exist.** Its guard intentionally rejects
raw simulation forces. The separately named `force_native` development path
allows end-to-end simulation tests without pretending to validate pretrained
Xela transfer. No useful manipulation policy has been trained by setup runs.

For measured magnetic data, use the upstream Xela preprocessing/baseline policy
before supplying magnetic residual windows. For calibrated simulation, set
`model.calibration_path` to an NPZ containing `matrix[368,3,3]` and `bias[368,3]`
fitted to paired forces and magnetic residuals. Encoder normalization statistics
are not a substitute for that mapping. No calibration file has been fabricated.

```mermaid
flowchart LR
    A[Actor tactile history and proprioception] --> B[Frozen released Xela encoder or explicit force-native fallback]
    B --> C[368 tokens + learned positions + proprioception fusion]
    C --> D[Fused latent state]
    D --> E[Official V-JEPA 2-AC predictor]
    F[22 joint action candidates] --> E
    E --> G[Predicted latent and observable heads]
    G --> H[Tactile/proprioceptive task costs]
    H --> I[Adapted joint-space CEM]
    I --> J[Execute first joint action]
    J --> K[Causal episode replay]
    K --> L[Teacher-forced + autoregressive L1 updates]
    L --> E
```

## Environment and installation

Work from `/cmlscratch/shane10j/WorldModels/JEPA-Tactile`. The existing `.venv`
supports CPU learning tests. GPU learning/control use the CUDA PyTorch already
inside `scripts/sim_python.sh`; its CUDA torch/torchvision must not be replaced
by the host's CPU packages.

```bash
.venv/bin/python scripts/setup_pipeline.py --install --download-runtime-wheels
.venv/bin/python scripts/validate_pipeline.py
# On an allocated A4000, install only the small local runtime additions:
bash scripts/sim_python.sh -m pip install --no-deps --no-index --find-links /workspace/.cache/pipeline-wheels --target /workspace/.sim-site -r requirements-pipeline-runtime.lock.txt
bash scripts/sim_python.sh scripts/smoke_pretrained_pipeline.py --device cuda:0
```

The last command uses explicitly synthetic magnetic-domain inputs to test the
released frozen encoder, fusion and official predictor together. It does not
calibrate simulation or demonstrate sensor transfer. The source checkout and
small dependencies have already been installed in this workspace.

## Configurations

| Configuration | Purpose |
| --- | --- |
| `configs/pipeline-proposal.json` | Primary frozen pretrained magnetic encoder; missing calibration is rejected |
| `configs/pipeline-force-development.json` | Explicit, randomly initialized force-domain fallback for simulation development |
| `configs/pipeline-smoke.json` | Tiny force-native model and short tests; explicitly permits contact-free plumbing data |
| `configs/pipeline-ac-trunk-scale.json` | Optional original 24×1024, 16-head predictor trunk scale; tactile inputs remain adapted; memory/latency not validated |

Model shapes must match when loading a fusion/world checkpoint. Model provenance
is checked on load. Planner/objective settings can be changed separately. Saved
optimizer state is available in checkpoints; the current stage commands start a
fresh optimizer rather than claiming an exact interruption/RNG resume.

## Staged use

The following commands reproduce the bounded development run. Use an allocated
GPU for simulator commands. Global `--config`/`--device` options precede the stage.

```bash
# 1. Collect complete causal episodes (repeat for door and valve).
bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 collect --task grasp --episodes 4 --steps 8 --output data/pipeline-smoke
bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 collect --task door --episodes 4 --steps 8 --output data/pipeline-smoke
bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 collect --task valve --episodes 4 --steps 8 --output data/pipeline-smoke
.venv/bin/python scripts/audit_replay.py data/pipeline-smoke
# 2. Train the tactile/proprioception fusion with symmetric InfoNCE.
.venv/bin/python scripts/pipeline.py --config configs/pipeline-smoke.json pretrain --replay data/pipeline-smoke --steps 3 --output runs/pipeline-smoke/fusion.pt
# 3. Freeze the representation; train the official AC predictor and observable heads.
.venv/bin/python scripts/pipeline.py --config configs/pipeline-smoke.json train --replay data/pipeline-smoke --checkpoint runs/pipeline-smoke/fusion.pt --steps 4 --output runs/pipeline-smoke/world.pt
# 4. Execute receding-horizon CEM; the same checkpoint/API works for all three tasks.
bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 evaluate --task valve --episodes 1 --steps 3 --seed 1000 --checkpoint runs/pipeline-smoke/world.pt --output logs/pipeline-eval
# 5. Alternate MPC execution and replay-based predictor updates.
bash scripts/sim_python.sh scripts/pipeline.py --config configs/pipeline-smoke.json --device cuda:0 online --task valve --episodes 1 --steps 4 --seed 2000 --checkpoint runs/pipeline-smoke/world.pt --replay data/pipeline-smoke --output runs/pipeline-smoke/online
```

`sbatch scripts/pipeline_smoke.sbatch` reruns the bounded checks on Nexus.
The CUDA launcher also supports `pretrain`/`train` directly without starting a
SimulationApp. For research runs, select the development or primary model config,
collect substantially more contact-rich trajectories, and increase training
steps. Run separate collection commands with `--env-config configs/grasp-ID.json`
to cover the available objects. Short random walks are not varied stable grasps.
Non-smoke force-domain pretraining rejects effectively contact-free replay.

## Data and model details

Each episode NPZ contains `history[T+1,10,368,3]`, measured `proprio[T+1,69]`,
normalized position `actions[T,22]`, observable contact labels, terminal/truncation
flags, robot joint bounds and JSON metadata. No object poses, door/valve joint
angles or privileged rewards enter this format. Histories contain only causal
100 Hz samples; policy transitions are at 10 Hz. The initial hold that fills
history is recorded as a warmup and counted in evaluation step totals.

The loader does not guess action alignment from older diagnostic recordings.
Use the collector's explicit T+1/T schema. Windows never cross resets. A stable
task/environment/reset-seed group keeps duplicate recollections on the same side
of the train/validation split. InfoNCE negatives use distinct reset groups.
Validation is episode-held-out; object-held-out studies still require collecting
and assigning the relevant object groups separately.

The encoder produces 368×192 tokens. The local fusion adds learned taxel positions,
one proprioception token and a CLS token. It uses the observable 69-value state,
an extension beyond the proposal's 22 joint values. InfoNCE positives are two
masked/noisy views of one state; this choice is explicit because the proposal
does not define positive pairs. Varied-grasp/object invariance is not established
by this augmentation alone.

During dynamics training the representation is frozen. The official predictor
uses one fused state token per frame, 22-D actions, normalized measured joint
states and its original causal attention/RoPE blocks. Teacher-forced and
autoregressive L1 losses follow official AC training. A local head predicts
proprioception, pooled tactile features and contact; later imagined steps use
predicted joint state instead of unknown future simulator state. Auxiliary
targets come only from recorded actor observations.

## Planner choices and proposal nuances

CEM is an optimizer, not a trainable network here. It samples joint-position
sequences, scores imagined outcomes, keeps elites, updates its distribution and
executes the first action. Online training alternates this process with predictor
gradient updates. The sampling constraints and normalized-position semantics
match this project's environment API; they replace the official helper's
Cartesian/gripper commands.

All costs minimize positive penalties. A standardized imagined 0.05 rad wrist
perturbation and return tests predicted tactile signature stability. Contact
change/loss and expected non-contact steps discourage endless exploration.
The proposal's literal elapsed-step penalty would be constant for a fixed
horizon, so expected non-contact steps are an explicit local interpretation.

Task objectives are observable proxies, not hidden task-state oracles:

- **Grasp/transport:** acquire persistent tactile contact, preserve contact under
  the wrist probe, lift the palm relative to its contact pose, then move toward
  the provided goal prior with a configurable palm offset. The transport/lift
  phases make the proposal's grasp-stability objective executable for placement.
- **Door:** after persistent contact, track configurable robot-joint waypoints
  relative to the contact pose while preserving tactile stability. The current
  wrist-turn/pull waypoints are hand-authored assumptions, not author-provided
  trajectories or validated door demonstrations.
- **Valve:** after persistent contact, favor clockwise palm-orientation change
  relative to the contact pose, with stability and contact penalties. Wrist
  rotation is a proxy for turning a grasped valve, not a measurement of its hinge.

The controller accepts only actor observations and the robot's held command;
simulator `info` is not an argument. Success/hinge/object state is used exclusively
by the environment evaluator and final metrics. Contact with a support can look
like useful contact to this proxy; learned contact semantics and robust task
objectives remain research questions. Replace the assumed door trajectory with
recorded robot references and validate objectives before reporting performance.

## Validation and current limits

`logs/pipeline-validation.json` records CPU tests of source identity, causality,
action conditioning, two-stage gradients, checkpoint reload, decreasing fixed-
batch loss, replay/reset boundaries, all three costs/CEM paths, action constraints,
strict frozen Xela loading and rejection of uncalibrated forces.
`logs/pipeline-pretrained-cuda-0.json` records the synthetic magnetic CUDA check.
Collection/evaluation logs are `logs/pipeline-collect-*.log` and
`logs/pipeline-eval-*.log`; `logs/pipeline-online.log` records alternating updates.

Setup collected 12 short episodes and exercised all three controllers plus an
online update cycle. These are functional checks, with zero task successes,
not trained-policy results. Nearly all random-action windows lack contact;
`logs/replay-audit.json` reports the actual coverage. The tiny planner's median
observed latency was about 70 ms, with startup spikes; simulation's 10 Hz action
clock is not a guarantee of 10 Hz wall-clock operation, especially during updates.

Evaluation records success rate, a Wilson interval, steps to success, time to
first observable contact, warmup steps and planning latency. Contact-based
exploration is a declared metric proxy. `--ablation zero_tactile` and
`--ablation shuffle_taxels` exercise observation ablations; they are not a
trained non-JEPA/DexTouch RL baseline. A matched learned baseline, large-scale
vectorization, contact-rich training, objective validation, force/magnetic
calibration and exact-author-environment comparisons remain experimental work.
