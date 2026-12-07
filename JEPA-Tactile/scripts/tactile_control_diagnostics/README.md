# Tactile control diagnostics and persistent learning

The parent experiment is the 25,000-update stock-cube precision teacher and the preserved tactile distillation corpus. New outputs are under `runs/tactile-control-diagnostics-20261127`. Use `program.py ROOT summarize` to refresh the run registry and progress report from published artifacts.

## Immediate diagnostics

`audit.py` reconstructs the deterministic teacher and its checkpoint normalization from saved pre-action observations. Its schema documents the 146 original feature slots. The full-corpus audit checks causal tactile timing and the equality of previous raw commands with the action executed on the preceding decision. The CPU comparison uses a 0.0002 rad maximum tolerance and a 0.000002 rad RMS tolerance for physical targets. The first 0.00005 rad maximum criterion was exceeded in the GPU-to-CPU comparison and remains documented in the artifact.

The physical action-path matrix compares original execution (A0), clipped action execution (A1), physical-target round trip (A2), and clipped execution with a shadow raw previous-action feature (A3). Each uses four matched 128-trial shards. The other matrices cover controlled observation bias, noise and latency, the saved students, passive and random controls, and uninterrupted switch and recovery experiments. Simulator failures remain visible as missing shards. `reference.py` reanalyzes the earlier autonomous trajectories using the selection hierarchy and measured rotation, progress and stationarity.

## Privileged imitation controls

The clone matrix includes teacher-sized and small exact-state networks, bounded and raw commands, physical loss, observation ablations, and 16-, 64-, and 256-trajectory memorization subsets. A cycle visits each selected training transition once in randomized order. The training artifact counts visited windows and completed steps explicitly. The physical evaluation gate uses original reset seeds and verifies the starting object pose, hand state and target for the fixed-goal memorization subset. If the full-state clones fail to show acquisition above passive control, the gate starts privileged DAgger with three intervention probabilities and fresh collection resets.

## Persistent estimation and deployment

E0–E9 cover a constant calibration, instantaneous models, finite windows, persistent GRU and LSTM models, and autoregressive SO(3) integration. Quaternion increments left-multiply the previous estimate in world coordinates. Estimation uses tactile and proprioceptive information, executed action history and one reset calibration. Goals appear in separate task inputs. Positions are relative to the environment origin, with a fixed wrist. Training works on contiguous reset-specific sequences. Full-quaternion and symmetry-aware errors are published separately. The frozen teacher adapter replaces selected object components and recomputes the relative quaternion. H6 derives dwell and verification from the estimate.

The estimator-coupled trainer uses the pretrained stock actor, its fixed normalizer, and a privileged critic. It supports immediate and per-episode gradual substitution. Online supervision updates the estimator after PPO has completed its epochs on a rollout. The online update mixes current trajectories and replayed original teacher data. Estimated-state deployment evaluations use H6 throughout.

## Direct recurrent PPO

R3 encodes proprioceptive and tactile observations with a 256/256 ELU MLP, carries a 256-value GRU state, and emits stock absolute joint actions through a Gaussian head. The 1024/512/256/128 privileged value network is feedforward. The installed RSL-RL recurrent storage preserves ordered fragments, masks, and initial hidden state. Actor scaling is fixed during PPO replay. Object state enters the critic and reward. Reset orientation calibration and externally issued new goals are task inputs. The actor omits ground-truth dwell and verification. Episode reset clears the corresponding recurrent lane. PPO rollout boundaries preserve actor memory.

The direct production gate uses measured throughput and retains exactly 2,621,440,000 planned decisions at any supported environment count. Segment checkpoints are cumulative. Live simulation and recurrent state restart across Slurm segments. The 32- and 256-environment checks include actor isolation, tactile sensitivity, finite gradients, hidden resets and pre-update likelihood agreement. The separate resume and throughput jobs gate production submission. Held diagnostics are released after production submission. A milestone monitor queues independent policy evaluation from each saved checkpoint.

## JEPA and richer sensing

The pretraining matrix compares task-independent causal history, action summaries, an ordered GRU, and recursive action prediction with one- and multi-horizon losses. It uses the executed clipped action prefix, an EMA target, variance regularization and held-out persistence, shuffled-action and zero-action baselines. The downstream history encoder and estimator each carry persistent state. Existing raw, reconstruction and JEPA encoder checkpoints are evaluated in the matched E6 architecture. Label-efficiency arms use fixed whole-trajectory subsets.

The sensor audit distinguishes filtered normal forces in world, wrist and link coordinates from privileged PhysX contact-centroid, normal-moment and tangential-force prototypes. The sensor provides link resultants. A spatial taxel model is unavailable. The raw PPO acquisition gate uses the strict reach rate on goal changes of at least 30°, comparing its lower 95% binomial limit with the passive control's upper limit. A passing checkpoint releases matched 500M-decision D1–D5 PPO jobs and a fresh stock-cube qualification bank with 72 world-Y angles, random exact half turns, Haar targets, successive goals, sensor perturbations, and mass and friction variation. The same gate queues zero-shot asymmetric cuboid evaluation. Cuboid adaptation and seed replications depend on those results.

## Reproduction commands

```bash
.venv/bin/python scripts/tactile_control_diagnostics/audit.py runs/tactile-control-diagnostics-20261127
.venv/bin/python scripts/tactile_control_diagnostics/program.py runs/tactile-control-diagnostics-20261127 summarize
.venv/bin/python scripts/tactile_control_diagnostics/plots.py runs/tactile-control-diagnostics-20261127
```

The `*.job` receipts and registry list the submitted jobs. Full configurations, restart checkpoints, matrices and completed rollouts live with each run.
