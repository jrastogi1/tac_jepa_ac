# Spatial tactile sensing and online distillation

This run uses the original stock Allegro cube and frozen 25,000-update PPO teacher. The prior tactile PPO and earlier distillations remain separate entries in the new baseline manifest. The launch registry records actual Slurm submissions and the result report reads published artifacts.

## Sensing and matched corpus

The original sixteen object-filtered link-force resultants are F1. F2 adds a contact mask and normal-force-weighted link-local centroid. F3 adds link-origin normal moments. F4 reads PhysX friction forces in addition to normal resultants. The spatial layouts use 48, 144 or 304 sites derived from the stock finger collision geometry. Contacts are assigned to the nearest site on their own link. F8 combines the medium layout with contact localization and friction channels.

The spatial and friction readings are idealized simulator measurements. The current candidate layout covers the sixteen finger links, with no palm channels. The contact buffer is queried at 30 Hz, using the 120 Hz physics step as the conversion interval for the force APIs. The 32-lane pilot measured a maximum 7.63 µN difference between detailed normal resultants and the original contact matrix, and a maximum 3.82 µN spatial force-summation residual. That pilot used 128 decisions per episode and is a sensor integration check.

Collection records 3,000 fixed, 1,000 successive, 1,000 perturbed exploration and 1,000 recovery episodes. Every sensor variant sees the same recorded trajectory. Only first-episode frames enter the estimator losses. Corpora store privileged labels separately from permitted actor observations, with split assignment based on reset identity. Sensor channels use scaled floating-point values and are stored as compressed float16 arrays. A training-only occupancy calculation selects 10 and 50 sites from the 304-site candidate grid. The 50-site comparison uses a fixed geometry-distributed layout of the same width.

Matched estimators use a 256-unit embedding and GRU, with constant calibration, instantaneous prediction and recurrent SO(3) integration controls. Full-quaternion error and error modulo the cube's 24 proper rotations are reported separately. Estimates use whole trajectories for evaluation and contiguous truncated backpropagation for training.

## Online DAgger

The primary masked GRU trainer queries the original teacher before every student-executed physical transition. A 64-decision rollout is followed by five supervised epochs in four sequence minibatches. AdamW uses a 0.0001 learning rate and 1.0 gradient clipping. The default action head uses a bounded output with physical joint-target MSE. The diagnostic full-state student uses a raw action head and raw-action MSE. Replay, auxiliary state losses, carry-versus-recompute handling, and separate teacher mixing and warm-start jobs are available in the same trainer.

Ordinary actors receive joint state, clipped executed commands, current commanded targets, one reset calibration, externally supplied goal and task settings, and the selected tactile channels. True current orientation, relative quaternion, scalar goal error and full privileged state each appear only in explicitly labeled oracle arms. The all-state smoke reached 8,192 expert queries with zero interventions. The aggregate-force throughput job reached 524,288 queries, 80 optimization updates and zero interventions at 2,048 lanes. The forced resume resets live simulator and recurrent state and restores the optimizer, model and cumulative accounting.

The ordinary 26.2M and 52.4M runs remain separate from the learning-based 147.5M and 262.1M decisions. Production selection requires the complete full-state online control, both spatial pilots, and the matched aggregate pilot. The detailed sensor benchmark can reduce the environment count while preserving decision budgets.

## Factorized teacher, precision and JEPA

Factorized controllers with 8, 16 and 32 latent dimensions fit the original teacher's raw actions. Selection requires a 512-trial matched physical panel, with at least 90% terminal success, 95% strict reach, retention comparable to the original teacher and a comparison on exact half-turn targets. Underperforming factorized teachers follow a privileged DAgger refinement before the optional privileged PPO branch. A qualified teacher supplies frozen latent targets and inherited motor weights to the latent students. The latent objectives compare latent-only, latent plus action, orientation auxiliary, and action-only supervision.

Independent evaluation reports acquisition at 5°, 10°, 15°, 20° and 30° alongside terminal accuracy and retention. Separate relaxed-task training uses 20°. Advanced evaluations include matched dense world-Y, Haar and random-axis exact 180° goals and persistent successive-goal runs. Robustness and replication gates require evidence of acquisition. The experimental zero-shot cuboid evaluation is separate from the stock-cube comparisons.

The JEPA scheduler depends on measured acquisition by a conventional tactile student and the completed matched corpus. It compares reconstruction, random frozen, directly learned, observation-only and action-conditioned representations. Offline predictor horizons and shuffled, zero-action and persistence controls are separate from downstream action imitation. The actor uses the pretrained frame encoder with its own causal recurrent controller. The matched offline label-efficiency comparison counts pretraining separately.

## Research references

- *Which Taxels, Not How Many* reports that contact-informed placements can match much larger uniform layouts under a matched teacher and decoder protocol. The current experiment derives its candidates from the stock Allegro collision asset and selects locations using only the training split. [Paper](https://arxiv.org/abs/2611.10647)
- *Tactile Genesis* distinguishes aggregate and per-taxel sensing and uses separate student tactile observations and full privileged teacher state. Its results motivate comparisons across sensing layouts and auxiliary supervised decoders. [Paper](https://arxiv.org/html/2606.22332v2)
- *AnyRotate* evaluates dense touch for gravity-invariant multi-axis manipulation, including transfer across objects and hand directions. Its task has a different control and success protocol from the 5° endpoint tests here. [Paper](https://arxiv.org/abs/2405.07391)
- *PTLD* trains a privileged latent representation and uses real deployment-policy trajectories for subsequent tactile-encoder DAgger. The paper reports three two-minute-trajectory collection rounds totaling about 180 minutes per tactile policy. This run uses a vectorized 64-decision simulator rollout and the existing stock precision teacher. [Paper](https://arxiv.org/html/2603.04531v2)
- *TacBPM* transfers a tactile-conditioned behavior prior into downstream control through latent residual actions. The factorized teacher here uses a privileged latent target and compares action imitation directly. [Paper](https://arxiv.org/abs/2609.18174)

## Reproduction

```bash
PYTHONPATH=. .venv/bin/python scripts/spatial_tactile/report.py
.venv/bin/python scripts/spatial_tactile/program.py launch
```

Run the second command only with the associated smoke and factor job receipts present. It registers idempotent dependencies. The run directory contains submitted job commands, datasets, evaluation shards, checkpoints and update logs.
