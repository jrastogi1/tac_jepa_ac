# Force-domain JEPA training

The magnetic checkpoint path cannot be calibrated with the available complete-hand
reference data. This experiment instead trains a new tactile JEPA from random
weights on simulator forces. It needs no force-to-magnetic conversion and makes
no claim about transfer from the released magnetic Xela checkpoint.

## Model and stages

`jepa_tactile/learning/force_jepa.py` implements a local adaptation of the pinned
Tactile-JEPA context/EMA-target/predictor objective. It does not reuse its weights
or claim architectural identity with its published 12-layer encoder.

- Input: causal `[B,10,368,3]` local forces. Signed `log1p(abs(force)/2)` followed
  by axis-wise statistics fitted exclusively on the training contact views.
- Encoder: 192-dimensional taxel tokens, learned taxel positions, four transformer
  layers and three heads. Output: `[B,368,192]`.
- Masks: two geometric nearest-neighbor regions within individual patches and
  two global sets stratified over all 18 patches. Their union is completely
  removed before context attention; the predictor receives position-tagged mask
  tokens instead. No masked force value enters visible context.
- Objective: masked latent MSE against the stop-gradient, deterministic full-input
  target encoder; its weights follow the context encoder by EMA (0.994 to about
  0.9999). A two-layer prediction transformer is trained with the context encoder.
- After this stage the EMA encoder is frozen, including during InfoNCE fusion
  and online world-model updates. It replaces the old force-native MLP via the
  separate `encoder_mode="force_jepa"`.
- Fusion retains the existing two-layer 128-dimensional transformer and InfoNCE
  objective. Dynamics retains the directly imported official AC transformer and
  teacher-forced/autoregressive latent L1 plus observable losses.

Initial pilot budgets: **1,000 JEPA, 1,000 fusion, 2,000 dynamics updates**.
Fusion/JEPA use 28 independent training contact episodes; 12 contact episodes
are held out. Dynamics uses the complete 42 training/14 validation episodes.
The 12 unseen-object episodes are only evaluated after offline training and do
not enter normalization, optimization or checkpoint selection.

## Execute and inspect

The initial pilot runs under Slurm job `8092416`:

```bash
sbatch scripts/train_force_jepa.sbatch
```

The current batch script targets `runs/force-jepa-v1/`. The trainer refuses to
overwrite existing stage checkpoints. Choose a new output path consistently
in the batch script for another experiment; this is not an exact optimizer/RNG
interruption-resume implementation.

Artifacts:

- `tactile.pt`: EMA force encoder, context/predictor state, optimizer and training
  IDs, normalization provenance, masks and final held-out JEPA diagnostics.
- `fusion.pt`, `world.pt`: frozen-encoder fusion and dynamics checkpoints.
- `config.json`: a separate force-JEPA configuration; the primary magnetic
  proposal config is unchanged.
- `jepa-learning.json`, `fusion.json`, `world.json`: optimization records.
- `heldout-prediction.json`: validation/unseen-object teacher-forced and
  autoregressive errors by horizon; persistence, zero tactile, representation
  proprioception ablation and shuffled-action controls. Ablated predictions are
  compared against the original unablated target latents.
- `fusion-ablation.json`: separate read-only InfoNCE check with identical
  augmentation randomness for real/zero tactile inputs.
- `cem-{task}/`: one 60-action CEM episode per task, fresh reset seed 10000.
- `online-{task}/`: one 24-action episode per task, seed 20000, with updates after
  at least four transitions and an independently adapted `online.pt` checkpoint.
  Each task starts from the same offline world model. These seeds hash to the
  training split under the actual task config; validation/test replay is excluded.
- `status.json`, `source-provenance.json`, `source/`: run progress and source
  snapshots. Simulator time is distinct from wall-clock/planning latency.

## Validation and interpretation

Implementation tests checked that hidden-force perturbations leave visible
context unchanged, gradients reach the student but not the target, the target
changes only by EMA, checkpoint loading uses a strict state match, and the new tactile
encoder remains frozen when fusion is trained. Those tests used isolated
synthetic inputs and wrote no research checkpoint.

Actual training monitors held-out masked error with real, zeroed and shuffled
contexts, cross-sample feature variation, and pooled effective rank. A hard
near-zero-variation check stops downstream training for complete collapse.
Passing that numerical check does not establish a rich or useful representation.
Teacher targets move during EMA training, so a falling JEPA loss alone does not
prove improved downstream performance.

The CEM and online stages run all three tasks using only actor tactile and robot
observations plus the configured task priors. No object poses/hinge angles are
fed to the learned controller. Source collection teachers did use object poses;
that data provenance remains unchanged. Online updates train the predictor only,
with the representation fixed. A single short run per task is an integration
pilot, not a statistical success-rate benchmark or evidence of mastery.

The corpus is small and includes support-surface contact and many failed
manipulations. Matched non-JEPA pretraining baselines, more independent contact
trajectories, stronger task-progress coverage and multiple evaluation seeds are
still required to establish the benefit of JEPA for manipulation.
