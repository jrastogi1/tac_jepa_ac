# Contact-JEPA generalization cycle, 2026-11-17

This cycle tests a hypothesis, not a predetermined JEPA superiority claim.
Existing runs and dirty source files are preserved. Outputs are isolated under
`runs/contact-jepa-v1/`; source and data hashes are saved in every experiment.

## Motivation and formulation

The existing encoder/memory predictors barely beat persistence, and continued
JEPA auxiliary learning lost to its matched no-auxiliary control. Simply adding
more auxiliary steps is therefore not the proposed intervention.

Tactile-JEPA (2026-09-21, https://arxiv.org/abs/2609.24385) motivates mixed local
and global sensor masking and frozen-encoder evaluation. LingBot-Touch
(2026-11-09, https://arxiv.org/abs/2611.12806) motivates sensor-transfer evaluation.
V-JEPA 2 (https://arxiv.org/abs/2506.09985) motivates action-conditioned latent
prediction. These papers do not establish superiority for this simulator.

Keep the existing 480-input/32-latent encoder and goal-independent recurrent
policy. Predict endpoint-only EMA embeddings at physical horizons 1/3/5 with
a residual relative to the current endpoint; avoid overlapping-history targets.
The new contact mask mixes a whole finger and eight globally sampled links,
revealing the strongest active link if otherwise all contact would be hidden.
An invariant arm additionally augments raw per-link sensor gain in [0.8,1.2]
and adds small sensor noise, and matches an augmented present embedding to the
clean EMA present embedding (weight 0.25). This is a local formulation inspired
by the papers, not a reproduction of their token architectures.

The simulator observes 16 link-level normal contact resultants in world XYZ;
it has neither tangential forces nor a spatial pressure map. Sensor gain
augmentation is a calibration hypothesis; physical force magnitude is not
assumed irrelevant. No pose enters pretraining.

## Matched experiment declared before results

Six arms, seeds 1/2/3, 750 pretraining steps (batch 256) and 750 identical
behavior-cloning steps (batch 32), fixed final checkpoints:

* `terminal`: existing endpoint-residual JEPA formulation, element masking.
* `contact`: replace only masking with contact-preserving sensor masking.
* `invariant`: contact masking plus gain/noise augmentation and consistency.
* `shuffled`: invariant formulation with independently shuffled action prefixes.
* `mae`: same contact mask/augmentation as invariant, raw future endpoint
  prediction instead of an EMA latent target, plus the same present consistency.
  This is a matched predictive reconstruction control, not a standard MAE.
* `random`: freeze the common randomly initialized encoder; same policy budget.

All trainable encoders receive identical initialization, data batches, optimizer,
anti-collapse term, and budget. Frozen feature normalization is fit using train
only. Recurrent policy/head initialization and imitation minibatches are common
within each seed. Encoders remain frozen throughout policy fitting; this isolates
representation transfer instead of extra task optimization. Random control has
no effective representation updates, and is reported as such. The candidate
deployment policy must use a JEPA arm; other arms are research controls.

Deployment inputs are tactile histories, previous self-issued commands, and an
explicit relative goal. No joint observation, vision, pose, object identity,
critic, predictor, or simulator state enters actor inference. Training-only
privileged teacher labels are used equally for all imitation policies and are
explicitly reported. This tests JEPA *representation* effects, not fully
self-supervised task learning.

## Outcomes and claim limits

Use the existing train/validation grasp split, never the locked test split.
Pretraining uses shared random-action trajectories; downstream labels use
original teacher paths. Primary development outcome: continuous physical
reorientation success across new sensor conditions on validation grasps, with
clean success also reported. Predeclare `clean`, gain 1.4, dead middle finger,
two-frame delay, and deterministic additive noise at 0.02 training force scale.
These are sensor-shift generalization tests, not novel-object or task transfer.
The initial index-finger condition was replaced before training: train-only
contact rates were 0.89% index versus 89.15% middle, making index dropout a weak
test. Pending job 8450480 was cancelled before any training artifacts existed.
Masked values are zero in standardized space for both masking formulations,
so the mask structure changes without changing the fill convention.
Secondary: imitation action error, endpoint prediction/persistence ratio,
shuffled/correct-action ratio, effective rank, per-goal success, drops, and
10-step contact hold. Compare per-grasp paired differences, across three seeds.
Do not compare raw latent losses across encoder spaces as a superiority metric.

No choice is made using held-out test outcomes. This first cycle cannot establish
cross-object, cross-task, real-robot, or universal JEPA superiority. Promote only
after matched physical evidence, then collect locked geometry/friction/task
splits with enough training support and repeat the matched comparison.
