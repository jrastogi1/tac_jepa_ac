# Action-conditioned temporal JEPA ablation

This experiment changes representation pretraining only. It uses the same 20,000 training transitions, 4,000 validation transitions, and 4,000 test transitions; 10 × 16 × 3 force histories; the existing encoder architecture and 32D output; and the existing normalization. A, MAE, and random-encoder checkpoints are linked read-only. Nine new models cover B/C/D × seeds 1/2/3. All eighteen systems are physically re-evaluated together.

## Objectives and alignment

A is the existing masked current-history → next-history EMA-latent objective, without actions. B predicts the next latent given the current latent, one action, and horizon. C predicts horizons 1/3/5; D has C's architecture and objective but shuffles complete action prefixes across valid examples during pretraining. **D's downstream dynamics always receives correct actions.** It is distinct from the older downstream shuffled-action baseline.

The predictor encodes four-dimensional action prefixes with a 32-unit GRU, embeds the horizon in eight dimensions, and maps `[context latent, action encoding, horizon embedding]` through an MLP to 32 dimensions. The context encoder is unchanged. The EMA teacher is frozen to gradients and updated once per optimizer step with rate 0.01.

Loss is the **sum** of per-horizon latent MSEs plus the unchanged variance/covariance regularizer. Each available horizon's MSE averages its valid examples. Variance/covariance is applied once to the current context latent. All variants sample the same current histories; unavailable long-horizon targets are masked. Late episode contexts still contribute k=1, so B/C/D do not differ in current-history sampling.

The existing NPZ was shuffled and did not store timesteps. `build_reorientation_temporal_index.py` reconstructs chronology from the **public seeded action recipe, tactile-history continuity, actions, episode IDs and split labels**. It does not read object orientation, object state, or joint positions. Ambiguous observable histories are rejected rather than guessed. All 560 existing episodes have unique observable alignments. For training, k=1/3/5 provide 20,000/19,200/18,400 valid contexts. Each prefix and target is checked to remain in one episode. Future tactile frames enter only the stop-gradient teacher, never the context encoder or action predictor.

## Matched training and evaluation

Pretraining: 1,500 updates, batch 256, AdamW 3e-4, 50% masking at each history-frame/link with all three force channels masked together. B/C/D share initial encoder/predictor weights, first minibatches, and dedicated mask RNG streams per seed. D uses a separate shuffle RNG so shuffling cannot change its context-mask sequence. Normalization buffers are copied exactly from the corresponding A checkpoint.

Every new encoder is then frozen and passed to the existing dynamics trainer: 2,500 updates with the original architecture, optimizer, sampling seeds and validation selection. Encoder hashes before/after dynamics must match. Final models contain the same 82,464 encoder and 83,745 dynamics/contact-head parameters. The pretraining action predictor has 17,168 parameters; A's predictor has 8,352. Its extra capacity and the additional horizon-target evaluations are explicitly reported with training time.

The existing physical evaluation scripts are reused without modifying simulation, reward, observation space, goals, or physical success criteria. CEM remains 64 candidates, 3 iterations, 8 elites, one step. The controller receives current force history and a tactile goal reference. **No supervised goal-cost head is loaded.** Source hashes and reused-checkpoint hashes are checked after evaluation.

Counterfactual ranking uses 32 common actions per held-out grasp and three physical replay measurements. Closed-loop control uses 50 matched episodes per model, across three training seeds and six independent held-out grasps. Fresh matched evaluations are used for A/MAE/random too, so small differences from earlier reports can occur due to PhysX contact-cache variation. The original checkpoints remain unchanged.

Prediction/collapse diagnostics use held-out force/action data. We report latent variance, effective rank, downstream action sensitivity, MSE relative to persistence, and contact-retention accuracy. New pretraining predictors also receive zero-action and shuffled-action interventions. A's original predictor/EMA states were not serialized, so its pretraining validation MSE is unavailable; its frozen encoder and downstream dynamics are evaluated normally. Different latent coordinate systems make latent-loss comparisons secondary to physical outcomes.

Uncertainty is paired, hierarchical bootstrap over training seeds and matched grasp clusters. Fifty repeated controller episodes are not treated as fifty independent initial grasps. Intervals are exploratory and not corrected for multiple comparisons.

## Validation and reproduction

```bash
.venv/bin/python scripts/build_reorientation_temporal_index.py --output data/NEW-temporal-index
.venv/bin/python scripts/validate_action_temporal_jepa.py
.venv/bin/python scripts/prepare_action_temporal_experiment.py --output runs/NEW-action-temporal --index data/NEW-temporal-index/index.npz
ACTION_TEMPORAL_RUN=runs/NEW-action-temporal ACTION_TEMPORAL_INDEX=data/NEW-temporal-index/index.npz \
  sbatch --array=1-3%3 scripts/train_action_temporal_jepa.sbatch
```

After training finishes, run ranking, then control with fresh output paths:

```bash
sbatch scripts/reorientation_evaluate.sbatch rank --models runs/NEW-action-temporal/models \
  --references data/reorientation-goals-v1 --dataset data/reorientation-shared-v1/transitions.npz --output runs/NEW-action-temporal/ranking
# Wait for ranking to finish before control.
sbatch scripts/reorientation_evaluate.sbatch control --models runs/NEW-action-temporal/models \
  --references data/reorientation-goals-v1 --dataset data/reorientation-shared-v1/transitions.npz --output runs/NEW-action-temporal/control --episodes 50
MPLCONFIGDIR=/tmp/action-temporal-report .venv/bin/python scripts/summarize_action_temporal_jepa.py --experiment runs/NEW-action-temporal
```

Validation exercises chronological alignment (including repeated/zero histories), action-prefix order, terminal masking, explicit loss equivalence, gradients into encoder/actions/predictor, absence of gradients into future targets/teacher, exact EMA update, valid-donor action shuffling, and a three-update pretraining → frozen dynamics smoke run. The smoke run is validation, not an experimental result.

See [the measured results](action-temporal-jepa-results.md). No JEPA improvement is inferred solely from latent loss, action sensitivity, or nonzero variance.
