# Multi-step JEPA normalization and longer training

Two arms, each with the existing three seeds (1, 2, 3):

- **mean-fresh:** start from the original matched initialization, optimize `(L1 + L3 + L5) / 3 + variance + 0.01 * covariance` for 3,000 updates.
- **sum-continued:** continue each original 1,500-update `jepa_action_multi` encoder, predictor and EMA teacher to 3,000 total updates, retaining `L1 + L3 + L5 + variance + 0.01 * covariance`.

The existing architecture, 32D latent, AdamW learning rate 3e-4, batch size 256, gradient clipping at 5, EMA rate 0.01, mask sampling, training dataset, episode-safe index and normalization are unchanged. All context histories remain causal. Each per-horizon MSE averages over valid examples; the averaged objective divides by the fixed number of horizons (3), including minibatches with missing terminal targets. The variance/covariance regularizers are **not** divided by three.

The original checkpoints omitted optimizer and RNG states. The continuation reconstructs these by replaying the original first 1,500 updates, then **requires exact equality of every saved model, predictor and teacher tensor**. After verification, it explicitly loads the original saved tensors and continues with the recovered AdamW and RNG states. A mismatch aborts the run. This avoids resetting AdamW or treating an independent restart as continuation. The replay also supplies retrospective diagnostics for the original first 1,500 updates. Historical original files remain untouched. New checkpoints save all training states.

Logging includes initial diagnostics, update 1, every 100 completed updates, the 1,500-update continuation boundary and update 3,000. Diagnostics use the same fixed subset of 2,048 validation contexts with all horizons valid; this consumes no training RNG and performs no gradient updates. Their row-index hash is saved. Teacher statistics use unmasked future targets, separately at k=1,3,5:

- EMA latent variance = mean of the 32 per-dimension unbiased sample variances (minimum dimension variance also saved).
- EMA effective rank = exponential entropy of normalized covariance eigenvalues.
- Prediction/persistence ratio = `MSE(P(E(Ht), action prefix, k), E_EMA(Ht+k)) / MSE(E_EMA(Ht), E_EMA(Ht+k))`.

Thus both prediction and persistence share the same target and teacher coordinate space. Validation context is unmasked; the training objective continues to use masked context. Raw numerator and denominator are logged with the ratio. Training logs separate total objective, the sum/mean predictor term, all three raw horizon MSEs, variance penalty, raw covariance penalty and its 0.01-weighted contribution.

Tests in `scripts/validate_multistep_jepa_3000.py` verify exact horizon averaging, predictor gradient scaling, exact legacy state reconstruction, agreement with uninterrupted training and finite diagnostic values. `scripts/validate_action_temporal_jepa.py` covers causality, temporal alignment, EMA, teacher stop-gradient and existing training integration.

Launch with `sbatch --array=1-3 scripts/train_multistep_jepa_3000.sbatch`. Outputs are isolated under `runs/action-temporal-jepa-3000-v1`; plotting uses `scripts/plot_multistep_jepa_3000.py`. These are encoder pretraining experiments only. Physical action ranking/control improvements cannot be inferred from these curves.
