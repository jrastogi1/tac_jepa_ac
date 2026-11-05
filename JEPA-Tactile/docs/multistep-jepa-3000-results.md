# Multi-step JEPA: 3,000-update training

Three matched seeds (1, 2, 3), original 20,000-transition training split, batch 256, AdamW 3e-4, unchanged encoder, masking, EMA and regularization. Only the fresh arm uses (L1+L3+L5)/3. The original arm keeps the summed prediction objective and continues the saved 1,500-update weights.

The legacy checkpoints lacked optimizer/RNG state. Deterministic replay reconstructed these states and matched every saved model, predictor and teacher tensor exactly for all three seeds before continuation. Diagnostics for the first 1,500 updates are from that verified replay; original checkpoint files were preserved. New checkpoints include AdamW and RNG states.

Held-out diagnostics use the same fixed 2,048 validation contexts for every seed and arm, with all three horizons available. Persistence uses the current EMA history embedding and future EMA target; the predictor receives the unmasked online context at validation. EMA variance is mean per-dimension sample variance; effective rank is the exponential entropy of normalized covariance eigenvalues. Training losses use masked minibatches and are logged separately from validation diagnostics.

| Arm | Horizon | Prediction / persistence MSE | EMA target variance | EMA effective rank |
|---|---:|---:|---:|---:|
| Original summed loss, continued | 1 | 1.723 ± 0.120 | 1.093 ± 0.025 | 9.446 ± 0.303 |
| Original summed loss, continued | 3 | 0.842 ± 0.025 | 1.091 ± 0.028 | 9.564 ± 0.288 |
| Original summed loss, continued | 5 | 0.683 ± 0.020 | 1.085 ± 0.030 | 9.596 ± 0.260 |
| Averaged loss, fresh | 1 | 1.595 ± 0.051 | 1.068 ± 0.031 | 10.728 ± 0.083 |
| Averaged loss, fresh | 3 | 0.722 ± 0.040 | 1.067 ± 0.033 | 10.820 ± 0.070 |
| Averaged loss, fresh | 5 | 0.624 ± 0.026 | 1.061 ± 0.034 | 10.842 ± 0.046 |

Values are mean ± sample SD across training seeds. No physical control evaluation was run for these new checkpoints. Lower training loss alone does not establish better action selection or control.

Plots: [training losses](multistep-jepa-3000-figures/training-losses.png), [EMA diagnostics](multistep-jepa-3000-figures/ema-latent-diagnostics.png), [persistence ratios](multistep-jepa-3000-figures/prediction-persistence-ratios.png), [per-horizon losses](multistep-jepa-3000-figures/horizon-prediction-losses.png). PDF exports and CSV source data are in the same directory.
