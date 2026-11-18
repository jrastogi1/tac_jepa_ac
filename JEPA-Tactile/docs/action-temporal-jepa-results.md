# Action-conditioned temporal JEPA ablation

**Completed:** nine new models, nine reused baselines, three seeds, 50 CEM episodes per model.

All encoders retain the existing architecture and 32D output. Physics, observations, goals, physical scoring, normalization, downstream dynamics, and CEM budgets are unchanged.

## Physical results

Values are means across training seeds; seed SD and paired intervals are in the JSON report.

| Variant | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drops ↓ | Contact retention accuracy |
|---|---:|---:|---:|---:|---:|---:|
| A: Existing JEPA | 0.166 | 3.86 | 2.0% | 20.48 | 0.0% | 68.8% |
| B: Action JEPA k=1 | 0.291 | 3.05 | 6.7% | 16.57 | 0.0% | 69.3% |
| C: Action JEPA k=1,3,5 | 0.180 | 4.08 | 4.7% | 19.11 | 0.0% | 71.5% |
| D: Pretrain actions shuffled | 0.164 | 3.92 | 4.0% | 22.48 | 0.0% | 67.2% |
| MAE | 0.180 | 3.29 | 8.7% | 21.86 | 1.3% | 67.4% |
| Random encoder | 0.287 | 2.80 | 0.7% | 30.14 | 1.3% | 71.0% |

## Paired effects

Differences are newer minus comparator, with hierarchical 95% bootstrap intervals over matched training seeds and grasp clusters. Negative regret/error/drop differences and positive Spearman/success differences are favorable.

| Comparison | Spearman difference [95% interval] | Regret difference ° [95% interval] | Success difference pp [95% interval] |
|---|---:|---:|---:|
| jepa_action_k1 minus jepa | +0.126 [+0.009, +0.238] | -0.812 [-1.877, +0.013] | +4.667 [-0.680, +12.769] |
| jepa_action_multi minus jepa_action_k1 | -0.112 [-0.245, +0.042] | +1.026 [-0.611, +2.648] | -2.000 [-14.081, +12.794] |
| jepa_action_multi minus jepa | +0.014 [-0.162, +0.235] | +0.214 [-1.794, +1.921] | +2.667 [-8.000, +15.194] |
| jepa_pretrain_shuffled minus jepa_action_multi | -0.016 [-0.045, +0.014] | -0.163 [-0.902, +0.480] | -0.667 [-5.295, +3.483] |
| jepa_action_multi minus mae | +0.000 [-0.154, +0.198] | +0.788 [-0.444, +1.975] | -4.000 [-19.084, +6.250] |
| jepa_action_multi minus random | -0.107 [-0.273, +0.053] | +1.279 [+0.091, +2.445] | +4.000 [-0.667, +14.748] |

## Prediction and collapse diagnostics

These are measured on held-out force/action data without orientation labels. Lower latent loss alone does not imply better physical prediction.

| Variant | Latent std | Effective rank | Dynamics MSE / persistence | Dynamics action sensitivity RMS | Test contact accuracy |
|---|---:|---:|---:|---:|---:|
| A: Existing JEPA | 0.989 | 8.32 | 0.756 | 0.0400 | 92.0% |
| B: Action JEPA k=1 | 0.989 | 8.41 | 0.686 | 0.0754 | 92.3% |
| C: Action JEPA k=1,3,5 | 1.000 | 7.86 | 0.758 | 0.0531 | 91.6% |
| D: Pretrain actions shuffled | 1.003 | 7.74 | 0.843 | 0.0460 | 91.8% |
| MAE | 0.853 | 4.57 | 0.552 | 0.0360 | 90.5% |
| Random encoder | 0.084 | 8.63 | 0.594 | 0.0687 | 92.1% |

## Pretraining predictor action use

Means on fixed held-out validation windows. RMS is the prediction change when actions are replaced by zeros, in raw latent units. These are within-model diagnostics; A has no action input and its original predictor/EMA weights were not saved.

| Variant | Horizon | Prediction MSE | Zero-action MSE | Shuffled-action MSE | Action sensitivity RMS | Target examples / training run |
|---|---:|---:|---:|---:|---:|---:|
| B: Action JEPA k=1 | 1 | 0.0588 | 0.0659 | 0.0784 | 0.1150 | 384,000 |
| C: Action JEPA k=1,3,5 | 1 | 0.0670 | 0.0794 | 0.1183 | 0.1663 | 384,000 |
| C: Action JEPA k=1,3,5 | 3 | 0.1531 | 0.1889 | 0.2987 | 0.2912 | 368,673 |
| C: Action JEPA k=1,3,5 | 5 | 0.2153 | 0.2643 | 0.3864 | 0.3082 | 353,252 |
| D: Pretrain actions shuffled | 1 | 0.0719 | 0.0720 | 0.0720 | 0.0043 | 384,000 |
| D: Pretrain actions shuffled | 3 | 0.1744 | 0.1747 | 0.1746 | 0.0057 | 368,673 |
| D: Pretrain actions shuffled | 5 | 0.2577 | 0.2580 | 0.2578 | 0.0062 | 353,252 |

## Paired orientation and drop effects

| Comparison | Final orientation-error difference ° [95% interval] | Drop-rate difference pp [95% interval] |
|---|---:|---:|
| jepa_action_k1 minus jepa | -3.910 [-6.892, -1.044] | +0.000 [+0.000, +0.000] |
| jepa_action_multi minus jepa_action_k1 | +2.534 [-0.949, +6.555] | +0.000 [+0.000, +0.000] |
| jepa_action_multi minus jepa | -1.375 [-5.258, +2.800] | +0.000 [+0.000, +0.000] |
| jepa_pretrain_shuffled minus jepa_action_multi | +3.369 [-0.516, +9.474] | +0.000 [+0.000, +0.000] |
| jepa_action_multi minus mae | -2.754 [-13.047, +6.161] | -1.333 [-5.229, +0.000] |
| jepa_action_multi minus random | -11.031 [-21.027, -2.466] | -1.333 [-3.307, +0.000] |

## Parameters and training time

All final models have 82,464 encoder and 83,745 dynamics/contact-head parameters. Every JEPA variant also uses 82,464 frozen EMA-teacher parameters during pretraining; the teacher and pretraining predictor are not used by CEM. Times include data/setup overhead; the original baseline timings come from its original runs.

| Variant | Pretraining predictor/decoder parameters | Pretraining trainable parameters | Pretraining seconds | Total learning seconds |
|---|---:|---:|---:|---:|
| A: Existing JEPA | 8,352 | 90,816 | 12.8 | 18.4 |
| B: Action JEPA k=1 | 17,168 | 99,632 | 19.2 | 32.1 |
| C: Action JEPA k=1,3,5 | 17,168 | 99,632 | 22.3 | 35.0 |
| D: Pretrain actions shuffled | 17,168 | 99,632 | 23.2 | 35.6 |
| MAE | 66,144 | 148,608 | 10.9 | 16.6 |
| Random encoder | 0 | 0 | 1.1 | 12.7 |

## Interpretation

- Action conditioning (B versus A): higher action-ranking correlation supported; regret improvement uncertain; lower final orientation error supported; success improvement uncertain.
- Longer horizons (C versus B): no clear correlation improvement; regret improvement uncertain; final-error improvement uncertain; success improvement uncertain.
- Combined change (C versus A): no clear correlation improvement; regret improvement uncertain; final-error improvement uncertain; success improvement uncertain.

The central hypothesis is judged by the physical ranking, regret, and control results above. Action sensitivity or reduced normalized latent loss does not establish a manipulation improvement.

![Physical comparison](action-temporal-jepa-figures/physical-comparison.png)

## Limits

- Only three training seeds and six independent held-out grasps; 50 controller episodes per model repeat those grasps.
- Snapshot resets do not restore PhysX caches bitwise; measured replay variation is included in the physical benchmark.
- Latent MSEs span different learned coordinate systems; normalization/persistence ratios remain diagnostics, not evidence of physical superiority.
- The original A pretraining predictor/EMA states were not saved, so its pretraining action-sensitivity loss cannot be reconstructed from the reused checkpoint. Downstream prediction diagnostics are measured for every system.
- The sum over three horizons adds target evaluations per update; target counts, predictor parameters, and training times are reported.
- No multiplicity correction; bootstrap intervals are exploratory.
