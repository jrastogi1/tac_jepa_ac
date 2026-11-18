# Controlled tactile reorientation results

Completion audit: **complete**; 72/72 models.

20,000 shared training transitions, 4,000 validation, and 4,000 test transitions. Every system uses the same task, data, dynamics architecture, and planning budget. AE/MAE/JEPA/random encoders share one 32D architecture.

## ranking

| System | Ranking Spearman | Regret (degrees) | Retention accuracy |
|---|---:|---:|---:|
| Raw tactile | 0.182 | 3.74 | 65.3% |
| Random encoder | 0.287 | 2.80 | 71.0% |
| AE | 0.170 | 4.01 | 68.2% |
| MAE | 0.180 | 3.29 | 67.4% |
| JEPA | 0.166 | 3.86 | 68.8% |
| JEPA shuffled | -0.220 | 4.78 | 65.3% |

## control

| System | Success | Final error (degrees) | Drop rate |
|---|---:|---:|---:|
| Raw tactile | 0.0% | 36.66 | 2.0% |
| Random encoder | 2.0% | 32.61 | 2.0% |
| AE | 0.0% | 31.68 | 0.0% |
| MAE | 4.7% | 22.76 | 1.3% |
| JEPA | 0.7% | 20.93 | 0.0% |
| JEPA shuffled | 0.0% | 41.49 | 2.0% |

## control-supervised-goal

| System | Success | Final error (degrees) | Drop rate |
|---|---:|---:|---:|
| Raw tactile | 2.7% | 33.48 | 0.0% |
| Random encoder | 2.0% | 29.78 | 4.7% |
| AE | 2.7% | 32.89 | 4.0% |
| MAE | 4.7% | 19.68 | 0.0% |
| JEPA | 0.7% | 19.18 | 0.0% |
| JEPA shuffled | 0.7% | 41.55 | 1.3% |

For context, holding still has 4.09° regret and random action selection 4.07°. Always predicting retained contact gives 67.7% accuracy.

## Physical feasibility diagnostics

The offline reference action uses grasp identity and is not a learned tactile-only baseline.

- zero: 0.0% success, 0.0% physical drops.
- offline-reference-action: 92.0% success, 0.0% physical drops.

## Interpretation

At 20k transitions, JEPA achieved 0.7% success and MAE 4.7%. Learned control remains unreliable on this setup; these results do not establish a JEPA advantage.

JEPA has a positive paired 95% bootstrap interval against: none of the matched baselines. This does not establish broad transfer beyond these tested conditions.

## Figures

![Success versus data](reorientation-figures/success-vs-data.png)

![Action-ranking regret](reorientation-figures/regret-vs-data.png)

![Generalization](reorientation-figures/generalization.png)

## Limits

- Coarse 16-link resultant force observations, not calibrated Xela taxels.
- Six independent nominal test grasps with repeated planner seeds; only three training seeds.
- Counterfactual replay noise is measured; PhysX caches are not restored bitwise. Initial-pose replay differences reach about 3 degrees at the 95th percentile in the friction condition.
- Size and friction tests require their own valid tactile goals, with only four and three common held-out grasps.
- Learning budgets exclude shared stable-reset and tactile-goal-reference calibration.
- Smaller data budgets select whole episodes; each selected 50-step episode additionally supplies ten real warmup force frames.
- Primary control is unsupervised tactile-goal matching; supervised goal-cost results are a separate ablation.
