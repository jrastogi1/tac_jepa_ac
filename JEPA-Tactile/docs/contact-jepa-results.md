# Contact-JEPA generalization results

Fixed final checkpoints; three declared training seeds, 6 arms. All entries are development results on reused validation grasps. Locked test examples were excluded from fitting, normalization, evaluation and selection.

Completed policy fits: 18/18. Completed physical arm/condition evaluations: 90/90.

## Continuous physical success

| Arm | Seeds | Clean | Gain 1.4 | Dead middle finger | Delay 2 | Noise 0.02 | Shift mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| terminal | 3 | 3.6% | 3.1% | 3.3% | 2.5% | 3.1% | 3.0% |
| contact | 3 | 3.9% | 3.3% | 4.4% | 3.3% | 2.2% | 3.3% |
| invariant | 3 | 2.8% | 2.2% | 2.2% | 1.9% | 2.5% | 2.2% |
| shuffled | 3 | 3.6% | 3.1% | 1.9% | 4.2% | 3.9% | 3.3% |
| mae | 3 | 3.1% | 3.3% | 2.8% | 4.2% | 3.3% | 3.4% |
| random | 3 | 3.6% | 5.0% | 9.2% | 3.3% | 4.2% | 5.4% |

## Paired physical contrasts

Percentage-point differences in mean success across the four sensor shifts. Intervals resample training seeds and grasp clusters independently (10,000 crossed bootstrap draws); only three seeds and ten reused grasps limit interpretation.

| Contrast | Seeds | Difference pp | Bootstrap 95% interval pp |
|---|---:|---:|---:|
| terminal − mae | 3 | -0.42 | [-3.33, +2.08] |
| terminal − random | 3 | -2.43 | [-6.67, +1.04] |
| contact − terminal | 3 | +0.35 | [-1.74, +2.71] |
| contact − mae | 3 | -0.07 | [-2.71, +2.50] |
| contact − random | 3 | -2.08 | [-6.18, +1.18] |
| invariant − terminal | 3 | -0.76 | [-3.40, +1.67] |
| invariant − mae | 3 | -1.18 | [-3.75, +0.49] |
| invariant − random | 3 | -3.19 | [-6.25, -0.97] |
| invariant − shuffled | 3 | -1.04 | [-3.54, +0.49] |

## Off-policy imitation diagnostics

Mean action MSE under teacher-history prefixes. This is not continuous control success.

| Arm | Seeds | Clean MSE | Mean sensor-shift MSE |
|---|---:|---:|---:|
| terminal | 3 | 0.05830 | 0.05874 |
| contact | 3 | 0.05839 | 0.05909 |
| invariant | 3 | 0.05957 | 0.05968 |
| shuffled | 3 | 0.05976 | 0.05988 |
| mae | 3 | 0.05955 | 0.05964 |
| random | 3 | 0.05855 | 0.05939 |

## Predictor diagnostics

Final five-step diagnostics averaged over seeds, within each model’s own target space. Ratios across latent and raw target spaces are not a ranking of representation quality.

| Arm | Prediction / persistence | Shuffled / correct action error | Latent effective rank |
|---|---:|---:|---:|
| terminal | 0.828 | 1.220 | 5.95 |
| contact | 0.835 | 1.251 | 6.09 |
| invariant | 0.870 | 1.270 | 4.92 |
| shuffled | 0.920 | 1.001 | 4.89 |
| mae | 0.718 | 1.348 | 4.73 |

All arms share encoder and policy architecture/budgets. The predictive-reconstruction control additionally trains a 32→128→48 raw-signal decoder; JEPA has no such decoder loss. The allocated parameter inventory in run metadata includes this module in every arm, but its gradients are active only for reconstruction. Random features receive zero effective pretraining updates.


## Solver variation and deployment-input audit

Seed 1: clean reference 0.8%, repeat 0.8%; maximum action reconstruction error from permitted inputs 3e-07.
Seed 2: clean reference 7.5%, repeat 5.8%; maximum action reconstruction error from permitted inputs 3.3e-07.
Seed 3: clean reference 2.5%, repeat 2.5%; maximum action reconstruction error from permitted inputs 3e-07.

## Interpretation

The candidate deployment policy uses a JEPA encoder and only tactile histories, self-issued commands, and the requested goal. Privileged teacher labels are training-only and common to every arm. Random and predictive-reconstruction arms are research controls.

Low imitation error or latent loss alone cannot establish JEPA superiority. A sensor-shift advantage would apply to these measured conditions; novel-object, friction, cross-task and real-robot generalization remain untested. There is no evidence of universal JEPA superiority from this cycle.
