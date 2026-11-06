# Physical evaluation of the 3,000-update multi-step encoders

Only the summed and averaged **3,000-update** multi-step checkpoints are evaluated. The comparator is the previous action-conditioned one-step JEPA. All three use the same three training seeds, 20,000 transitions, frozen encoders, identical 2,500-update dynamics training, and the unchanged unsupervised tactile-goal CEM planner (64 candidates, 3 iterations, 8 elites, one-step planning). The previous one-step dynamics checkpoints are reused and reevaluated alongside the new models.

## Physical outcomes

Values are mean ± SD across three seeds. Ranking uses 32 common actions at each of six held-out grasp states; control uses 50 matched episodes per model (450 total).

| Model | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drop rate ↓ |
|---|---:|---:|---:|---:|---:|
| Previous action JEPA k=1 | 0.291 ± 0.056 | 3.052 ± 0.753 | 9.333 ± 6.110% | 15.176 ± 1.079 | 0.000 ± 0.000% |
| Multi-step summed, 3000 | 0.231 ± 0.079 | 3.900 ± 0.585 | 8.667 ± 13.317% | 23.321 ± 5.859 | 0.000 ± 0.000% |
| Multi-step averaged, 3000 | 0.229 ± 0.110 | 3.609 ± 0.365 | 4.000 ± 6.928% | 25.686 ± 1.842 | 0.667 ± 1.155% |

## Paired physical differences

Differences are newer minus comparator; brackets are paired 95% bootstrap intervals. Negative regret/error and positive correlation/success are favorable.

| Comparison | Spearman | Regret ° | Success pp | Final error ° | Drops pp |
|---|---:|---:|---:|---:|---:|
| sum-3000 minus action-k1 | -0.060 [-0.142, -0.003] | +0.849 [-0.407, +2.294] | -0.667 [-18.750, +17.647] | +8.145 [+1.401, +17.112] | +0.000 [+0.000, +0.000] |
| mean-3000 minus action-k1 | -0.062 [-0.204, +0.086] | +0.557 [-0.958, +2.320] | -5.333 [-20.000, +6.413] | +10.510 [+0.473, +22.689] | +0.667 [+0.000, +3.774] |
| mean-3000 minus sum-3000 | -0.002 [-0.113, +0.121] | -0.291 [-1.369, +0.555] | -4.667 [-20.408, +4.082] | +2.365 [-5.634, +16.332] | +0.667 [+0.000, +3.774] |

## Stronger history-shift and action tests

The history-shift baseline drops the oldest k frames from the current history and appends k repeats of the most recent observed force frame. It is encoded by the same target encoder as the true future history. Ordinary persistence encodes the unchanged current history. Both are causal and use no future force frames. The predictor receives the unmasked online context at evaluation; training still used masked histories.

All models use the same 3,680 held-out test contexts with all three horizons available. Action shuffling is a fixed example derangement of complete action sequences, preserving prefix order; no model is retrained for this intervention.

| Pretraining predictor | k | Prediction / persistence ↓ | Prediction / history shift ↓ | Shuffled / correct MSE ↑ |
|---|---:|---:|---:|---:|
| Previous action JEPA k=1 | 1 | 1.222 ± 0.109 | 2.470 ± 0.170 | 1.428 ± 0.030 |
| Multi-step summed, 3000 | 1 | 1.200 ± 0.039 | 2.027 ± 0.042 | 1.910 ± 0.028 |
| Multi-step summed, 3000 | 3 | 0.580 ± 0.032 | 0.965 ± 0.017 | 2.441 ± 0.079 |
| Multi-step summed, 3000 | 5 | 0.503 ± 0.026 | 0.778 ± 0.022 | 2.060 ± 0.097 |
| Multi-step averaged, 3000 | 1 | 1.210 ± 0.042 | 2.361 ± 0.068 | 1.692 ± 0.037 |
| Multi-step averaged, 3000 | 3 | 0.503 ± 0.015 | 1.040 ± 0.009 | 2.105 ± 0.079 |
| Multi-step averaged, 3000 | 5 | 0.439 ± 0.006 | 0.796 ± 0.009 | 1.933 ± 0.054 |

Ratios below one beat the baseline. Shuffled/correct above one means correctly aligned actions improve prediction. Both must be checked: action sensitivity alone does not establish superiority to a history-overlap baseline.

### Paired within-model diagnostic intervals

Positive baseline-minus-correct MSE favors prediction. Positive shuffled-minus-correct MSE indicates benefit from aligned actions. Raw MSE units are specific to each encoder.

| Predictor | k | Persistence minus prediction MSE | History shift minus prediction MSE | Shuffled minus correct MSE |
|---|---:|---:|---:|---:|
| Previous action JEPA k=1 | 1 | -0.01104 [-0.02448, +0.00368] | -0.03692 [-0.05382, -0.02392] | +0.02663 [+0.01407, +0.03840] |
| Multi-step summed, 3000 | 1 | -0.01032 [-0.02517, +0.00599] | -0.03135 [-0.04465, -0.02044] | +0.05633 [+0.02780, +0.08258] |
| Multi-step summed, 3000 | 3 | +0.10290 [+0.02452, +0.19250] | +0.00525 [-0.03266, +0.05129] | +0.20421 [+0.10619, +0.29696] |
| Multi-step summed, 3000 | 5 | +0.21180 [+0.07753, +0.35837] | +0.06136 [+0.00143, +0.13554] | +0.22635 [+0.12380, +0.32453] |
| Multi-step averaged, 3000 | 1 | -0.01445 [-0.03314, +0.00625] | -0.04809 [-0.06502, -0.03462] | +0.05772 [+0.02983, +0.08384] |
| Multi-step averaged, 3000 | 3 | +0.16143 [+0.05573, +0.27836] | -0.00633 [-0.03891, +0.03319] | +0.18021 [+0.09728, +0.25906] |
| Multi-step averaged, 3000 | 5 | +0.30064 [+0.13147, +0.47943] | +0.06043 [+0.00423, +0.13108] | +0.21939 [+0.12330, +0.31142] |

### Frozen-encoder downstream dynamics diagnostics

These use the frozen online encoder and training-set latent normalization, rather than the EMA pretraining target space.

| Model | Prediction / persistence ↓ | Prediction / history shift ↓ | Shuffled / correct MSE ↑ |
|---|---:|---:|---:|
| Previous action JEPA k=1 | 0.678 ± 0.041 | 1.384 ± 0.093 | 1.420 ± 0.235 |
| Multi-step summed, 3000 | 0.776 ± 0.080 | 1.316 ± 0.132 | 1.364 ± 0.288 |
| Multi-step averaged, 3000 | 0.669 ± 0.018 | 1.312 ± 0.048 | 1.267 ± 0.254 |

## Interpretation

- sum-3000 minus action-k1: lower correlation, regret difference uncertain, success difference uncertain.
- mean-3000 minus action-k1: correlation difference uncertain, regret difference uncertain, success difference uncertain.
- mean-3000 minus sum-3000: correlation difference uncertain, regret difference uncertain, success difference uncertain.
- Multi-step summed, 3000: prediction beats history-shift persistence with positive paired intervals at horizons 5; correct actions beat shuffled actions at horizons 1, 3, 5.
- Multi-step averaged, 3000: prediction beats history-shift persistence with positive paired intervals at horizons 5; correct actions beat shuffled actions at horizons 1, 3, 5.

These conclusions use physical ranking and success measurements, with latent diagnostics as supporting evidence. A lower prediction loss or higher effective rank does not by itself establish better control.

## Validation and uncertainty

All six new downstream models preserve every source encoder tensor exactly. Original checkpoint hashes, dataset hash, simulator, planner, goal objective, scoring and observation definitions were checked. The causal baseline validation checks observed-frame overlap against actual future windows for every eligible test context.

10,000 paired crossed bootstrap draws over training seeds and grasp clusters. The same sampled grasp clusters are used across all sampled seeds; repeated episodes are kept within their original grasp cluster. Exploratory intervals, no multiple-comparison correction.

Physical replay cost SD: 0.151 degrees on average. Between-model control initial-state p95 angular difference: 1.411 degrees.

- Three seeds and six independent physical grasp states limit precision.
- PhysX caches are not restored bitwise; replay variation is measured.
- The one-step comparator retains its previous pretraining budget; only the two multi-step models use 3,000 updates. No multi-step 1,500-update checkpoints were evaluated.
- Raw latent MSEs span learned coordinate systems; physical outcomes and within-model persistence/action ratios take priority.

![Physical results](multistep-physical-figures/physical-comparison.png)

![History-shift and action diagnostics](multistep-physical-figures/history-shift-action-diagnostics.png)
