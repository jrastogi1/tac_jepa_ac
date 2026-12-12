# AP-JEPA teacher improvement and qualification

**Full teacher failed qualification.** Orientation-only targets qualified.

The campaign ran a balanced position pilot, independent confidence calibration and a 64-episode audit of the original teacher. The integrated checkpoint was evaluated on 128 fresh offline episodes and 128 separate live episodes. Each bank included expert, exploratory, active-rotation and action-diverse interactions.

| Qualification metric | Offline | Live | Requirement |
|---|---:|---:|---:|
| Current position RMSE | 6.49 mm | 5.74 mm | ≤5 mm |
| Joint reset coverage | 100% | 100% | ≥90% |
| Joint current coverage | 94.0% | 90.9% | ≥90% |
| Orientation-only current coverage | 100% | 100% | ≥90% |
| Embedding preservation | Pass | Fail | Pass |

## Method

The existing visual pose encoder, calibrated two-view cube fit, causal fallback and reset orientation are frozen. The palm-relative position lane compares the original geometry, a balanced warm-started position head, a learned geometric residual and a residual-gated selector. The residual correction uses the frozen RGB, tactile and proprioceptive feature vector and the geometric position. Its output stays outside the orientation tracker's state.

Position and embedding training use 40 episodes per cohort. Position selection and confidence calibration use 32 historical validation episodes per cohort. These historical caches use up to 120 frames per episode. Classifier fitting and threshold fitting use disjoint validation reset batches. Each threshold maximizes coverage subject to the requested validation error criteria for each group. Incremental rotation uses a 5° P90 criterion, and initial position uses a 5 mm RMSE criterion. Position calibration uses Euclidean RMSE. All six latent groups use their own normalization, learned features, physical readout and confidence score. The physical readout preserves normalized source coordinates when the learned correction worsens validation accuracy.

The selected position update was 4000 of 4500 completed updates. The selected current estimator was **residual gated**. The reset estimator was **learned correction**.

| Validation candidate | Overall RMSE | Reset RMSE | Expert | Exploratory | Active rotation | Action-diverse |
|---|---:|---:|---:|---:|---:|---:|
| original geometry | 10.54 | 3.52 | 7.18 | 8.01 | 12.33 | 13.82 |
| learned position | 6.65 | 4.71 | 5.59 | 5.66 | 6.99 | 8.33 |
| learned correction | 5.87 | 3.51 | 4.55 | 4.53 | 6.21 | 7.94 |
| residual gated | 5.85 | 3.69 | 4.50 | 4.41 | 6.19 | 8.03 |

Position is in millimetres. Update zero denotes the existing warm-start position weights.

### Position failure diagnosis

| Cohort | Accepted geometry RMSE | Missing solve RMSE | High-residual solve RMSE |
|---|---:|---:|---:|
| expert | 3.60 | — | 10.87 |
| exploratory | 6.23 | — | 10.19 |
| active rotation | 4.82 | — | 18.54 |
| action diverse | 5.95 | — | 18.49 |

The original filter rejects when the geometric solve is missing or the residual exceeds 0.008. The position diagnostics include separate errors for low and high true inter-frame rotation.

The held-out offline and live banks each contain 32 new episodes per cohort and run to termination or the native 600-step horizon. Offline scores come from reloaded sensor recordings. Live scores come from synchronous inference before each action. The stock motor controller drives expert trajectories. Its simulator policy observations are isolated from AP-JEPA teacher inputs.

## Confidence calibration experiment

The original teacher used one geometric residual cutoff for every target. The calibration experiment separated reset and current reliability and fitted a classifier for each group. Thresholds were selected on reset batches held apart from classifier fitting. The final calibration split assigned 15–16 threshold-validation episodes per cohort. An earlier split was rerun because its threshold partition contained only 22 episodes. A stricter exploratory analysis used current geometric P90 at 8°. The final run used the specified current geometric median at 8°.

| Group | Original cutoff coverage | Calibrated original coverage | Integrated coverage | Integrated accepted RMSE |
|---|---:|---:|---:|---:|
| initial geometry | 50.8% | 100.0% | 100.0% | 5.10 ° |
| initial position | 50.8% | 100.0% | 100.0% | 3.35 mm |
| current geometry | 56.3% | 100.0% | 100.0% | 6.31 ° |
| accumulated | 56.3% | 100.0% | 100.0% | 7.97 ° |
| incremental | 56.3% | 100.0% | 100.0% | 3.63 ° |
| current position | 56.3% | 69.0% | 94.0% | 4.96 mm |

These values describe the historical threshold-selection partition. The held-out tables below measure generalization.

## Original frozen live audit

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 2.52 | 6.18 | 5.26 | 53.1% | 0.73 | 7.44 | 6.11 |
| initial position | mm | 1.89 | 3.56 | 2.51 | 53.1% | 0.91 | 4.15 | 2.50 |
| current geometry | ° | 3.33 | 16.84 | 8.79 | 62.3% | 1.46 | 20.31 | 10.01 |
| accumulated | ° | 6.06 | 19.69 | 10.30 | 62.3% | 4.00 | 19.97 | 10.67 |
| incremental | ° | 0.26 | 2.78 | 2.40 | 62.3% | 0.18 | 1.66 | 2.33 |
| current position | mm | 3.10 | 14.43 | 10.43 | 62.3% | 0.73 | 13.27 | 9.45 |

Tracker latency was 217.0 ms median and 364.1 ms P90 per synchronized batch. A tracking failure is a spell of geometric orientation error above 15°.

The audit bank recorded 10072 frames with taxel contact changes and 37 episodes reaching at least 120° of physical rotation.

The offline bank recorded 19620 frames with taxel contact changes and 79 episodes reaching at least 120° of physical rotation.

The live bank recorded 17787 frames with taxel contact changes and 76 episodes reaching at least 120° of physical rotation.

| Baseline live cohort | Episodes | Current position RMSE | Joint current coverage | Accumulated median / P90 |
|---|---:|---:|---:|---:|
| expert | 16 | 7.79 mm | 51.8% | 6.78° / 19.97° |
| exploratory | 16 | 3.53 mm | 58.1% | 2.20° / 8.54° |
| active rotation | 16 | 12.61 mm | 80.3% | 7.24° / 22.50° |
| action diverse | 16 | 17.83 mm | 41.8% | 4.50° / 10.54° |

A geometric error above 15° occurred in 176 tracking spells. Of those, 168 recovered during the episode, with a median of two frames and a P90 of six frames among the recovered spells.

## Held-out offline bank

128 episodes, 16 half-turn requests, 55 drops and 50678 contact observations.

### Original teacher

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.81 | 8.07 | 6.15 | 65.6% | 0.68 | 9.13 | 6.88 |
| initial position | mm | 1.24 | 4.22 | 4.64 | 65.6% | 0.76 | 4.11 | 5.35 |
| current geometry | ° | 1.99 | 7.52 | 5.42 | 59.8% | 0.83 | 4.72 | 5.35 |
| accumulated | ° | 3.60 | 11.61 | 8.52 | 59.8% | 2.48 | 13.05 | 8.08 |
| incremental | ° | 0.25 | 2.33 | 2.14 | 59.8% | 0.19 | 1.21 | 2.10 |
| current position | mm | 1.92 | 12.22 | 8.37 | 59.8% | 0.71 | 3.34 | 4.36 |

### Candidate frozen embedding readouts

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.81 | 8.07 | 6.15 | 100.0% | 1.81 | 8.07 | 6.15 |
| initial position | mm | 2.18 | 5.82 | 3.42 | 100.0% | 2.18 | 5.82 | 3.42 |
| current geometry | ° | 1.99 | 7.52 | 5.42 | 100.0% | 1.99 | 7.52 | 5.42 |
| accumulated | ° | 3.60 | 11.61 | 8.52 | 100.0% | 3.60 | 11.61 | 8.52 |
| incremental | ° | 0.25 | 2.33 | 2.14 | 100.0% | 0.25 | 2.33 | 2.14 |
| current position | mm | 3.35 | 10.16 | 6.49 | 94.0% | 2.78 | 9.03 | 5.83 |

| Target coverage | Original | Candidate |
|---|---:|---:|
| joint initial | 65.6% | 100.0% |
| joint current | 59.8% | 94.0% |
| orientation initial | 65.6% | 100.0% |
| orientation current | 59.8% | 100.0% |

### Cohort results

| Cohort | Original joint reset | Candidate joint reset | Original joint current | Candidate joint current |
|---|---:|---:|---:|---:|
| expert | 56.2% | 100.0% | 61.7% | 94.0% |
| exploratory | 56.2% | 100.0% | 59.4% | 87.1% |
| active rotation | 84.4% | 100.0% | 62.3% | 97.9% |
| action diverse | 65.6% | 100.0% | 42.3% | 89.1% |

#### Expert

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 2.74 | 9.24 | 7.91 | 100.0% | 2.74 | 9.24 | 7.91 |
| initial position | mm | 3.09 | 5.80 | 3.69 | 100.0% | 3.09 | 5.80 | 3.69 |
| current geometry | ° | 1.99 | 8.00 | 6.16 | 100.0% | 1.99 | 8.00 | 6.16 |
| accumulated | ° | 4.08 | 15.47 | 9.76 | 100.0% | 4.08 | 15.47 | 9.76 |
| incremental | ° | 0.16 | 1.55 | 1.84 | 100.0% | 0.16 | 1.55 | 1.84 |
| current position | mm | 2.34 | 7.32 | 4.48 | 94.0% | 2.20 | 6.61 | 3.97 |

#### Exploratory

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 2.11 | 6.86 | 4.05 | 100.0% | 2.11 | 6.86 | 4.05 |
| initial position | mm | 2.55 | 6.52 | 3.84 | 100.0% | 2.55 | 6.52 | 3.84 |
| current geometry | ° | 1.72 | 5.37 | 3.54 | 100.0% | 1.72 | 5.37 | 3.54 |
| accumulated | ° | 3.05 | 8.34 | 5.10 | 100.0% | 3.05 | 8.34 | 5.10 |
| incremental | ° | 0.50 | 1.72 | 1.48 | 100.0% | 0.50 | 1.72 | 1.48 |
| current position | mm | 7.34 | 16.32 | 10.65 | 87.1% | 5.83 | 14.75 | 9.79 |

#### Active rotation

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 0.61 | 7.71 | 6.38 | 100.0% | 0.61 | 7.71 | 6.38 |
| initial position | mm | 1.20 | 6.33 | 3.32 | 100.0% | 1.20 | 6.33 | 3.32 |
| current geometry | ° | 1.93 | 6.77 | 4.87 | 100.0% | 1.93 | 6.77 | 4.87 |
| accumulated | ° | 3.15 | 10.11 | 8.11 | 100.0% | 3.15 | 10.11 | 8.11 |
| incremental | ° | 0.16 | 1.63 | 1.84 | 100.0% | 0.16 | 1.63 | 1.84 |
| current position | mm | 2.77 | 8.92 | 5.45 | 97.9% | 2.60 | 8.77 | 5.18 |

#### Action diverse

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.94 | 5.91 | 5.62 | 100.0% | 1.94 | 5.91 | 5.62 |
| initial position | mm | 2.12 | 4.28 | 2.73 | 100.0% | 2.12 | 4.28 | 2.73 |
| current geometry | ° | 3.69 | 10.30 | 6.85 | 100.0% | 3.69 | 10.30 | 6.85 |
| accumulated | ° | 5.59 | 15.70 | 9.38 | 100.0% | 5.59 | 15.70 | 9.38 |
| incremental | ° | 2.10 | 6.25 | 4.34 | 100.0% | 2.10 | 6.25 | 4.34 |
| current position | mm | 4.83 | 11.79 | 7.75 | 89.1% | 4.26 | 9.81 | 6.39 |

### Current position error by cube excursion

| Cohort | Excursion band (mm) | Frames | Original RMSE (mm) | Candidate RMSE (mm) | Accepted candidate RMSE (mm) |
|---|---|---:|---:|---:|---:|
| expert | 0–5 | 588 | 2.03 | 1.29 | 1.28 |
| expert | 5–15 | 3922 | 6.99 | 4.48 | 4.41 |
| expert | 15–40 | 10799 | 6.06 | 3.93 | 3.70 |
| expert | 40+ | 3739 | 6.24 | 6.04 | 4.59 |
| exploratory | 0–5 | 47 | 2.92 | 3.65 | 3.65 |
| exploratory | 5–15 | 174 | 6.86 | 3.64 | 3.60 |
| exploratory | 15–40 | 3966 | 3.93 | 4.96 | 4.67 |
| exploratory | 40+ | 3871 | 7.66 | 14.49 | 14.18 |
| active rotation | 0–5 | 133 | 5.03 | 3.12 | 3.00 |
| active rotation | 5–15 | 2196 | 5.26 | 2.78 | 2.66 |
| active rotation | 15–40 | 12440 | 6.32 | 4.56 | 4.45 |
| active rotation | 40+ | 4431 | 9.20 | 8.14 | 7.62 |
| action diverse | 0–5 | 54 | 8.98 | 3.67 | 3.44 |
| action diverse | 5–15 | 416 | 14.76 | 4.46 | 4.25 |
| action diverse | 15–40 | 2907 | 16.79 | 5.59 | 5.31 |
| action diverse | 40+ | 1243 | 23.46 | 11.96 | 9.48 |

The full teacher failed the following qualification gates.

- Current position RMSE

All orientation-only teacher gates passed.

## Held-out live bank

128 episodes, 16 half-turn requests, 52 drops and 51134 contact observations.

### Original teacher

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.29 | 6.83 | 6.21 | 66.4% | 0.70 | 9.98 | 7.04 |
| initial position | mm | 1.19 | 3.77 | 4.68 | 66.4% | 0.72 | 3.66 | 5.44 |
| current geometry | ° | 3.07 | 14.68 | 7.63 | 57.8% | 0.96 | 18.80 | 8.50 |
| accumulated | ° | 4.70 | 20.31 | 9.82 | 57.8% | 2.81 | 21.61 | 10.70 |
| incremental | ° | 0.22 | 2.18 | 2.41 | 57.8% | 0.22 | 1.63 | 2.60 |
| current position | mm | 3.30 | 15.79 | 9.18 | 57.8% | 0.79 | 15.29 | 7.75 |

### Candidate frozen embedding readouts

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.29 | 6.83 | 6.21 | 100.0% | 1.29 | 6.83 | 6.21 |
| initial position | mm | 1.83 | 5.06 | 3.22 | 100.0% | 1.83 | 5.06 | 3.22 |
| current geometry | ° | 3.07 | 14.68 | 7.63 | 100.0% | 3.07 | 14.68 | 7.63 |
| accumulated | ° | 4.70 | 20.31 | 9.82 | 100.0% | 4.70 | 20.31 | 9.82 |
| incremental | ° | 0.22 | 2.18 | 2.41 | 100.0% | 0.22 | 2.18 | 2.41 |
| current position | mm | 3.65 | 9.65 | 5.74 | 90.9% | 3.22 | 8.62 | 5.13 |

| Target coverage | Original | Candidate |
|---|---:|---:|
| joint initial | 66.4% | 100.0% |
| joint current | 57.8% | 90.9% |
| orientation initial | 66.4% | 100.0% |
| orientation current | 57.8% | 100.0% |

Sensor-to-target inference took 246.7 ms median and 367.0 ms P90 per synchronized batch.

### Cohort results

| Cohort | Original joint reset | Candidate joint reset | Original joint current | Candidate joint current |
|---|---:|---:|---:|---:|
| expert | 71.9% | 100.0% | 54.9% | 86.5% |
| exploratory | 71.9% | 100.0% | 70.7% | 95.3% |
| active rotation | 62.5% | 100.0% | 52.7% | 94.1% |
| action diverse | 59.4% | 100.0% | 64.6% | 85.7% |

#### Expert

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 0.91 | 11.86 | 8.28 | 100.0% | 0.91 | 11.86 | 8.28 |
| initial position | mm | 1.75 | 4.83 | 3.31 | 100.0% | 1.75 | 4.83 | 3.31 |
| current geometry | ° | 3.84 | 16.33 | 8.42 | 100.0% | 3.84 | 16.33 | 8.42 |
| accumulated | ° | 5.11 | 21.69 | 11.44 | 100.0% | 5.11 | 21.69 | 11.44 |
| incremental | ° | 0.14 | 1.49 | 2.13 | 100.0% | 0.14 | 1.49 | 2.13 |
| current position | mm | 3.73 | 8.98 | 5.39 | 86.5% | 3.31 | 8.10 | 4.74 |

#### Exploratory

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.01 | 6.23 | 5.42 | 100.0% | 1.01 | 6.23 | 5.42 |
| initial position | mm | 1.31 | 3.73 | 2.90 | 100.0% | 1.31 | 3.73 | 2.90 |
| current geometry | ° | 1.30 | 5.84 | 4.64 | 100.0% | 1.30 | 5.84 | 4.64 |
| accumulated | ° | 1.39 | 7.84 | 4.86 | 100.0% | 1.39 | 7.84 | 4.86 |
| incremental | ° | 0.55 | 2.05 | 2.03 | 100.0% | 0.55 | 2.05 | 2.03 |
| current position | mm | 1.57 | 9.93 | 5.86 | 95.3% | 1.38 | 9.15 | 5.24 |

#### Active rotation

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 1.79 | 6.62 | 6.81 | 100.0% | 1.79 | 6.62 | 6.81 |
| initial position | mm | 2.71 | 4.71 | 3.04 | 100.0% | 2.71 | 4.71 | 3.04 |
| current geometry | ° | 3.47 | 15.90 | 8.12 | 100.0% | 3.47 | 15.90 | 8.12 |
| accumulated | ° | 5.71 | 21.61 | 10.39 | 100.0% | 5.71 | 21.61 | 10.39 |
| incremental | ° | 0.14 | 1.67 | 2.25 | 100.0% | 0.14 | 1.67 | 2.25 |
| current position | mm | 3.96 | 10.00 | 5.61 | 94.1% | 3.79 | 8.66 | 5.16 |

#### Action diverse

| Group | Unit | All median | All P90 | All RMSE | Coverage | Accepted median | Accepted P90 | Accepted RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| initial geometry | ° | 2.03 | 5.37 | 3.13 | 100.0% | 2.03 | 5.37 | 3.13 |
| initial position | mm | 1.74 | 6.58 | 3.58 | 100.0% | 1.74 | 6.58 | 3.58 |
| current geometry | ° | 2.61 | 11.88 | 7.34 | 100.0% | 2.61 | 11.88 | 7.34 |
| accumulated | ° | 3.82 | 12.25 | 7.55 | 100.0% | 3.82 | 12.25 | 7.55 |
| incremental | ° | 1.50 | 6.79 | 4.71 | 100.0% | 1.50 | 6.79 | 4.71 |
| current position | mm | 4.44 | 11.94 | 7.70 | 85.7% | 3.25 | 10.49 | 6.47 |

### Current position error by cube excursion

| Cohort | Excursion band (mm) | Frames | Original RMSE (mm) | Candidate RMSE (mm) | Accepted candidate RMSE (mm) |
|---|---|---:|---:|---:|---:|
| expert | 0–5 | 59 | 7.80 | 3.38 | 3.12 |
| expert | 5–15 | 1005 | 9.17 | 5.09 | 5.01 |
| expert | 15–40 | 13968 | 9.72 | 5.42 | 4.87 |
| expert | 40+ | 4168 | 9.02 | 5.38 | 4.27 |
| exploratory | 0–5 | 86 | 2.40 | 3.44 | 3.44 |
| exploratory | 5–15 | 646 | 3.72 | 3.61 | 3.59 |
| exploratory | 15–40 | 7802 | 3.96 | 4.60 | 4.41 |
| exploratory | 40+ | 1586 | 10.57 | 10.46 | 9.21 |
| active rotation | 0–5 | 48 | 9.55 | 3.92 | 3.92 |
| active rotation | 5–15 | 2723 | 8.84 | 5.16 | 5.13 |
| active rotation | 15–40 | 11121 | 7.98 | 4.19 | 4.05 |
| active rotation | 40+ | 4741 | 10.48 | 8.19 | 7.33 |
| action diverse | 0–5 | 65 | 8.43 | 4.05 | 4.04 |
| action diverse | 5–15 | 386 | 10.52 | 5.00 | 4.58 |
| action diverse | 15–40 | 1942 | 14.11 | 6.18 | 5.48 |
| action diverse | 40+ | 1046 | 19.51 | 10.66 | 8.89 |

The full teacher failed the following qualification gates.

- Current position RMSE
- Embedding preservation

All orientation-only teacher gates passed.

The learned initial-position readout moved P90 from 4.98 mm to 5.06 mm on this bank. Its effect on median and RMSE is recorded in the qualification JSON.

## Interpretation and stopping decision

The selected position estimator reduced current RMSE on both held-out banks. It remained above 5 mm even on accepted frames, where RMSE was 5.83 mm offline and 5.13 mm live. The clearest offline regression was exploratory motion with cube excursion of at least 40 mm. RMSE in that stratum increased from 7.66 to 14.49 mm. Action-diverse RMSE fell from 18.60 to 7.75 mm offline and from 15.56 to 7.70 mm live. The aggregate gains therefore mask substantial differences across interactions and excursion sizes.

The live initial-position readout increased P90 by 0.08 mm relative to its input estimate, exceeding the preservation tolerance. All orientation groups passed their preservation checks and retained 100% coverage on frames where position was rejected. The campaign stopped after qualification and retained the evaluated six-group checkpoint as the research candidate. The orientation-only result is a qualification finding.

## GPU execution

The initial streams ran concurrently on three RTX A4000s. Historical replay resumed from completed batches after the geometry execution path was optimized and BLAS was pinned to one thread per worker. Integration ran as job 8742045, final scoring ran as the three-task array 8742046, and report generation ran as job 8742047. The ledger records the superseded attempts and calibration reruns.

## Verification and artifacts

The cube embedding passed all 24 symmetries with maximum absolute deviation 5.96e-08. The bundled tracker matched the original orientation outputs bit-for-bit in the sensor replay test. Position perturbations left orientation embeddings, readouts and scores unchanged. Embedding preservation allows a 0.01° or 0.01 mm increase in all-sample median, P90 or RMSE. All recorded teacher inputs and actions passed exact reload checks. The original live audit also compared orientation predictions with causal offline replay on the first batch of each cohort.

- [Qualification JSON with cohort, accepted, rejected, latency and recovery statistics](/fs/nexus-scratch/shane10j/ap-teacher-qualification/qualification.json)
- [Position training curves](/fs/nexus-scratch/shane10j/ap-teacher-qualification/position-curves.png)
- [Position failure diagnostics](/fs/nexus-scratch/shane10j/ap-teacher-qualification/position-diagnostics.json)
- [Original and integrated calibration curves](/fs/nexus-scratch/shane10j/ap-teacher-qualification/calibration-curves.png)
- [Held-out coverage](/fs/nexus-scratch/shane10j/ap-teacher-qualification/held-out-coverage.png)
- [GPU execution ledger](/fs/nexus-scratch/shane10j/ap-teacher-qualification/execution-ledger.json)
- [Training episode manifest](/fs/nexus-scratch/shane10j/ap-teacher-qualification/train-selection.json)
- [Validation episode manifest](/fs/nexus-scratch/shane10j/ap-teacher-qualification/validation-selection.json)
- [Evaluated candidate checkpoint, including readouts and normalization](/fs/nexus-scratch/shane10j/ap-teacher-qualification/teacher-candidate.pt)
- [Validation readout preservation](/fs/nexus-scratch/shane10j/ap-teacher-qualification/embedding-validation.json)
- [Numerical and isolation tests](/fs/nexus-scratch/shane10j/ap-teacher-qualification/numerical-verification.json)

- [Teacher inference interface](../scripts/ap_teacher/README.md)
