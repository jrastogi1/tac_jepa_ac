# Autonomous tactile JEPA: measured progress

Active research, started 2026-11-06. Harder reorientation and general tactile manipulation remain unsolved.
Protocol: [autoresearch.md](autoresearch.md). Original inputs/checkpoints passed SHA-256 preservation checks.
Continuous deployment scores below were recomputed from saved trajectories. Collection tables summarize saved branch/path outcomes. Success is final full quaternion error <=5 degrees with no displacement drop.

## Continuous deployment

| Evaluation | Controller | Goal ° | Success | Final error ° | Drops | Episodes / unique grasps |
|---|---|---:|---:|---:|---:|---:|
| reused test | jepa--current | 15 | 39.4% | 30.10 | 6.1% | 33 / 11 |
| reused test | jepa--current | -15 | 0.0% | 23.26 | 0.0% | 33 / 11 |
| reused test | jepa--current | 30 | 0.0% | 31.51 | 3.0% | 33 / 11 |
| reused test | jepa--current | -30 | 0.0% | 32.89 | 0.0% | 33 / 11 |
| reused test | action-k1--current | 15 | 36.4% | 23.14 | 3.0% | 33 / 11 |
| reused test | action-k1--current | -15 | 0.0% | 24.14 | 0.0% | 33 / 11 |
| reused test | action-k1--current | 30 | 0.0% | 28.35 | 3.0% | 33 / 11 |
| reused test | action-k1--current | -30 | 0.0% | 35.02 | 0.0% | 33 / 11 |
| reused test | action-only--current | 15 | 18.2% | 22.90 | 0.0% | 33 / 11 |
| reused test | action-only--current | -15 | 0.0% | 26.81 | 0.0% | 33 / 11 |
| reused test | action-only--current | 30 | 0.0% | 30.71 | 0.0% | 33 / 11 |
| reused test | action-only--current | -30 | 0.0% | 38.58 | 0.0% | 33 / 11 |
| validation | rotation-belief:cem | 15 | 10.0% | 36.02 | 0.0% | 30 / 10 |
| validation | rotation-belief:cem | -15 | 33.3% | 17.17 | 0.0% | 30 / 10 |
| validation | rotation-belief:cem | 30 | 0.0% | 34.33 | 3.3% | 30 / 10 |
| validation | rotation-belief:cem | -30 | 0.0% | 24.06 | 0.0% | 30 / 10 |
| validation | rotation-belief-paths:cem | 15 | 16.7% | 36.42 | 6.7% | 30 / 10 |
| validation | rotation-belief-paths:cem | -15 | 30.0% | 16.17 | 0.0% | 30 / 10 |
| validation | rotation-belief-paths:cem | 30 | 0.0% | 40.03 | 0.0% | 30 / 10 |
| validation | rotation-belief-paths:cem | -30 | 0.0% | 26.13 | 0.0% | 30 / 10 |
| validation | rotation-belief-paths:library | 15 | 23.3% | 40.48 | 0.0% | 30 / 10 |
| validation | rotation-belief-paths:library | -15 | 40.0% | 17.04 | 0.0% | 30 / 10 |
| validation | rotation-belief-paths:library | 30 | 0.0% | 39.85 | 6.7% | 30 / 10 |
| validation | rotation-belief-paths:library | -30 | 0.0% | 27.57 | 0.0% | 30 / 10 |

Pilot results: one training seed. Repeats are clustered by grasp, not independent test examples. The earlier progress-head baselines lack goal magnitude. The new causal rotation belief receives explicit goal magnitude and has offline pose/retention supervision; its encoder is frozen. Baseline and belief-controller tables use different splits and do not establish a matched improvement.

## JEPA pretraining validation

Each ratio is within that model's target coordinate space; raw latent errors are not compared across encoders. Lower prediction/history-shift ratio is better. Terminal targets make history-shift and last-frame persistence identical. Three seeds and a target × residual factorial design distinguish architectural effects from target changes.

| Arm | Seeds completed | Prediction/history-shift k1/k3/k5, mean | Shuffled/correct k1/k3/k5, mean |
|---|---:|---|---|
| terminal | 3 | 1.435 / 1.013 / 0.875 | 1.225 / 1.308 / 1.320 |
| terminal-residual | 3 | 0.940 / 0.852 / 0.818 | 1.126 / 1.200 / 1.221 |
| terminal-residual-shuffled | 3 | 0.961 / 0.877 / 0.858 | 1.000 / 1.000 / 1.000 |
| window | 3 | 3.385 / 1.414 / 1.046 | 1.486 / 1.708 / 1.554 |
| window-residual | 3 | 4.242 / 1.999 / 1.373 | 1.129 / 1.384 / 1.484 |

Prediction ratios and action sensitivity are diagnostics, not physical success. No terminal-target checkpoint is yet promoted to a successful controller.

## Online policy pilots

Synergy scale 0.30; 128 environments; each episode has 50 actions. Actor inputs are tactile forces, command history and explicit goal magnitude. Rewards and a separate training critic use simulator state. One training seed per arm; no JEPA superiority claim. All validation scores were independently recomputed from physical trajectories.

Table shows initial (when available), best pooled validation and latest evaluated checkpoints. The JSON retains every evaluation.

| Arm | Selection | Iteration | Transitions | +15° | -15° | +30° | -30° | Drops | 10-step hold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fork550-corrective-jepa-seed-1 | initial / best | 0 | 0 | 87.5% | 93.8% | 40.6% | 65.6% | 0.0% | 69.5% |
| fork550-corrective-jepa-seed-1 | latest | 200 | 1280000 | 78.1% | 78.1% | 37.5% | 46.9% | 0.0% | 56.2% |
| fork550-jepa-seed-1 | initial / best | 0 | 0 | 87.5% | 93.8% | 40.6% | 65.6% | 0.0% | 69.5% |
| fork550-jepa-seed-1 | latest | 200 | 1280000 | 65.6% | 87.5% | 40.6% | 46.9% | 0.0% | 54.7% |
| fork550-no-aux-seed-1 | initial / best | 0 | 0 | 87.5% | 93.8% | 40.6% | 65.6% | 0.0% | 69.5% |
| fork550-no-aux-seed-1 | latest | 200 | 1280000 | 71.9% | 93.8% | 40.6% | 53.1% | 0.0% | 60.2% |
| goal-free-encoder-jepa-seed-1 | initial | 0 | 0 | 6.2% | 25.0% | 6.2% | 0.0% | 0.8% | 9.4% |
| goal-free-encoder-jepa-seed-1 | best / latest | 200 | 1280000 | 46.9% | 53.1% | 28.1% | 31.2% | 0.0% | 35.2% |
| goal-free-memory-jepa-seed-1 | initial | 0 | 0 | 6.2% | 25.0% | 6.2% | 0.0% | 0.8% | 9.4% |
| goal-free-memory-jepa-seed-1 | best / latest | 125 | 800000 | 43.8% | 71.9% | 6.2% | 15.6% | 0.0% | 28.1% |
| jepa-seed-1 | best / latest | 200 | 1280000 | 0.0% | 0.0% | 18.8% | 0.0% | 0.0% | 4.7% |
| macro-bc-anchor-jepa-seed-1 | initial | 0 | 0 | 46.9% | 65.6% | 0.0% | 0.0% | 0.0% | 28.1% |
| macro-bc-anchor-jepa-seed-1 | best | 150 | 960000 | 37.5% | 78.1% | 28.1% | 50.0% | 0.0% | 39.8% |
| macro-bc-anchor-jepa-seed-1 | latest | 200 | 1280000 | 46.9% | 62.5% | 18.8% | 59.4% | 0.0% | 44.5% |
| macro-bc-anchor-jepa-seed-1-continued | best | 550 | 3520000 | 84.4% | 93.8% | 43.8% | 62.5% | 0.0% | 68.0% |
| macro-bc-anchor-jepa-seed-1-continued | latest | 1000 | 6400000 | 78.1% | 87.5% | 28.1% | 37.5% | 0.0% | 53.9% |
| macro-bc-jepa-seed-1 | initial | 0 | 0 | 50.0% | 78.1% | 0.0% | 0.0% | 0.0% | 31.2% |
| macro-bc-jepa-seed-1 | best / latest | 200 | 1280000 | 40.6% | 25.0% | 25.0% | 43.8% | 0.0% | 28.1% |
| no-aux-seed-1 | best / latest | 200 | 1280000 | 0.0% | 0.0% | 0.0% | 31.2% | 1.6% | 7.8% |
| refined-teacher-jepa-seed-1 | initial | 0 | 0 | 12.5% | 9.4% | 9.4% | 0.0% | 2.3% | 6.2% |
| refined-teacher-jepa-seed-1 | best | 175 | 1120000 | 50.0% | 75.0% | 25.0% | 40.6% | 0.0% | 44.5% |
| refined-teacher-jepa-seed-1 | latest | 200 | 1280000 | 28.1% | 75.0% | 28.1% | 40.6% | 0.0% | 40.6% |

The 10-step hold diagnostic requires error <=5 degrees and at least two loaded finger groups throughout the final ten control steps, without a displacement drop. It was added after the early pilots and does not replace their original final-error selection rule. Detailed per-goal hold rates are in the JSON summary. Continuation rows omit linked prior evaluations. Fork rows count new transitions; inherited training exposure and checkpoint hashes are recorded in each initialization entry.

## Tactile feedback interventions

| Evaluation | Normal | Frozen | Shuffled | Zero | Normal repeat |
|---|---:|---:|---:|---:|---:|
| anchored-best | 49.2% | 35.0% | 33.3% | 0.0% | — |
| anchored-best-matched | 49.2% | 30.0% | 23.3% | 0.0% | 44.2% |

Matched runs restore identical measured initial states and histories. An unmodified repeat estimates residual solver variation. Each audit also reproduces saved actions from tactile history, previous commands and explicit goal alone. These exploratory interventions use one checkpoint and ten validation grasp clusters; they do not establish cross-task generalization. Grasp-cluster bootstrap intervals, initial-pose differences and action replay errors are in the JSON summary.

## Matched final-checkpoint comparison

| Comparison | Policy | Success | 10-step hold | Error ° | Drops |
|---|---|---:|---:|---:|---:|
| fork550-final | reference | 68.3% | 65.0% | 5.60 | 0.0% |
| fork550-final | no_aux_final | 59.2% | 49.2% | 5.61 | 0.0% |
| fork550-final | corrective_final | 55.8% | 51.7% | 7.85 | 0.8% |
| fork550-final | jepa_final | 52.5% | 46.7% | 6.70 | 0.0% |
| fork550-final | reference_repeat | 70.8% | 67.5% | 5.43 | 0.0% |

Final checkpoints and run order were declared before evaluation. Conditions restore identical measured snapshots and genuine tactile histories; solver caches remain imperfectly restored. Actions were reproduced from permitted inputs only. Paired grasp-cluster uncertainty and per-goal outcomes are in the JSON summary.

## Online prediction diagnostics

| Arm | Iteration | Horizon | Prediction/persistence | Shuffled/correct | Zero memory/correct | Target rank |
|---|---:|---:|---:|---:|---:|---:|
| goal-free-encoder-jepa-seed-1 | 0 | 1 | 1.312 | 1.000 | — | 6.66 |
| goal-free-encoder-jepa-seed-1 | 200 | 1 | 0.999 | 1.030 | — | 6.62 |
| goal-free-memory-jepa-seed-1 | 0 | 1 | 1.161 | 1.000 | 0.969 | 6.66 |
| goal-free-memory-jepa-seed-1 | 0 | 3 | 1.091 | 1.001 | 0.979 | 6.66 |
| goal-free-memory-jepa-seed-1 | 0 | 5 | 1.089 | 1.003 | 0.983 | 6.66 |

Ratios compare predictions within each model's target space on its own validation trajectories. Different policies visit different states; these diagnostics do not establish a controlled cross-policy advantage.

## Privileged feasibility (not deployment)

Teacher selects actual future outcomes from simulator branches at each decision; selected paths have 50 actions. This is optimistic feasibility plus offline training data.

| Split | Synergy scale | Branches/decision | Goal ° | Success | Unique paths |
|---|---:|---:|---:|---:|---:|
| train | 0.3 | 32 | -30 | 37.5% | 8 |
| train | 0.3 | 32 | -15 | 100.0% | 8 |
| train | 0.3 | 32 | 15 | 75.0% | 8 |
| train | 0.3 | 32 | 30 | 75.0% | 8 |
| train | 0.45 | 32 | -30 | 50.0% | 8 |
| train | 0.45 | 32 | -15 | 87.5% | 8 |
| train | 0.45 | 32 | 15 | 100.0% | 8 |
| train | 0.45 | 32 | 30 | 87.5% | 8 |
| train | 0.3 | 192 | -30 | 80.4% | 46 |
| train | 0.3 | 192 | -15 | 95.7% | 46 |
| train | 0.3 | 192 | 15 | 97.8% | 46 |
| train | 0.3 | 192 | 30 | 95.7% | 46 |
| validation | 0.3 | 192 | -30 | 90.0% | 10 |
| validation | 0.3 | 192 | -15 | 100.0% | 10 |
| validation | 0.3 | 192 | 15 | 100.0% | 10 |
| validation | 0.3 | 192 | 30 | 100.0% | 10 |
| train | 0.15 | 32 | -30 | 13.0% | 46 |
| train | 0.15 | 32 | -15 | 80.4% | 46 |
| train | 0.15 | 32 | 15 | 87.0% | 46 |
| train | 0.15 | 32 | 30 | 28.3% | 46 |
| validation | 0.15 | 32 | -30 | 20.0% | 10 |
| validation | 0.15 | 32 | -15 | 100.0% | 10 |
| validation | 0.15 | 32 | 15 | 100.0% | 10 |
| validation | 0.15 | 32 | 30 | 20.0% | 10 |
| train | 0.3 | 192 | -30 | 87.5% | 8 |
| train | 0.3 | 192 | -15 | 100.0% | 8 |
| train | 0.3 | 192 | 15 | 87.5% | 8 |
| train | 0.3 | 192 | 30 | 87.5% | 8 |
| train | 0.45 | 192 | -30 | 87.5% | 8 |
| train | 0.45 | 192 | -15 | 100.0% | 8 |
| train | 0.45 | 192 | 15 | 100.0% | 8 |
| train | 0.45 | 192 | 30 | 100.0% | 8 |

## Corrective collection

Student commands are fixed from causal tactile prefixes before privileged teacher queries. Repeated branch restoration changes simulator caches, so these collection outcomes are not continuous deployment scores. The teacher supplies training labels only; corrections are audited separately in each collection directory.

| Collection | Prefixes | Training grasps | Median teacher gain ° | Gain >=2° | Retained candidate |
|---|---:|---:|---:|---:|---:|
| pilot | 320 | 8 | 3.34 | 68.8% | 100.0% |
| train | 1840 | 46 | 2.61 | 60.9% | 100.0% |
