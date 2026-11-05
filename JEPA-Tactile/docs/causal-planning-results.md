# Concurrent JEPA causal, five-step and oracle experiments

All three experiment streams use the same dataset, held-out grasp bank and training seeds (1, 2, 3). Simulator, observations, physical scoring and task goals remain unchanged. The primary learned goal objective remains unsupervised tactile distance plus the existing contact penalty.

## 1. Missing one-step causal ablation

New one-step pretraining shuffles actions across examples, using the same 1,500 updates, batch 256, AdamW 3e-4, encoder/predictor initialization, current-history masks and sampled context batches as the previous correctly conditioned k=1 model. Only pretraining actions are shuffled; downstream dynamics receive correct actions for the original 2,500 updates. Each frozen encoder is verified exactly.

| Variant | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drops ↓ |
|---|---:|---:|---:|---:|---:|
| correct | 0.291 | 3.052 | 9.3% | 15.982 | 0.0% |
| shuffled | 0.220 | 3.461 | 4.0% | 19.676 | 0.0% |

Correct minus shuffled; paired 95% intervals:

| Comparison | Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° | Drops Δpp |
|---|---:|---:|---:|---:|---:|
| correct minus shuffled | +0.071 [-0.007, +0.215] | -0.410 [-1.971, +0.870] | +5.333 [-2.000, +13.889] | -3.693 [-9.513, +0.249] | +0.000 [+0.000, +0.000] |

## 2. Matched five-step dynamics and planning

The frozen previous k=1, summed-3000 and averaged-3000 encoders each receive a fresh dynamics model with identical initialization and architecture (83,745 parameters), trained for 2,500 updates on the same 20,000 current contexts. Loss is the average latent MSE plus contact BCE across five free-running predictions; unavailable terminal targets are masked. Dynamics are trained autoregressively without teacher forcing.

Every encoder uses the same five-step action-sequence CEM: 64 sequences, 3 iterations, 8 elites; terminal unsupervised tactile-goal energy; execute the first action and replan. Control lasts 50 actual actions, with 50 matched episodes per model. Ranking separately measures 32 candidate five-action sequences per grasp, including a zero sequence, with three simulator repeats. Ranking values here refer to five-action outcomes, so they are not directly comparable to one-action ranking values above.

| Variant | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drops ↓ |
|---|---:|---:|---:|---:|---:|
| action-k1 | 0.189 | 6.830 | 0.7% | 21.337 | 1.3% |
| sum-3000 | 0.140 | 6.286 | 0.7% | 22.458 | 0.7% |
| mean-3000 | 0.156 | 5.964 | 0.0% | 22.677 | 0.0% |

Paired 95% intervals:

| Comparison | Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° | Drops Δpp |
|---|---:|---:|---:|---:|---:|
| sum-3000 minus action-k1 | -0.049 [-0.171, +0.031] | -0.545 [-2.806, +1.265] | +0.000 [-2.667, +2.778] | +1.121 [-1.464, +4.906] | -0.667 [-4.000, +1.961] |
| mean-3000 minus action-k1 | -0.033 [-0.148, +0.045] | -0.866 [-3.295, +1.221] | -0.667 [-2.667, +0.000] | +1.340 [-1.478, +4.230] | -1.333 [-4.000, +0.000] |
| mean-3000 minus sum-3000 | +0.016 [-0.022, +0.050] | -0.322 [-2.091, +0.868] | -0.667 [-2.778, +0.000] | +0.219 [-1.319, +1.893] | -0.667 [-2.667, +0.000] |

## 3. Oracle-planning diagnostic

The angular oracle selects among 32 candidates using actual simulator-measured angular progress (plus the existing retention penalty). Actual-next-tactile selection encodes the measured candidate next history and uses the unsupervised tactile goal, with measured contact retention. Predicted-next-tactile selection uses the learned next embedding and predicted contact. An additional predicted-embedding/actual-contact selector isolates latent dynamics from contact-head error in ranking.

| Encoder | Selector | Spearman ↑ | Regret ° ↓ |
|---|---|---:|---:|
| action-k1 | angular_oracle | 1.000 | 0.000 |
| action-k1 | actual_next_tactile | 0.390 | 1.872 |
| action-k1 | predicted_next_tactile | 0.291 | 3.052 |
| action-k1 | predicted_tactile_actual_contact | 0.381 | 2.161 |
| sum-3000 | angular_oracle | 1.000 | 0.000 |
| sum-3000 | actual_next_tactile | 0.453 | 1.661 |
| sum-3000 | predicted_next_tactile | 0.231 | 3.900 |
| sum-3000 | predicted_tactile_actual_contact | 0.308 | 2.530 |
| mean-3000 | angular_oracle | 1.000 | 0.000 |
| mean-3000 | actual_next_tactile | 0.421 | 2.520 |
| mean-3000 | predicted_next_tactile | 0.229 | 3.609 |
| mean-3000 | predicted_tactile_actual_contact | 0.271 | 3.490 |

### Closed-loop oracle controls

Each oracle selector runs 50 decisions on each of the six distinct held-out grasps, separately for each seed. These are privileged branch-and-select simulator diagnostics. At every step, 32 clones branch from the current selected state/history with zero extra warmup; the measured first-step state of the selected candidate becomes the next current state. Retention is scored relative to the original episode center and any earlier drop is remembered. These comparisons are within this diagnostic; they are not ordinary deployable policy rollouts.

| Encoder | Selector | Success ↑ | Final error ° ↓ | Drops ↓ |
|---|---|---:|---:|---:|
| action-k1 | actual_next_tactile | 0.0% | 36.816 | 5.6% |
| action-k1 | predicted_next_tactile | 0.0% | 28.076 | 0.0% |
| sum-3000 | actual_next_tactile | 0.0% | 30.305 | 11.1% |
| sum-3000 | predicted_next_tactile | 0.0% | 30.019 | 0.0% |
| mean-3000 | actual_next_tactile | 0.0% | 33.509 | 0.0% |
| mean-3000 | predicted_next_tactile | 0.0% | 31.144 | 0.0% |
| model-independent | angular_oracle | 55.6% | 16.508 | 0.0% |
| model-independent | angular_oracle_five_step | 11.1% | 12.972 | 0.0% |

Five-step angular lookahead uses the same first-action candidate bank as one-step selection, evaluates the five-action physical outcome, executes only the first selected action/state, then replans. This provides a planning-horizon diagnostic with privileged angular scoring. It remains limited by finite random candidate search.

### Paired oracle effects

Actual-next-tactile minus predicted-next-tactile, with paired 95% intervals:

| Comparison | Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° | Drops Δpp |
|---|---:|---:|---:|---:|---:|
| action-k1 | +0.099 [-0.028, +0.229] | -1.179 [-2.768, +0.834] | +0.000 [+0.000, +0.000] | +8.740 [-5.382, +28.078] | +5.556 [+0.000, +22.222] |
| sum-3000 | +0.222 [+0.097, +0.363] | -2.240 [-4.035, -0.341] | +0.000 [+0.000, +0.000] | +0.286 [-12.908, +13.436] | +11.111 [+0.000, +33.333] |
| mean-3000 | +0.191 [+0.034, +0.331] | -1.089 [-3.541, +1.496] | +0.000 [+0.000, +0.000] | +2.365 [-8.692, +14.119] | +0.000 [+0.000, +0.000] |

Ranking isolations (positive correlation and negative regret differences favor the replacement), with paired 95% intervals:

| Encoder | Replacement | Spearman Δ | Regret Δ° |
|---|---|---:|---:|
| action-k1 | latent dynamics: actual minus predicted with actual contact | +0.008 [-0.140, +0.158] | -0.288 [-1.844, +1.258] |
| action-k1 | contact head: actual-contact minus predicted-contact | +0.090 [+0.018, +0.184] | -0.891 [-2.638, +1.057] |
| sum-3000 | latent dynamics: actual minus predicted with actual contact | +0.145 [-0.003, +0.302] | -0.870 [-2.671, +0.736] |
| sum-3000 | contact head: actual-contact minus predicted-contact | +0.076 [-0.082, +0.231] | -1.370 [-3.292, +0.480] |
| mean-3000 | latent dynamics: actual minus predicted with actual contact | +0.150 [-0.007, +0.321] | -0.970 [-2.308, +0.285] |
| mean-3000 | contact head: actual-contact minus predicted-contact | +0.042 [-0.036, +0.130] | -0.119 [-2.201, +2.007] |

Actual tactile minus angular-oracle control, paired on nominal grasp/seed-repeat labels:

| Encoder | Success Δpp | Final error Δ° |
|---|---:|---:|
| action-k1 | -55.556 [-88.889, -22.222] | +20.308 [-1.934, +36.030] |
| sum-3000 | -55.556 [-88.889, -22.222] | +13.796 [-6.419, +31.949] |
| mean-3000 | -55.556 [-88.889, -22.222] | +17.001 [-1.050, +29.456] |

Angular five-step minus angular one-step, with paired 95% intervals:

| Success Δpp | Final error Δ° | Drops Δpp |
|---:|---:|---:|
| -44.444 [-88.889, +11.111] | -3.536 [-28.070, +11.909] | +0.000 [+0.000, +0.000] |

## Interpretation

- One-step action conditioning versus shuffled pretraining: physical correlation improvement is uncertain; final-error improvement is uncertain.
- Five-step sum-3000 minus action-k1: correlation improvement uncertain; regret improvement uncertain; success improvement uncertain.
- Five-step mean-3000 minus action-k1: correlation improvement uncertain; regret improvement uncertain; success improvement uncertain.
- Five-step mean-3000 minus sum-3000: correlation improvement uncertain; regret improvement uncertain; success improvement uncertain.
- The angular one-step oracle achieved 55.6% success, while measured-next-tactile and predicted-next-tactile branch controls each achieved 0% across all encoders. The paired success gap from actual tactile to angular selection was -55.6 pp [-88.9, -22.2]. This points to the unsupervised tactile goal objective/representation as a bottleneck even with measured future observations.
- With the k=1 encoder, replacing predicted contact with actual contact raised ranking Spearman from 0.291 to 0.381; replacing predicted embeddings as well raised it to 0.390. The contact-head correlation gain had a positive paired interval, while the remaining latent-dynamics gain was uncertain.
- Five-step angular lookahead reduced mean orientation error but had lower strict success (11.1% versus 55.6%); paired horizon-effect intervals crossed zero. Finite candidate search and only six independent grasps limit the planning-horizon inference.
- Oracle ranking tests whether the tactile goal assigns good physical actions a low energy even with measured future embeddings. Actual-versus-predicted comparisons expose dynamics/contact approximation effects. The extra actual-contact ranking condition separates those two contributions.
- Compare angular-oracle control with tactile-oracle control to assess the goal objective/representation, and angular five-step with angular one-step to assess lookahead under privileged scoring. These are diagnostics, not a unique causal decomposition of every failure.

## Checks and limits

Source checkpoints, dataset/index, simulator, one-step planner, physical scoring and observation definitions passed hash checks. New encoder tensors remain unchanged. Causal shuffle matching and five-step rollout/gradients/optimization passed validation. All results use held-out physical grasps; no supervised goal-cost head is used.

Paired crossed bootstrap: 10,000 draws over three matched training-seed/physical-repeat labels and six matched grasp clusters; repeated episodes stay within clusters. Angular-oracle repeats reflect simulator variability, not training variability. Exploratory intervals without multiplicity correction.

- There are only three training seeds and six independent physical grasp states.
- Snapshot restoration does not restore PhysX solver caches bitwise; oracle branching inherits this limitation.
- One-step causal pretraining uses 1,500 updates to match its previous correctly conditioned counterpart; multi-step encoder sources are the existing 3,000-update checkpoints.
- The oracle action bank is a finite search, so oracle performance is not a bound over all possible actions. Model-independent angular-oracle seed labels index three physical repeats, not three trained models.

![Causal ablation](causal-planning-figures/causal.png)

![Matched five-step comparison](causal-planning-figures/five-step.png)

![Oracle diagnostic](causal-planning-figures/oracle.png)
