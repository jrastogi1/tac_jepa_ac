# Supervised orientation, goal-cost and contact-event diagnostics

Completed as concurrent training/evaluation streams with three seeds. Existing encoder and dynamics checkpoints were frozen and remain unchanged. All heads consume only tactile-derived features (plus candidate actions for event prediction) at inference. Simulator orientation/contact kinematics are training or evaluation labels only.

## A. Is orientation available in tactile observations?

Linear ridge and small nonlinear probes predict absolute object rotation using a continuous 6D target and SO(3) geodesic evaluation. Training uses 20,000 nominal transitions. Validation selects probe checkpoints and ridge regularization. Test grasp IDs are disjoint from training, including on both unseen cuboid geometries. The train-mean rotation baseline detects performance due to orientation priors. The nonlinear 32D-feature probe has 12,870 parameters; raw-force probe has 70,214 parameters, so raw comparisons also differ in probe capacity.

| Domain | Probe input | MLP mean error ° | Linear mean error ° | Constant mean error ° | MLP error on contact-rich ° | MLP ≤5° on contact-rich |
|---|---|---:|---:|---:|---:|---:|
| nominal | jepa | 13.03 | 17.76 | 30.76 | 10.46 | 24.7% |
| nominal | action-k1 | 13.18 | 17.66 | 30.76 | 10.82 | 21.3% |
| nominal | mae | 14.42 | 21.17 | 30.76 | 9.99 | 30.6% |
| nominal | raw | 12.94 | 23.42 | 30.76 | 9.44 | 41.8% |
| unseen-large | jepa | 20.43 | 22.80 | 32.77 | 21.28 | 9.7% |
| unseen-large | action-k1 | 20.52 | 22.94 | 32.77 | 21.46 | 9.1% |
| unseen-large | mae | 21.19 | 24.94 | 32.77 | 21.58 | 9.7% |
| unseen-large | raw | 22.85 | 28.60 | 32.77 | 23.61 | 11.2% |
| unseen-aspect | jepa | 21.03 | 24.71 | 28.45 | 11.63 | 22.1% |
| unseen-aspect | action-k1 | 21.36 | 25.34 | 28.45 | 11.63 | 22.5% |
| unseen-aspect | mae | 21.99 | 24.10 | 28.45 | 11.52 | 21.1% |
| unseen-aspect | raw | 21.56 | 23.78 | 28.45 | 11.82 | 20.8% |

The contact-rich subset requires at least two fingers above 0.05 N; all-transition results include unsupported/lost-object histories. Both are reported to avoid mistaking missing contact for purely encoder failure.

| Domain | Test histories | Distinct grasp IDs | Contact-rich histories |
|---|---:|---:|---:|
| nominal | 4000 | 11 | 1773 |
| unseen-large | 2000 | 10 | 1342 |
| unseen-aspect | 2000 | 10 | 515 |

Paired constant-minus-MLP mean-error improvement (positive favors the probe), all transitions:

| Domain | Representation | Improvement ° [95% interval] |
|---|---|---:|
| nominal | jepa | +17.73 [+11.07, +25.43] |
| nominal | action-k1 | +17.58 [+10.96, +25.21] |
| nominal | mae | +16.34 [+9.77, +23.93] |
| nominal | raw | +17.82 [+11.43, +25.09] |
| unseen-large | jepa | +12.34 [+4.15, +20.96] |
| unseen-large | action-k1 | +12.25 [+4.05, +20.90] |
| unseen-large | mae | +11.59 [+3.52, +19.87] |
| unseen-large | raw | +9.93 [+3.14, +17.69] |
| unseen-aspect | jepa | +7.42 [-0.11, +15.14] |
| unseen-aspect | action-k1 | +7.09 [-1.01, +15.26] |
| unseen-aspect | mae | +6.46 [-1.65, +15.26] |
| unseen-aspect | raw | +6.89 [+0.31, +13.13] |

## B. Does an angular goal-cost head fix planning?

A symmetric 20,737-parameter head predicts angular distance from frozen action-k1 embeddings. Training pairs use nominal training grasp histories only, with within-grasp/cross-grasp pairs and self pairs. It receives 3,000 AdamW updates at 3e-4, batch 512. Validation MAE selects the checkpoint. A train-only affine angular calibration of latent squared distance and a train-mean angular prediction provide prediction baselines. No OOD fitting or calibration occurs.

| Held-out domain | Angular-head MAE ° | Calibrated latent-distance MAE ° | Constant-angle MAE ° |
|---|---:|---:|---:|
| nominal | 10.29 | 19.02 | 23.33 |
| unseen-large | 13.18 | 13.89 | 19.89 |
| unseen-aspect | 14.95 | 19.78 | 24.84 |

Candidate-head accuracy is measured separately on the same 64 actual actions at each of six physical grasp states. The true target angle uses the recorded tactile goal’s actual orientation; physical success/ranking use the original nominal goal orientation. Their small reference mismatch is saved in the ranking metadata.

| Candidate estimator | Angular MAE ° | Within-grasp action-ranking Spearman |
|---|---:|---:|
| constant_15_degree_task_prior | 1.86 | 0.00 |
| head_on_actual_next_embedding | 3.39 | 0.19 |
| head_on_predicted_next_embedding | 3.72 | 0.28 |

### Primary cost-only comparison: original continuous-rollout pipeline

This is the clean causal cost-head comparison: the original simulator/controller rollout path is reused with encoder, dynamics, predicted contact term and CEM fixed. Only the latent goal-distance term is replaced. There are 50 matched episodes per model and seed (300 episodes total), with no per-decision simulator state restores. Ranking uses the existing 32 common actions per grasp and three physical repeats.

| Cost | Ranking Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ |
|---|---:|---:|---:|---:|
| latent_distance | 0.29 | 3.05 | 10.7% | 15.67 |
| learned_orientation_cost | 0.29 | 3.06 | 7.3% | 24.80 |

Learned minus latent cost, paired 95% intervals:

| Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° |
|---:|---:|---:|---:|
| -0.001 [-0.069, +0.054] | +0.006 [-1.490, +1.700] | -3.333 [-13.892, +6.918] | +9.123 [-1.423, +28.126] |

### Separate matched branch/execute angular-oracle diagnostic


CEM settings are fixed at 64 candidates, 3 iterations, 8 elites, one-step planning and 50 actual actions. Each condition runs once on each of six distinct grasp states for every seed (18 episodes per condition). All use the same branch/execute protocol with zero extra policy warmup. The learned-head objective is predicted degrees /15 plus the unchanged predicted contact penalty (weight 2). Encoder, dynamics and contact-head weights are identical across B conditions.

| Cost condition | Physical ranking Spearman ↑ | Physical regret ° ↓ | CEM success ↑ | CEM final error ° ↓ |
|---|---:|---:|---:|---:|
| latent_distance | 0.30 | 2.62 | 0.0% | 19.40 |
| learned_orientation_cost | 0.29 | 2.88 | 0.0% | 20.23 |
| angular_oracle_fixed_contact | 0.73 | 0.44 | 55.6% | 9.33 |

The angular oracle retains the same predicted contact penalty and CEM settings but uses actual simulator next orientations. It therefore has privileged forward-outcome information; only latent versus learned cost is a pure cost-head ablation with learned dynamics held fixed.

Paired differences (new minus comparator), 95% intervals:

| Comparison | Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° |
|---|---:|---:|---:|---:|
| learned_orientation_cost minus latent_distance | -0.007 [-0.094, +0.065] | +0.257 [-1.361, +1.427] | +0.000 [+0.000, +0.000] | +0.829 [-5.251, +5.401] |
| angular_oracle_fixed_contact minus latent_distance | +0.426 [+0.245, +0.721] | -2.180 [-4.548, -0.217] | +55.556 [+16.667, +88.889] | -10.076 [-17.830, -3.507] |

## C. Predict contact-loss events, measured slip and instability

A separate nominal dataset records actual object/hand relative tangential rigid-body velocity at loaded contact points (normal load >0.05 N). Slip is tangential speed >0.02 m/s at any such point. This handles rotation-induced point velocity instead of labelling all object motion as slip. The contact points/velocities are offline labels, never policy inputs. The original normal-force observation remains 10×16×3 and all physical parameters are unchanged. The measured-label collection reproduced every original force history, action, grasp/episode/split ID and object pose exactly. The legacy retained flags encoded contact support; this experiment replaces them with physical position-based retention labels for instability. Contact-point positions are averaged per body pair, so microscopic patch stick/slip is not resolved.

The 13,187-parameter event head takes frozen current latent plus the proposed four synergies and predicts three next-step risks. Contact-loss onset evaluation restricts current states to at least two contacting fingers. Slip uses measured tangential sliding; instability is loss of physical retention or >0.10 m/s translation with fewer than two contacts. Weighted training emphasizes supported states and positive events. Validation selects by mean event AP; validation-only Platt scaling calibrates risks. Both old and new heads receive separate validation-only F2 thresholds for precision/recall comparison.

| Event | Predictor | Test positives / examples | Precision | Recall | AP |
|---|---|---:|---:|---:|---:|
| contact_loss_onset | original_contact_head | 147 / 1773 | 0.483 | 0.460 | 0.46 |
| contact_loss_onset | new_event_head | 147 / 1773 | 0.450 | 0.637 | 0.52 |
| grasp_instability | original_contact_head | 389 / 4000 | 0.148 | 0.870 | 0.11 |
| grasp_instability | new_event_head | 389 / 4000 | 0.282 | 0.661 | 0.36 |
| measured_tangential_slip | original_contact_head | 454 / 4000 | 0.111 | 0.879 | 0.08 |
| measured_tangential_slip | new_event_head | 454 / 4000 | 0.155 | 0.944 | 0.26 |
| physical_retention_loss_onset | original_contact_head | 3 / 3915 | 0.001 | 0.667 | 0.00 |
| physical_retention_loss_onset | new_event_head | 3 / 3915 | 0.002 | 0.333 | 0.00 |

The additional physical-retention-loss onset row excludes already-lost states, so persistent failures cannot inflate this event forecast. Each baseline receives its own validation-only onset threshold.


Physical action ranking reuses exactly the same measured candidates and outcomes as B. Encoder, dynamics, latent-distance goal, candidate actions and physics remain fixed; only the contact term changes. The new term is 2×the largest calibrated risk among contact loss, measured slip and instability. The no-contact condition is essential because some contact changes/sliding can support successful reorientation.

| Contact penalty | Spearman ↑ | Regret ° ↓ |
|---|---:|---:|
| measured_event_penalty | 0.30 | 2.34 |
| no_contact_penalty | 0.46 | 1.73 |
| original_contact_penalty | 0.30 | 2.62 |

Paired ranking effects, 95% intervals:

| Comparison | Spearman Δ | Regret Δ° |
|---|---:|---:|
| measured_event_penalty minus original_contact_penalty | +0.003 [-0.194, +0.143] | -0.282 [-2.244, +1.311] |
| measured_event_penalty minus no_contact_penalty | -0.153 [-0.350, +0.016] | +0.609 [-0.328, +2.026] |
| no_contact_penalty minus original_contact_penalty | +0.157 [-0.021, +0.357] | -0.891 [-2.980, +0.526] |

## Interpretation and limits

- Orientation readouts clearly improve over a constant rotation on nominal held-out grasps, but mean errors remain above the 5-degree control tolerance and increase on unseen geometries. This is evidence of orientation information with limited demonstrated precision/generalization, not proof that no better decoder can exist.
- The learned head improves global held-out pair regression but its physical-candidate MAE (3.39 degrees) is worse than the 15-degree task-prior baseline (1.86 degrees). In the clean continuous comparison, success is 10.7% with latent distance versus 7.3% with learned cost; paired uncertainty does not establish an improvement.
- The event head improves held-out contact-onset, measured-slip and instability AP, but changing the penalty produces nearly unchanged physical ranking (0.299 original versus 0.302 measured-event penalty). The no-penalty condition has the best point estimate (0.456), with wide paired intervals. Forecasting a contact event and assigning it the correct task cost remain separate problems.

- Probe errors should be compared with the constant-rotation baseline and the 5° task tolerance. Evidence of orientation information is distinct from reliable fine orientation prediction, especially on unseen geometries. Finite probe failure cannot prove information-theoretic insufficiency.
- The cost head must improve candidate ordering as well as average angle MAE. A useful global regression fit does not guarantee discrimination among nearby physical actions. The fixed-dynamics physical results determine whether the cost replacement helps control.
- Event AP/precision/recall measure forecasting. Physical ranking determines whether treating these events as penalties helps reorientation; predicting sliding well does not imply that all sliding should be penalized.

Means and sample SD across three training seeds; paired physical/probe intervals use 10,000 crossed resamples over seed labels and matched grasp clusters. Repeated histories are clustered by grasp, not treated as independent. Exploratory intervals, no multiplicity correction.

- Latent versus learned cost is a pure cost-head replacement. The privileged angular oracle measures actual next simulator orientation, so it additionally has privileged forward outcome information; it is a diagnostic ceiling, not a pure learned-dynamics cost-head ablation. All three CEM controls use the same state-branching/execution protocol; PhysX caches are not restored bitwise.
- Unseen objects are two new cuboid geometries of the same shape family, not unseen object categories.
- Finite linear/MLP probe performance does not prove that all orientation information is absent.
- Three seeds, eleven offline test grasp IDs, and six valid physical goal grasps limit uncertainty estimates.
- Measured slip uses rigid-body tangential velocity at averaged loaded pair contact points; it does not identify separate microscopic stick/slip states within a contact patch.
- Only three physical retention-loss onsets occurred in the held-out event test; reliable drop-onset forecasting cannot be established from that support.
- No physical retention loss occurred among the 384 initial-state one-step ranking candidates; that benchmark tests angular ordering, not demonstrated drop prevention.
- The first OOD collection used a different grasp-split seed; a split audit rejected it. It was recollected with seed 1200 before any OOD results were accepted.

![Orientation probes](supervised-diagnostic-figures/orientation-probes.png)

![Planning costs](supervised-diagnostic-figures/planning-cost.png)

![Contact events](supervised-diagnostic-figures/contact-events.png)
