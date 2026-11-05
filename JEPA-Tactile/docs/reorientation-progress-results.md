# Physically grounded tactile reorientation progress experiment

All phases completed in `runs/reorientation-progress-v1/`. Existing pretrained encoders, dynamics models, datasets and prior reports were preserved. The main deployment methods use only original tactile forces, their executed action history and an explicit relative goal command. Simulator orientation is used for offline supervised labels and evaluation. Proprioception is separately marked and is never deployed as tactile-only.

## Main findings

- The combined progress-learning/macro-control pipeline improves the matched legacy success rate from 6.0% to 51.3% for action-conditioned JEPA at horizon 5 with the fixed risk penalty. Original JEPA reaches 55.3%; action conditioning itself is not established as beneficial.
- Supervised progress ranking is strong for every backbone, and an action/goal-only predictor is already strong. Prediction-loss improvements alone are not evidence of representation superiority.
- The tested recurrent memory does not consistently improve physical regret or establish a control-success advantage over current tactile input.
- BC can perform well from a few training demonstrations, but subset sensitivity and non-monotonic curves prevent a clean JEPA sample-efficiency claim.

## Phase 0: preservation, reset audit and correction

The shared dataset, frozen five-backbone checkpoints for seeds 1/2/3, 67 stable grasp snapshots, goal references, original ranking evaluator and CEM controller were inspected. Git base commit, initial dirty status, protected input/model hashes and environment settings are in the protocol/manifest. The existing environment and original model/planner files remain unchanged.

**History-restoration correction:** the original `env.restore(..., warmup=0)` clears `env.history`. A new `restore_causal` helper explicitly copies the snapshot’s genuinely measured history after restoring pose/velocity, without adding control steps or modifying physics. It asserts exact history equality. Earlier branch-based tactile-control results that relied on zero-warmup restoration are not valid causal evidence; initial-state ranking and ordinary continuous-rollout results are separate. Old reports were not overwritten. The new privileged diagnostics use corrected histories.

## Phase 1: counterfactual data and physical distinguishability

The bounded training pilot contains 100 independently restored prefix states from 46 training grasps. There are 20 validation states from 10 grasps, 22 nominal test states from 11 held-out grasps, and 22 states for each unseen cuboid geometry. Each state has 16 shared candidates, two physical repeats, horizons 1/3/5, and labels for +15°/−15° world-Y goals relative to episode reset. One five-step constant-command branch supplies all three endpoint labels; they are not independent trajectories.

Candidates include zero command, ±0.6 individual synergies, small perturbations, broader random commands, and training-only validated reference actions/perturbations. No held-out reference actions enter training or held-out candidate proposals. All negative-progress outcomes are retained. Nominal pilot candidates remain physically retained; unsafe deployment outcomes therefore require the reused risk model or further data.

Progress is **error before − error after** to the fixed requested goal. Model inputs contain only the pre-branch chronological prefix, past executed commands, explicit goal, candidate prefix and horizon. Future force histories and object poses are stored only as outcomes/labels.

| Horizon | Mean actual rotation ° | Best−median progress ° | Best−second progress ° | Replay progress difference p90 ° | Reliable top-action fraction |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.342 | 2.118 | 0.511 | 0.683 | 20.0% |
| 3 | 4.393 | 7.344 | 1.615 | 0.995 | 40.5% |
| 5 | 5.146 | 7.362 | 1.683 | 1.197 | 36.0% |

All training states had at least one retained candidate producing ≥1° rotation at each horizon. Broad action effects exceed replay variation in 80.5%/93.5%/92.0% of state/goal pairs at horizons 1/3/5. Many near-best candidates remain statistically ambiguous. Ranking supervision masks pairs whose outcome difference is below the larger of 0.25° or twice the state/horizon replay-noise estimate. The data-effect gate passed before supervised training.

| Horizon | Retained candidates rotating ≥1° | Negative progress | Progress label p10 / median / p90 ° |
|---:|---:|---:|---:|
| 1 | 56.9% | 51.1% | -1.60 / -0.00 / 1.51 |
| 3 | 85.2% | 52.8% | -5.94 / -0.04 / 5.15 |
| 5 | 86.6% | 53.8% | -6.69 / -0.07 / 5.12 |

The label quantiles pool both signed goals and both physical repeats; they describe label balance, not independent sample counts.

## Phase 2: frozen-feature action-progress models

Each backbone receives the same 100 states, candidates and signed goals. A learned projection maps inputs to 64 dimensions, followed by a shared two-hidden-layer 256-wide MLP. The action input is the ordered five-slot candidate prefix, zero-masked beyond horizon k, with explicit goal and horizon indicators. Training uses 3,000 AdamW updates, learning rate 3e-4, 32 sampled state/goal/horizon groups ×16 actions per batch. Regression and regression-plus-noise-masked-ranking are both tested. Selection uses validation ranking only, with identical search budgets across backbones.

| Backbone | Selected objective | Test Spearman k=1/3/5 | Test regret ° k=1/3/5 |
|---|---|---|---|
| Action JEPA | regression | 0.800 / 0.798 / 0.768 | 0.221 / 0.707 / 1.686 |
| Original JEPA | regression | 0.812 / 0.810 / 0.782 | 0.218 / 0.747 / 1.568 |
| MAE | regression-ranking | 0.806 / 0.812 / 0.780 | 0.223 / 0.817 / 1.697 |
| Raw tactile | regression-ranking | 0.806 / 0.811 / 0.778 | 0.220 / 1.024 / 1.687 |
| Random encoder | regression | 0.813 / 0.813 / 0.783 | 0.222 / 0.777 / 1.499 |
| Actions/goal only | regression | 0.779 / 0.780 / 0.742 | 0.263 / 0.930 / 1.747 |

Zero-command regret is 1.927 / 6.638 / 6.745°; expected random-candidate regret is 1.952 / 6.881 / 7.274°. Constant prediction ties select candidate zero. Qualified tactile models improve over both baselines with positive paired lower bounds, so the ranking-to-control decision gate passed.

| Backbone | Regression h3 regret ° | Regression+ranking h3 regret ° | Clearly separated top-action accuracy at h3 (selected model) |
|---|---:|---:|---:|
| Action JEPA | 0.707 | 0.782 | 80.8% |
| Original JEPA | 0.747 | 0.789 | 79.5% |
| MAE | 0.893 | 0.817 | 83.3% |
| Raw tactile | 0.824 | 1.024 | 75.6% |
| Random encoder | 0.777 | 0.728 | 80.8% |
| Actions/goal only | 0.930 | 0.886 | 78.2% |

### Transfer to unseen cuboid geometries

These are physically measured held-out candidate outcomes, with matched command sets and no OOD fitting or normalization updates. Larger cuboid: [0.05, 0.038, 0.06] m; altered aspect ratio: [0.04, 0.045, 0.05] m. Both retain nominal mass and friction.

| Domain | Backbone | Spearman k=1/3/5 | Regret ° k=1/3/5 |
|---|---|---|---|
| unseen-large | Action JEPA | 0.760 / 0.767 / 0.750 | 0.095 / 0.552 / 1.110 |
| unseen-large | MAE | 0.755 / 0.775 / 0.764 | 0.121 / 0.512 / 1.027 |
| unseen-large | Raw tactile | 0.743 / 0.770 / 0.752 | 0.200 / 0.735 / 1.068 |
| unseen-large | Random encoder | 0.743 / 0.762 / 0.745 | 0.190 / 0.547 / 1.060 |
| unseen-large | Actions/goal only | 0.749 / 0.750 / 0.730 | 0.198 / 0.582 / 1.104 |
| unseen-aspect | Action JEPA | 0.486 / 0.633 / 0.621 | 0.846 / 2.384 / 2.352 |
| unseen-aspect | MAE | 0.501 / 0.647 / 0.639 | 0.853 / 2.309 / 2.092 |
| unseen-aspect | Raw tactile | 0.502 / 0.651 / 0.644 | 0.849 / 2.281 / 2.033 |
| unseen-aspect | Random encoder | 0.522 / 0.657 / 0.653 | 0.807 / 2.203 / 1.839 |
| unseen-aspect | Actions/goal only | 0.463 / 0.613 / 0.597 | 0.897 / 2.285 / 2.361 |

Transfer is useful but weaker on the changed-aspect object. JEPA does not uniformly outperform reconstruction/raw/random alternatives in these ranking tests. Paired backbone intervals for each domain/horizon are in the JSON report.

## Phase 3: causal recurrent memory and robot-state diagnostic

A 64D GRU consumes actual frozen tactile embeddings and previous executed actions. Hidden states reset for each real prefix episode; candidate branches share the same pre-action belief. Ablations isolate longer force history, command history with current tactile only, and both. A separate current-tactile + joint-position/velocity diagnostic is explicitly non-tactile-only. All use the same progress core and supervised examples/budget.

| Formulation | h1/h3/h5 regret ° | Signed reset-relative Y-angle readout MAE ° |
|---|---|---:|
| Current tactile JEPA | 0.221 / 0.707 / 1.686 | 1.178 |
| Longer force only | 0.241 / 0.879 / 1.650 | 1.081 |
| Current tactile + command memory | 0.253 / 0.932 / 1.831 | 0.740 |
| Force + command memory | 0.254 / 0.875 / 1.668 | 0.951 |
| Tactile + proprioception (diagnostic) | 0.219 / 0.797 / 1.660 | 1.312 |

The constant train-mean relative-angle baseline has test MAE 0.989°. This readout concerns signed world-Y change from reset, not the earlier full absolute-orientation probe. Lower auxiliary error does not establish better action selection. Memory did not consistently improve nominal regret; the short-prefix limitation and all paired formulation differences are reported. No proprioception-based controller is labelled tactile-only.

## Phase 4: continuous closed-loop control

Each controller executes exactly 50 physical actions. CEM retains 64 candidates, 3 iterations and 8 elites. Macro horizons hold the selected synergy command for 1, 3 or 5 control steps, then replan; the last partial budget uses one-step actions. The existing contact-risk model is reused with either zero penalty or a fixed 5° weight. No new risk model is trained. Goal commands are explicit +15° reset-relative world-Y rotations; simulator pose never enters a learned controller or its stopping rule.

All ordinary methods share the same initial grasp IDs and controller RNG seeds. Baseline tactile-distance CEM is reevaluated in this reset-relative task, rather than copied from historical 9–11% results. The six physical goal grasps are [0, 22, 26, 37, 51, 61]; 50 episodes/model repeat them.

| Method | Risk weight | Success h1 | Success h3 | Success h5 | h5 final error ° | h5 drops |
|---|---:|---:|---:|---:|---:|---:|
| Action JEPA | 0 | 17.3% | 30.7% | 49.3% | 17.02 | 6.0% |
| Action JEPA | 5 | 16.7% | 31.3% | 51.3% | 11.98 | 1.3% |
| Original JEPA | 0 | 17.3% | 26.7% | 42.0% | 18.22 | 6.0% |
| Original JEPA | 5 | 16.7% | 33.3% | 55.3% | 11.73 | 0.7% |
| MAE | 0 | 21.3% | 30.7% | 12.7% | 20.69 | 6.7% |
| MAE | 5 | 21.3% | 41.3% | 24.0% | 17.17 | 0.7% |
| Raw tactile | 0 | 18.7% | 26.7% | 14.0% | 21.96 | 0.7% |
| Raw tactile | 5 | 16.7% | 33.3% | 28.7% | 15.40 | 0.7% |
| Random encoder | 0 | 17.3% | 26.0% | 28.7% | 16.26 | 6.0% |
| Random encoder | 5 | 16.0% | 26.7% | 35.3% | 14.92 | 1.3% |
| JEPA + full GRU | 0 | 16.0% | 31.3% | 33.3% | 18.06 | 6.0% |
| JEPA + full GRU | 5 | 18.0% | 28.0% | 42.7% | 10.82 | 1.3% |
| Action/goal only | 0 | 17.3% | 26.7% | 28.7% | 10.85 | 0.7% |

Matched legacy one-step tactile-distance CEM: 6.0% success, 18.46° final error. The macro comparison changes both forecast duration and action persistence; the combined intervention must not be described as a pure cost-only or pure forecasting-horizon ablation.

Primary paired differences for action-JEPA h5/risk5 (new minus comparator), 95% exploratory intervals:

| Comparator | Success Δpp | Final-error Δ° |
|---|---:|---:|
| legacy | +45.333 [+16.026, +75.694] | -6.478 [-13.469, +3.666] |
| mae--current__h5__risk5.0 | +27.333 [-4.575, +63.889] | -5.193 [-12.013, -0.856] |
| raw--current__h5__risk5.0 | +22.667 [-12.667, +59.028] | -3.423 [-8.451, -0.314] |
| random--current__h5__risk5.0 | +16.000 [+1.307, +36.111] | -2.934 [-8.068, -0.702] |
| jepa--current__h5__risk5.0 | -4.000 [-14.583, +3.268] | +0.254 [-0.826, +1.806] |
| action-k1--memory-full__h5__risk5.0 | +8.667 [-2.041, +27.781] | +1.161 [-3.608, +10.923] |

The success gain over the legacy pipeline is supported in this pilot. Mean success is higher than MAE/raw at h5, but their paired success intervals include zero; final-error differences favour action-JEPA. Original JEPA has the higher h5 success point estimate, with an uncertain paired difference; the h3 ordering also differs. A universal or action-conditioning-specific JEPA superiority claim is not supported.

### Corrected-history privileged diagnostics

These are separately reported snapshot branch-and-execute diagnostics with extra simulator queries. They are not tactile-only deployment results or a clean comparison with continuous rollouts. All restore genuine snapshot histories.

| Selector | Horizon | Success | Final error ° |
|---|---:|---:|---:|
| actual-future-tactile | 1 | 0.0% | 20.98 |
| physical-angular | 1 | 88.9% | 2.48 |
| predicted-future-tactile | 1 | 11.1% | 16.97 |
| physical-angular | 3 | 83.3% | 3.06 |
| physical-angular | 5 | 77.8% | 3.14 |

The corrected actual-future-tactile diagnostic still has 0% success under its measured-contact objective. This is new valid evidence under the corrected history path, not validation of the old broken implementation. The hard measured-contact term differs from the predicted soft term, so the result does not isolate Euclidean embedding distance alone. The physical angular oracle also uses a stronger CEM candidate search than the historical 32-action oracle; its higher success is not attributable solely to the history fix.

## Phase 5: reference BC, subset sensitivity and corrections

The existing reference archive stored final tactile histories and validated constant actions, not full BC episodes. Training-only actions were replayed for 25 steps and accepted only when the +15° goal finished within 5° without physical loss. There are 19 unique successful training-grasp trajectories (475 action-labelled frames). Student inputs exclude pose, joint state, grasp ID and timestep. Small policies share a 64D projection and identical two-hidden-layer 128-wide core; all train for 2,000 updates at 3e-4, batch 128, with no test checkpoint selection.

The fixed-subset pilot was non-monotonic. An exploratory fixed-RNG resampling check repeats nested 4/8-demo subsets across the three training seeds, shared across all backbones; the full budget uses the common 19-demo pool. The training-demo mean action is an essential state-blind baseline. Pilot results remain available separately.

| Backbone | 4 demos success | 8 demos success | 19 demos success | 19-demo final error ° |
|---|---:|---:|---:|---:|
| Action JEPA | 17.3% | 51.3% | 29.3% | 11.23 |
| MAE | 16.0% | 58.7% | 42.7% | 18.82 |
| Raw tactile | 16.0% | 56.0% | 46.7% | 24.49 |
| Training-demo mean action | 24.7% | 10.0% | 11.3% | 18.48 |

No clean JEPA BC sample-efficiency advantage emerges. At eight demos, all learned policies beat the mean-action point estimate substantially; MAE/raw often match or exceed JEPA success. More demonstrations are not uniformly better in this restricted, heterogeneous teacher pool. This is a limitation of the study, not evidence that extra data generally harms learning.

The fixed seed-1 full-budget JEPA student supplied 76 training-only visited states at steps 5/10/15/20. A privileged measured angular selector labelled candidate actions, preferring continuation when alternatives were tied within 1.365°. It changed 18 actions. The same correction set is shared by all backbones; augmented training uses 50/50 original/corrective minibatches and the same 2,000 updates. Labels are local action corrections, not certified successful full recovery trajectories.

| Backbone | Reference-only success | Corrected success | Reference-only error ° | Corrected error ° |
|---|---:|---:|---:|---:|
| Action JEPA | 29.3% | 21.3% | 11.23 | 11.17 |
| MAE | 42.7% | 40.7% | 18.82 | 12.21 |
| Raw tactile | 46.7% | 39.3% | 24.49 | 15.22 |

Corrections reduce some large-angle failures but do not improve endpoint success in the point estimates. BC versus progress CEM is not an equal-supervision-budget algorithm comparison: progress uses counterfactual outcomes across 46 training grasps, while reference BC covers 19 valid teacher grasps. All paired BC/mean-action/CEM/correction intervals are in the JSON report.

## Checks, reproducibility and scope

Automatic checks cover grasp isolation, temporal overlap and previous-action alignment, progress sign/rotation convention, exact pre-branch measured-history restoration, state restoration tolerance, candidate duration prefixes, future-input masking, GRU resets/order independence, frozen encoder hashes, identical candidate data/core initialization/budgets, online-versus-training recurrent inference, teacher-only training splits and physical endpoint/drop criteria. All three-seed experiments followed a four-state simulator and three-update end-to-end smoke test.

10,000 paired crossed resamples over three training seeds and six matched grasp clusters; episode repeats stay inside their grasp cluster. Exploratory intervals, no multiplicity correction.

- The nominal ranking test has 11 independent grasp configurations; continuous control has six valid tactile-reference goal grasps, reused across model conditions. Thousands of repeated episodes are not thousands of independent grasps.
- The held-out grasps have been used in iterative development. Intervals are exploratory, not a fresh external confirmation; no multiplicity correction.
- Macro horizon changes both predicted action duration and command persistence/replanning frequency. It does not isolate forecasting horizon alone. All methods execute exactly 50 physical control actions.
- GRU training prefixes contain 0, 6 or 12 executed actions; continuous recurrent control extrapolates beyond that prefix length. No general claim that longer memory cannot help is justified.
- The relative-angle readout estimates signed world-Y rotation from reset, not full absolute 3D orientation. Its small error must be compared with the constant-angle baseline.
- OOD tests cover two cuboid geometries at fixed mass/friction, and measure counterfactual ranking/readout transfer. Closed-loop and BC results are nominal-object results.
- Raw tactile has a larger trainable input projection. Downstream core widths and initialization, candidate data, updates, minibatches and validation rules are matched.
- With risk enabled, every progress backbone shares the same existing action-JEPA contact-risk module. No-risk results remove this shared auxiliary representation.
- Privileged oracle runs have extra simulator forward queries and use snapshot branch-and-execute rather than ordinary continuous deployment. Corrected history restoration does not restore PhysX caches bitwise.
- The actual-future-tactile oracle uses a hard measured-contact term; the predicted version uses a soft predicted term. Their difference is not an embedding-only causal ablation.
- Only 19 unique training grasps have validated positive-goal reference demonstrations; no negative-goal demonstrations.
- References are constant synergy commands; heterogeneous but successful teacher styles can make MSE imitation non-monotonic with demonstration count.
- Progress models use counterfactual labels on 46 training grasps, whereas BC uses the restricted 19-grasp teacher pool; BC-versus-CEM is not an equal-label-budget algorithm comparison.
- Three subset/training seeds and six held-out physical grasps provide limited precision.
- Corrective labels optimize local angular outcomes, not certified full successful recovery trajectories.

No experiment phase was omitted. The bounded pilot was sufficient to pass the specified ranking gate and proceed to control; no larger counterfactual training set was silently introduced. BC subset sensitivity and train-only corrections were additional documented Phase-5 diagnostics. No JEPA pretraining was rerun.

Reproduction commands and artifact locations: [protocol](reorientation-progress-protocol.md). The run contains the initial protocol, source/model/data hashes, package/GPU versions, per-model metrics, predictions, full ordinary-control state/action trajectories, and a source snapshot.

The [final audit](../runs/reorientation-progress-v1/final-audit.json) independently recomputed physical success/drop outcomes for all 9,150 ordinary rollouts, checked all 114 new learned heads, and verified that all 15 original checkpoints and ten protected inputs are unchanged. See the separate [branch-history erratum](branch-history-erratum.md).

![action-effect-audit](reorientation-progress-figures/action-effect-audit.png)

![progress-ranking-transfer](reorientation-progress-figures/progress-ranking-transfer.png)

![memory-ablation](reorientation-progress-figures/memory-ablation.png)

![closed-loop-control](reorientation-progress-figures/closed-loop-control.png)

![bc-sample-efficiency](reorientation-progress-figures/bc-sample-efficiency.png)

![trajectory-diagnostics](reorientation-progress-figures/trajectory-diagnostics.png)
