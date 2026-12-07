# R-LeWM full-vision diagnosis and stop report

**December 5, 2026 · Tactile-JEPA**

## Outcome

R-LeWM production training was stopped at its **9,000-update checkpoint**. Its sampled one-step latent loss had improved, but the physical validation showed **90.0° mean accumulated rotation error**, **1.59% of estimates within 5°**, and **18.10° eight-decision motion error** against **4.49° for zero-motion persistence**. Those measurements ruled out advancing to production CEM evaluation.

The diagnostic campaign found two separate bottlenecks. The recorded sensory inputs support much better orientation estimates than the original recurrent LeWM learned. On a paired development sample, a supervised world-pose readout achieved **5.22° mean absolute error** after an action-diverse refit. In live control, adding confidence-gated visual geometry to the readout raised the frozen motor's terminal success from **2/8 to 4/8**, including **2/4 exact half-turns**. That demonstrates some useful sensor-based control, and the result remains below the threshold for a full-vision teacher.

Action prediction remains a separate problem. The best privileged motion-history probe beat both persistence and action shuffling on active turns. The joint LeWM pilot and the matched-action LeWM fine-tuning pilot still selected worse candidates than random selection in real simulation. **No production training resumed. No visual masking began.** [Original run validation](/fs/nexus-scratch/shane10j/rotation-supervised-lewm/offline/validation-09000.json) · [Sensor rollout](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/sensor-rollout-gated/complete.json) · [Matched-action results](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/action-effects-early/complete.json)

![Three panels show the original validation errors, native motor sensitivity to orientation bias, and terminal success and retention for the matched sensor rollout variants.](r-lewm-diagnostics-figures/diagnostic-summary.png)

## Original task and stopped run

The task is arbitrary-angle, arbitrary-axis reorientation of the stock 72 mm cube in the Allegro hand. An episode lasts up to 600 decisions at 30 Hz, with a 5° terminal SO(3) tolerance and the native drop and excursion criteria. Exact half-turns are part of the task. Rotation errors below are full SO(3) errors unless stated otherwise. The simulator physics, actuator interface, episode horizon, and success tolerance stayed fixed.

R-LeWM combined two 128 × 128 RGB views, F6 tactile, measured joint positions and velocities, and the previously executed actuator command. It used a shared ViT-Tiny, a causal multimodal GRU, a 192-dimensional latent, and a causal action-conditioned Transformer with an eight-decision context. The objective combined end-to-end next-latent prediction, SIGReg, supervised physical heads for encoded and predicted states, and multi-step imagined rollouts. The intended controller used CEM with 256 candidates, four refinements, 32 elites, and an eight-decision horizon built from four two-decision action knots. The registered online-adaptation campaign was downstream of physical and candidate-ranking gates. The design adapted action conditioning and SIGReg from the pinned LeWorldModel implementation. [Official source revision](https://github.com/lucas-maes/le-wm/commit/82d99d120c196eb49f103f84b822975781f48025)

The original Stage 1 bank contained 2,048 episodes and 1,212,386 decisions. A separate collection on two A4000s added 512 action-diverse episodes and 201,556 decisions, including 213 native failures. The additional bank used independent reset groups and a 384/64/64 train/validation/test split. Actual post-failure observations were unavailable, so failure supervision used the imagined arrival while observation-dependent state losses excluded that missing arrival.

The two-GPU production job ran its numerical checks and pilots. A validation startup error at update 1,000 was corrected, and the resumed job was cancelled on request at update 9,000. Nine periodic validation passes completed. The fixed subset contained 24 original and eight action-diverse episodes. It had zero native failures, so it supplied no estimate of failure discrimination in production. No final full-validation or historical held-out production sweep was reached. [Implementation](../scripts/rotation_supervised_lewm/README.md) · [Original configuration](/fs/nexus-scratch/shane10j/rotation-supervised-lewm/resolved.json) · [Data summary](/fs/nexus-scratch/shane10j/rotation-supervised-lewm/data-summary.json) · [Production training log](/fs/nexus-scratch/shane10j/rotation-supervised-lewm/offline/loss.jsonl)

| Production validation | Step 1,000 | Step 5,000 | Step 9,000 |
|---|---:|---:|---:|
| Accumulated rotation mean | 97.32° | 99.16° | 90.03° |
| Accumulated rotation median | 112.45° | 101.30° | 79.81° |
| Accumulated rotation p90 | 172.47° | 173.20° | 168.82° |
| Eight-step relative rotation mean | 19.93° | 14.48° | 18.10° |
| Eight-step zero-motion mean | 4.49° | 4.49° | 4.49° |

At the stop checkpoint, position RMSE was 5.70 mm, excursion RMSE 10.28 mm, incremental rotation mean error 1.52°, and one-step latent MSE 0.0318. Recorded versus shuffled actions gave 93.13° versus 93.25° one-step accumulated rotation error. The small incremental angle and declining latent loss did not translate to useful accumulated orientation or eight-step motion prediction. The registered gate called for accumulated median ≤10°, p90 ≤25°, better relative prediction than zero motion, a benefit from recorded actions, median matched-state Spearman ≥0.4, better candidate selection than random, failure discrimination, and numerical and information-isolation checks. [Step 9,000 metrics](/fs/nexus-scratch/shane10j/rotation-supervised-lewm/offline/validation-09000.json)

## Perception and motor-control diagnostics

### The native motor is sensitive to pose error

The fixed B2-native motor was replayed on paired resets with controlled orientation bias. This isolated the effect of cube orientation input while the other native state fields remained accurate. The bias was applied consistently to the absolute orientation and goal-relative quaternion.

| Injected orientation bias | Terminal successes | Success |
|---|---:|---:|
| 0° | 121/128 | 94.5% |
| 5° | 52/128 | 40.6% |
| 15° | 0/128 | 0% |
| 30° | 0/128 | 0% |

This is strong evidence that the simulator and motor can perform the task with accurate state and that a pose estimate useful for coarse reorientation can still be inadequate for finishing within 5°. It does not isolate sensitivity to translational or velocity errors. [Bias sweep and per-episode outcomes](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/teacher/complete.json)

### The stock RGB views contain usable orientation information

Two supervised probes used the same Stage 1 samples and multimodal inputs. A framewise absolute-pose head composed its two predicted endpoints for relative motion. A second probe predicted the relative rotation directly from a pair. At update 800 on 3,034 validation pairs, the absolute composition achieved **5.50° mean relative error** and **8.57° on moving pairs**. The direct pair model gave **12.20° overall** and **21.25° on moving pairs**. Zero motion gave **16.52° overall** and **31.72° on moving pairs**. Shuffling RGB while preserving the other modalities raised the absolute model's overall relative error to **12.99°**, supporting its use of vision.

A subsequent action-diverse refit improved mean absolute orientation error from **8.26° to 5.22°** on the same 40 development episodes, and moving-pair error from **9.85° to 6.56°**. These are short-window or framewise measurements. They do not measure the terminal accuracy of an episode-long controller. [Absolute probe](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/absolute/complete.json) · [Relative probe](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/relative/complete.json) · [Paired prior comparison](../runs/r-lewm-diagnostics/paired-prior-validation.json)

The geometry audit exposed a concrete visual failure mode. The cube has bright colored faces, and the fingers also carry darker green pixels. A hue-only mask therefore included hand pixels. Rejecting dim pixels, using boundaries between stock face colors and the background, and initializing the solver from the learned pose estimate improved the geometric fit. The refined RGB-only measurement reached **9.60° median reset-relative error** and **35.70° p90** on 216 sampled frames. The heavy tail matters for control. In the first live diagnostic, roughly 47% of active frames had a fit residual at most 0.008. Among those frames, median absolute pose error was 0.38°, and about 2% exceeded 10°. These descriptive figures include consecutive, correlated frames. The confidence cutoff was chosen on that same small development set. [Hue and lighting audit](../runs/r-lewm-diagnostics/rgb-geometry-refined/complete.json)

### Sensor-only closed-loop rollout

These tests use the existing frozen motor weights as a readout. They supply permitted hand kinematics and replace cube pose, position, velocity, goal orientation, and dwell inputs with sensory estimates or quantities derived from them. The desired absolute goal is constructed from the estimated reset pose and the requested relative goal. True cube state is used only to score the rollout. The controller here is a perception diagnostic for the eventual vision teacher. It is separate from the LeWM-CEM controller.

| Variant on the same eight goals | Terminal success | Exact half-turns | Retention | Median terminal error |
|---|---:|---:|---:|---:|
| Initial learned prior plus geometry | 2/8 | 0/4 | 4/8 | 68.82° |
| Diverse prior plus continuity | 1/8 | 0/4 | 5/8 | 100.90° |
| Two-view confidence gate | 4/8 | 2/4 | 7/8 | 5.35° |
| Four-view confidence gate | 3/8 | 1/4 | 4/8 | 27.83° |
| Learned position fallback | 3/8 | 1/4 | 8/8 | 5.54° |

The two-view gate used the geometric solution when its fitting residual was low and a bounded update toward the learned estimate when it was high. It produced two terminal near misses at 6.0° and 7.2°. The 50% success rate came from eight development episodes with a 95% Wilson interval of roughly 22–78%. Four views were tested as an observation change only. They did not consistently improve control in this pilot. The missed turns also exposed translation error. The retained 6.0° half-turn had a median position error of about 16 mm, versus about 0.2 mm on the cleanest successful mixed-axis trajectory. This motivated the position fallback, a readout of palm-relative translation from frozen sensory features. It achieved 8.24 mm held-out Euclidean position RMSE and 6.13 mm median error on its development sample. [Two-view trajectories](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/sensor-rollout-gated/complete.json) · [Four-view trajectories](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/sensor-rollout-four-view/complete.json) · [Learned position validation](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/position/complete.json)

## Dynamics and planning diagnostics

![Eight-step prediction errors for privileged and sensor-derived motion histories and actual candidate selection costs before and after matched-action training.](r-lewm-diagnostics-figures/dynamics-diagnostics.png)

| Diagnostic | Main result | Interpretation |
|---|---|---|
| Pose-anchored joint LeWM, 600 updates | Median reset-relative error went from 7.59° to 16.46°. Eight-step error was 10.17° versus 5.37° persistence. | Joint adaptation degraded a useful pose anchor. |
| Real matched-candidate test of the joint pilot | Only 20 of 64 starts matched sufficiently. Median within-start Spearman was −0.278. Learned selection cost 0.691 versus random 0.663. | Candidate ranking failed. The sample was also too small to qualify the model. |
| Early matched-action test with a frozen pose anchor | 55 reproducible held-out starts. Mean action-effect error was 17.16° recorded, 18.34° shuffled, and 14.67° zero motion. Median Spearman improved from −0.624 to −0.284. Learned choice cost 0.792 versus random 0.695. | Action information entered the model, but the learned action effects still failed the persistence and selection gates. |
| Motion-focused frozen-pose LeWM, 450 updates | Mean reset-relative error stayed at 5.94°. Eight-step error was 22.81° versus 18.93° persistence. | Isolating the turn phase and preserving pose did not by themselves fix the predictive model. |
| Explicit motion history using true simulator state | On moving windows, the residual predictor gave 23.90° error versus 30.92° shuffled, 30.16° zero motion, and 49.16° angular extrapolation. | A positive action-prediction diagnostic with privileged inputs. |
| Same motion-history test with a sensor-derived state | On moving windows, recorded actions gave 26.87° eight-step error versus 32.23° shuffled, 30.38° zero motion, and 50.93° angular extrapolation. Across all windows the model gave 17.55° versus 16.88° zero motion. | The gain survives using sensor-derived state on active turns. Quiet windows erase the aggregate advantage. |

The matched-action study replayed the same reset and action prefix and measured whether the resulting physical starts agreed. Exact matching became rare after contact-rich prefixes. The early-state branch collected additional independent resets and required a duplicate hold action to reproduce its endpoint. This was enough to evaluate the local action signal. It did not establish reliable state branching deep into a manipulation episode. Costs and Spearman scores are computed within matched candidate sets, with actual simulator outcomes defining the comparison.

The training distribution also matters. In broad native-expert training episodes, the first 120 decisions did most of the turning. Among 459 early eight-step windows starting more than 20° from goal, the median **goal progress was 21.95°** and median **physical rotation was 39.85°**. Later there were only 14 sampled windows still more than 20° from the goal. Periodic production validation pooled early and quiet windows, so its low persistence baseline largely describes a different mixture from the active reorientation that CEM needs to predict. Active-turn errors and matched action effects should both be reported for future models. [Native motion audit](../runs/r-lewm-diagnostics/native-horizon.json) · [Joint pilot gate](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/grounded/decision.json) · [Early intervention test](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/action-effects-early/complete.json) · [Active-turn LeWM metrics](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/motion-focused/validation-0450.json) · [Privileged motion-history probe](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/motion-oracle/complete.json) · [Sensor-only motion-history probe](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/motion-sensory/complete.json)

The last two probes used a small direct residual predictor as a diagnostic, with action commands, recent angular history, tactile measurements, and hand kinematics. In the sensor-only variant, pose and translation came from the learned RGB, tactile, and proprioceptive features, and future true rotation appeared only in training targets and scoring. On windows with ≥30° of true motion, the sensory model scored 42.64° versus 51.33° shuffled and 56.85° zero motion. The privileged and sensor variants used different subsampling and training-set sizes. Their scores are useful against their own controls, and their absolute gap does not isolate the cost of removing privileged measurements. Action shuffling on observational data measures a predictive dependence. It does not establish reliable candidate ranking in simulation.

## Decision and implications

1. **Preserve the proven pose signal.** Separate estimated absolute pose from the learned recurrent dynamics channels. Compose the observation-derived reset reference at inference. The joint pilot shows why every end-to-end update should be checked against the frozen sensory pose baseline.
2. **Evaluate prediction where control needs it.** Sample active turns, exact half-turns, drops, and quiet periods explicitly. Compare physically repeatable alternatives at several phases of contact and reorientation. Report the population of verified starts alongside ranking metrics. A reduction in training latent loss is insufficient evidence for spending the CEM interaction budget. These geometry-assisted rollouts were offline simulator diagnostics. They did not establish a real-time 30 Hz inference budget.
3. **Qualify closed-loop full vision first.** The frozen-motor rollout demonstrates the value of accurate sensory estimates and exposes translation and tracking failures. The next LeWM result must beat physical persistence and shuffled actions, rank real candidates, and then produce terminal successes on fresh arbitrary-axis and half-turn episodes. Vision masking belongs after that gate.
4. **Keep the result's scope clear.** None of the diagnostics established a qualified LeWM-CEM controller. The staged comparisons change multiple pieces, and the small live bank was reused for paired development. The findings do not establish a comparative advantage for either backbone or masking method.

The position-readout rollout and sensor-only dynamics probe both finished. The learned-position variant retained all eight cubes but solved three goals, versus four with the two-view confidence gate. The original production run remains stopped.

The original 9,000-update checkpoint, diagnostic checkpoints, physical traces, result JSON, and job logs are preserved. The implementation and procedure are recorded with the source. [Diagnostic implementation](../scripts/reorientation_diagnostics/README.md) · [Job ledger](../runs/r-lewm-diagnostics/job-id) · [Original experiment artifacts](/fs/nexus-scratch/shane10j/rotation-supervised-lewm) · [Diagnostic artifacts](/fs/nexus-scratch/shane10j/r-lewm-diagnostics)
