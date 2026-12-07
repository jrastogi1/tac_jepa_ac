# Preserved-motor tactile reorientation experiments

December 1, 2026

## Summary

The archived controllers reproduced their strong oracle results. The original precision PPO reached **513/528** terminal successes at 600 decisions, and R87 reached **423/512** on its mixed-goal bank. The additional PPO runs did not preserve that performance. Clean R87 continuation finished at **0/512**, noisy R87 continuation at **4/512**, and both 524M-decision coupled policies at **0/512**, even when given oracle state at evaluation. Every final trained arm tested on random-axis exact half-turns recorded **0/256** in its oracle or clean-input evaluation. The original checkpoints remain the competent motor references.

All 88 historical checkpoint evaluation shards were published. The ten experiment families also produced supporting results or engineering checks. One of the five offline geometry and anchor fits failed with non-finite gradients. The full recurrent latent-alignment experiment, online placement comparisons, and closed-loop geometry and motor-prior experiments have no performance result in this campaign. [Historical publication inventory](../runs/tactile-literature-followup/historical-publication.json) · [Slurm registry](../runs/tactile-literature-followup/resume-jobs.json)

## Task and metrics

The task uses the stock simulated Allegro hand and arbitrary SO(3) goals, including exact random-axis 180° rotations. The 20-second benchmark runs for 600 decisions at 30 Hz. Terminal success means retaining the object and ending within 5° of the full target orientation. Strict reach requires three consecutive decisions within 5° during the rollout. The new R87 and coupled evaluation panels enforce the 10 cm excursion limit. Earlier stock reproductions retain their original drop definitions. Dense world-Y evaluation uses 72 angles with 16 trials per angle. The final 95%-at-every-angle requirement is evaluated per angle with a separate qualification protocol. [Implementation and launch notes](../scripts/tactile_literature_followup/README.md)

## Reference reproduction and historical controls

| Reference | Decisions per trial | Terminal | Strict reach | Drops |
| --- | ---: | ---: | ---: | ---: |
| Archived precision PPO, 352 trials | 298 | 332/352 | 351/352 | 2 |
| Archived precision PPO, 528 trials | 298 | 500/528 | 525/528 | 1 |
| Archived precision PPO, 528 trials | 600 | 513/528 | 524/528 | 4 |
| Archived R87, mixed oracle-relative | 600 | 423/512 | 496/512 | 13 |

The 600-decision stock run had 2.19° median final error and 87.5% terminal success at its lowest sampled angle. Its high pooled success rate leaves the per-angle requirement unmet. The earlier R87 bank with the 10 cm cutoff gave 434/512 terminal successes on its separately recorded mixed reference. These archives use their own bank definitions. [Reference manifest](../runs/tactile-literature-followup/reference-manifest.json) · [600-decision PPO evaluation](../runs/tactile-literature-followup/reproduce-ppo-20s-528/evaluation.json) · [Earlier matched R87 evaluations](tactile-motion-tracking-and-control-results.md)

The historical EcRL sweep also shows that the earlier failures extend beyond the strict 5° threshold. For example, final mixed-goal terminal counts at 5°, 10°, 20°, 30°, and 45° were **4, 16, 71, 116, 175** out of 512 for filtered E5 with estimated state. They were **9, 54, 152, 180, 207** with oracle state. Tactile-centroid E9 gave **2, 10, 37, 85, 141** estimated and **12, 61, 149, 200, 241** oracle. Historical checkpoints exposed 4,000 Adam estimator steps for E3, E5, and E9. The exact historical count of valid supervised predictions was unavailable. [Historical evaluation inventory](../runs/tactile-literature-followup/historical-publication.json) · [Optimizer counter audit](../runs/tactile-literature-followup/estimator-counter-audit.json)

## 1. Direct R87 continuation and noise adaptation

The recurrent PPO wrapper reuses R87's embedding, recurrent memory, and motor head. Before optimization, the engineering checks reproduced the archived deterministic action means exactly and recovered a PPO replay likelihood ratio of one. Both production runs used a fresh critic, 2,048 environments, 16 decisions per rollout, ten critic-calibration updates, an actor learning rate of 0.00003, and initial action noise standard deviation of 0.03. Clean continuation completed 1,526 updates and **50,003,968 decisions**. Noisy continuation completed 3,052 updates and **100,007,936 decisions**. Its per-episode mixture was 25% clean, 25% independent Gaussian, 25% correlated noise, 15% persistent bias, and 10% one-decision latency. Nominal angular noise increased from 1° to 3° and then 5°. [Clean configuration](../runs/tactile-literature-followup/r87-clean-production/manifest.json) · [Noisy configuration](../runs/tactile-literature-followup/r87-noisy-production/manifest.json)

| Evaluation bank | Trials per arm | Clean continuation terminal | Noisy continuation terminal |
| --- | ---: | ---: | ---: |
| Mixed, clean orientation input | 512 | 0 | 4 |
| Dense world-Y, clean input | 1,152 | 0 | 4 |
| Exact arbitrary half-turn, clean input | 256 | 0 | 0 |
| Haar, clean input | 512 | 0 | 0 |
| Mixed, 3° bias | 512 | 0 | 3 |
| Mixed, 3° independent perturbations | 512 | 0 | 1 |
| Mixed, 3° drift | 512 | 1 | 4 |
| Mixed, one-decision latency | 512 | 0 | 1 |

On the clean mixed panel, noisy continuation had 36 strict reaches and 84 drops, compared with zero strict reaches and 198 drops for clean continuation. The perturbed banks summed to **9/2,048** versus **1/2,048**. Both arms lost nearly all reference motor performance even with clean input. The budgets differ and each arm used one seed, so the results do not isolate the causal effect of noise. Initial action parity validates checkpoint loading. It does not establish that later updates preserved the motor skill. The noisy checkpoint missed the 397/512 clean terminal floor and its coupling branch did not launch. These are final checkpoint comparisons. The scheduled intermediate robustness surface remains unmeasured. [Clean results](../runs/tactile-literature-followup/r87-clean-summary.json) · [Noisy results](../runs/tactile-literature-followup/r87-noisy-summary.json) · [Qualification gate](../runs/tactile-literature-followup/r87-noisy-coupling-qualification.json)

## 2. Estimator coupling with archived actors

The stock branch initialized the original precision PPO network and retained its observation normalization and action mapping. Estimated-state rollout segments replaced physical object pose and velocities, derived goal-relative orientation, dwell, and verification fields. R87's actor received an estimated relative quaternion through its archived input interface. The recursive observer used permitted joint and contact measurements and learned from physical labels after each PPO update. It maintained its belief through oracle segments. Both branches trained for **16,000 updates and 524,288,000 decisions**. The logged oracle probability first reached zero at update 4,153, after approximately 136.1M decisions. Stock and R87 logged approximately 65.32M and 65.41M valid supervised predictions. [Stock training](../runs/tactile-literature-followup/coupled-stock-production/training.jsonl) · [R87 training](../runs/tactile-literature-followup/coupled-r87-production/training.jsonl)

| Branch | Mixed estimated terminal / strict / drops | Mixed oracle terminal / strict / drops | Dense world-Y estimated / oracle terminal | Exact half-turn estimated / oracle terminal | Haar estimated / oracle terminal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock PPO | 0 / 2 / 71 | 0 / 2 / 45 | 0 / 0 | 0 / 0 | 0 / 0 |
| R87 | 0 / 3 / 68 | 0 / 2 / 58 | 0 / 1 | 0 / 0 | 0 / 0 |

Mixed and Haar use 512 trials per observation mode, dense world-Y uses 1,152, and exact half-turn uses 256. All 72 planned coupled evaluation shards were published. On mixed autonomous rollouts, mean active-frame orientation error averaged across the four shards was **110.3°** for stock coupling and **54.3°** for R87 coupling. The oracle substitutions failed to recover mixed-goal terminal performance. This establishes a control bottleneck in the trained actors alongside their tracking errors. The experiments do not identify the optimizer update or design choice that caused the motor regression. [Stock coupled evaluation](../runs/tactile-literature-followup/coupled-evaluation/stock) · [R87 coupled evaluation](../runs/tactile-literature-followup/coupled-evaluation/r87)

## 3. Contact mechanics

The stock audit found PhysX patch friction and an authored default material with static and dynamic friction 1.0 and average combine mode. In the corrected stock audit, frames with one sensed link showed about 10° mean object rotation per decision, while frames with four links showed about 0.36°. Contact count and action regime vary together in this observational comparison. The first audit counted the scheduled horizon as a drop. The corrected run recorded zero physical drops. [Corrected stock audit](../runs/tactile-literature-followup/stock-contact-audit-termination-fix/complete.json)

In the matched load screens, the teacher settled the grasp before the applied joint targets were frozen at decision 90. Loads were oriented from the dominant link force. All three conditions retained 64/64 cubes under the simulator's physical drop criterion through their 240-decision tests.

| Condition | Peak external load | Mean rotation per decision after settling | 95th percentile |
| --- | --- | ---: | ---: |
| Static hold | None | 0.069° | 0.114° |
| Tangential force | 0.35 N | 0.076° | 0.146° |
| Torsional torque | 0.006 N·m | 0.070° | 0.138° |

The load perturbations test response around a particular grasp. The experiment leaves the slip threshold and the causal effect of changing PhysX torsional patch parameters open. [Static](../runs/tactile-literature-followup/contact-static/complete.json) · [Tangential](../runs/tactile-literature-followup/contact-tangential/complete.json) · [Torsional](../runs/tactile-literature-followup/contact-torsional/complete.json)

## 4. Training-only sequence anchors

A training anchor replaces the previous physical belief with the aligned previous truth before predicting the current state. Physical resets take priority, and held-out deployment runs without anchors. The three online engineering runs used ten updates and 10,240 decisions each. They counted 0, 5,093, and 10,177 anchored predictions out of 10,209 valid predictions for the respective anchor probabilities.

| Training anchor probability | Held-out mean orientation error | Drops | Terminal |
| --- | ---: | ---: | ---: |
| 0 | 91.2° | 110/128 | 0/128 |
| 0.5 | 75.2° | 96/128 | 0/128 |
| 1.0 | 81.8° | 89/128 | 0/128 |

Partial anchoring had the lowest active-frame average in this smoke. Differences in episode survival change which frames contribute to those averages. The result establishes that the sequence-anchoring path runs and provides a preliminary tracking comparison. [Training and evaluation artifacts](../runs/tactile-literature-followup/anchor)

## 5. Online privileged latent alignment

Matched asymmetric PPO and latent alignment both completed ten updates and 20,480 decisions. The actor used permitted proprioception, tactile force, reset calibration, and goal metadata. The critic encoded privileged physical state separately. The alignment arm used a 16-dimensional target, detached the critic latent, and applied a separate actor-encoder update after PPO with coefficient 0.1. The final alignment loss was **0.573** and mean across-dimension latent standard deviation was **0.0237**. The screen used a frame MLP. The persistent GRU and joint PPO-plus-alignment minibatch objective were not evaluated, and these smokes do not measure a control benefit. [Latent-screen artifacts](../runs/tactile-literature-followup/latent-screen)

## 6. Estimator coverage and reuse

All three screens used 512 environments, 24 PPO updates, and 196,608 decisions. They used 32 estimator sequences per minibatch. More supervised passes increased the number of predictions consumed without increasing the number of independently collected examples.

| Lanes / passes | Estimator updates | Unique valid predictions | Consumed valid predictions |
| --- | ---: | ---: | ---: |
| 128 / 1 | 96 | 48,919 | 48,919 |
| 128 / 2 | 192 | 49,001 | 98,002 |
| 512 / 2 | 768 | 196,241 | 392,482 |

The accounting matches the intended coverage and reuse. The screen has no held-out comparison of control or tracking performance. [Coverage logs](../runs/tactile-literature-followup/coverage)

## 7. Externally scheduled goals

The fixed, five-second successive, and half-fixed/half-successive arms each completed 196,608 decisions. They logged **0, 1,016, and 491** external target changes. Scheduled changes used the previous requested target or an external Haar sample, preserved the physical episode and recurrent state, and cleared goal-specific dwell and verification. This validates the scheduling mechanism at smoke scale. It leaves terminal control and long-horizon orientation identity under successive goals open. [Goal schedule runs](../runs/tactile-literature-followup/goal-schedules)

## 8. Geometry conditioning and held-out cuboid

Each completed offline observer was allocated 1,000 updates on stock and mild-aspect traces. The 45 × 35 × 55 mm target cuboid was held out, with 256 test episodes and 63,352 active frames. The BPS variant encoded signed cuboid distances to a fixed point grid.

| Shape input and training anchor | Stock mean error | Mild-aspect mean error | Target cuboid mean error |
| --- | ---: | ---: | ---: |
| Dimensions, no anchors | 102.6° | 100.9° | 95.9° |
| Basis-point distances, no anchors | 106.7° | 107.7° | 109.2° |
| Shape-blind, 50% anchors | 99.2° | 100.7° | 97.1° |
| Shape-blind, 100% anchors | 117.0° | 115.7° | 112.1° |

The shape-blind, no-anchor control failed with a non-finite gradient norm. Dimensions gave lower held-out error than the BPS variant in the matched no-anchor comparison. The missing shape-blind control prevents a clean conclusion about the benefit of adding shape information. Absolute tracking remained poor and closed-loop geometry transfer was not tested. [Geometry outputs](../runs/tactile-literature-followup/geometry-observer) · [Failed control log](../logs/tactile-followup-8671658_0.log)

## 9. Tactile sensor placement

Five layouts at each of two budgets trained for 10,000 updates on the same archived spatial-contact corpus. Values are held-out mean global orientation error / one-decision rotation error.

| Layout | 10 sites | 50 sites |
| --- | ---: | ---: |
| Uniform | 51.03° / 3.24° | **47.75°** / 3.17° |
| Most frequent contacts | 52.36° / 3.13° | 50.20° / 2.99° |
| Least frequent contacts | 49.81° / 3.31° | 48.71° / **2.82°** |
| Contact coverage | **49.25°** / 3.23° | 51.48° / 2.86° |
| Motion-weighted coverage | 51.23° / **3.12°** | 55.74° / 3.16° |

Coverage gave the lowest global error at ten sites. Uniform placement gave the lowest global error at fifty sites. The best layouts for short-horizon motion differed from the best global layouts. These single-seed offline results do not establish a closed-loop placement advantage. [Layout manifest](../runs/tactile-literature-followup/sensor-layouts.json) · [Placement evaluation artifacts](../runs/tactile-literature-followup/placement)

## 10. Latent motor prior

An eight-dimensional decoder was fit for 2,000 updates to archived CT0 and F6 specialist actions, using 1,121 training and 279 held-out episodes. Held-out normalized action RMSE was **0.160** for the posterior code with access to the target action, **0.461** for the deployable observation-conditioned prior, and **0.594** for the zero-code control. The prior improved action reconstruction relative to the zero-code control. The gap to the action-informed posterior remains large. Multi-decision skills, online distillation, and latent-action PPO were not tested. [Motor prior result](../runs/tactile-literature-followup/motor-prior-screen/complete.json)

## Conclusions and verification limits

The archived actors were competent at the start. Both clean continuation and estimator-coupled optimization subsequently yielded poor oracle control. Thus improving the observer alone cannot explain or resolve the final failures. The experiment provides useful implementation checks and several offline comparisons. It leaves the cause and timing of motor regression, the exact effect of friction settings, recurrent latent alignment at scale, and autonomous closed-loop transfer unresolved. No run met the per-angle qualification requirement, and the conventional results did not justify a coupled JEPA production experiment.

Completed budgets, checkpoint paths, and evaluation manifests are recorded with the run artifacts. The historical evaluation array resumed on Nexus scratch after an allocation failure on the original workspace. All historical shards were recovered across the two roots. The reference reproduction, geometry failure, and training-only smoke results remain separate in the published inventories. [Campaign execution notes](../scripts/tactile_literature_followup/README.md) · [Resume job registry](../runs/tactile-literature-followup/resume-jobs.json)
