# Allegro tactile reorientation results for Streams A, B, C and GAWM

Status snapshot taken 2026-12-03 11:18 EST.

## Findings

The three streams tested distinct bottlenecks in arbitrary-axis in-hand reorientation through 180°. A tested access to physical state and the starting grasp. B tested whether reinforcement learning could preserve a competent privileged motor policy. C tested whether action-conditioned JEPA pretraining improved downstream tactile control. The completed strict tactile experiments remain near the terminal-success floor. B preserved strong control with privileged orientation inputs. A’s completed state substitutions identify accumulated rotation estimation as the larger bottleneck in the tested controller. GAWM’s completed screening variants remain near the physical success floor.

Training used simulation. Terminal success, strict reach, retention, and held-out estimator error measure different outcomes. Terminal success requires goal proximity at the end of the trial. Strict reach can occur earlier. The evaluation bank includes in-distribution axes, held-out axes, exact half-turns, and Haar-sampled goals where the mixed protocol applies. Training seeds are the replication unit for representation effects.

## A. Goal response, physical information and initialization

A1 replayed matched tactile histories under different requested goals and tested fixed-axis swaps and broad rotation goals. The controls included the R87 oracle, offline students, and online acted JEPA, masked reconstruction, shuffled-action JEPA and scratch students. A2–A5 crossed four observation settings with frozen and adaptable motor readouts. A2 received true joint state and rotation error, A3 received rotation error, A4 received joint state, and A5 used strict tactile inputs. The shared online comparison used 5,013,504 expert queries and evaluated intermediate checkpoints as well as endpoints.

### Final A2–A5 physical evaluations

| Arm | Trials | 5° terminal | Strict reach | Drops |

|---|---:|---:|---:|---:|

| A2-frozen-round-153 | 512 | 272 | 413 | 21 |
| A2-final-round-153 | 512 | 260 | 399 | 16 |
| A3-frozen-round-153 | 512 | 153 | 328 | 44 |
| A3-final-round-153 | 512 | 143 | 306 | 61 |
| A4-frozen-round-153 | 512 | 0 | 2 | 8 |
| A4-final-round-153 | 512 | 0 | 3 | 11 |
| A5-frozen-round-153 | 512 | 0 | 2 | 50 |
| A5-final-round-153 | 512 | 0 | 2 | 69 |

### A6. Settled grasp and matched adaptation

The grasp bank retained 512 independent reset states from 19,456 candidates. It contained 260 strict entries and 252 relaxed entries. The strict screen required at least three contacting fingers, angular speed under 0.2 rad/s, linear speed under 0.01 m/s, and 15 consecutive decisions of readiness. The relaxed screen used two fingers, 0.3 rad/s and 0.012 m/s. Earlier sampling attempts yielded too few states and were replaced. The simulator restored hand and object state and actuator targets, then rebuilt contact before scoring stable initialization.

The matrix compared stock reset, fixed-hand reset, stable grasp, perturbed stable grasp, and stable grasp with permitted tactile and command history. Each was evaluated under reset-relative and contact-relative goals with the archived oracle and three tactile students. The two adaptation pilots used 1,572,864 expert queries each. A drop or failed settling can change the effective denominator. The table shows both trials attempted and initializations passing the runtime validation.

| Treatment | Attempted | Valid | Retained | Terminal at 5° / 10° / 20° / 30° |

|---|---:|---:|---:|---:|

| stock-reset-oracle | 512 | 512 | 495 | 429 / 458 / 475 / 489 |
| stock-reset-acted | 512 | 512 | 452 | 0 / 1 / 4 / 9 |
| stock-reset-masked | 512 | 512 | 472 | 0 / 0 / 3 / 7 |
| stock-reset-strict | 512 | 512 | 422 | 0 / 0 / 1 / 3 |
| stock-contact-oracle | 512 | 512 | 495 | 429 / 458 / 475 / 489 |
| stock-contact-acted | 512 | 512 | 452 | 0 / 1 / 4 / 9 |
| stock-contact-masked | 512 | 512 | 472 | 0 / 0 / 3 / 7 |
| stock-contact-strict | 512 | 512 | 422 | 0 / 0 / 1 / 3 |
| fixed-reset-oracle | 512 | 512 | 495 | 426 / 472 / 485 / 490 |
| fixed-reset-acted | 512 | 512 | 456 | 0 / 0 / 3 / 13 |
| fixed-reset-masked | 512 | 512 | 481 | 0 / 0 / 2 / 7 |
| fixed-reset-strict | 512 | 512 | 435 | 0 / 0 / 2 / 4 |
| fixed-contact-oracle | 512 | 512 | 495 | 426 / 472 / 485 / 490 |
| fixed-contact-acted | 512 | 512 | 456 | 0 / 0 / 3 / 13 |
| fixed-contact-masked | 512 | 512 | 481 | 0 / 0 / 2 / 7 |
| fixed-contact-strict | 512 | 512 | 435 | 0 / 0 / 2 / 4 |
| stable-reset-oracle | 512 | 129 | 100 | 90 / 95 / 97 / 97 |
| stable-reset-acted | 512 | 129 | 102 | 0 / 0 / 1 / 4 |
| stable-reset-masked | 512 | 129 | 108 | 0 / 0 / 2 / 4 |
| stable-reset-strict | 512 | 129 | 80 | 0 / 0 / 1 / 1 |
| stable-contact-oracle | 512 | 129 | 100 | 89 / 93 / 96 / 97 |
| stable-contact-acted | 512 | 129 | 102 | 0 / 1 / 5 / 7 |
| stable-contact-masked | 512 | 129 | 108 | 0 / 0 / 0 / 4 |
| stable-contact-strict | 512 | 129 | 80 | 0 / 0 / 1 / 1 |
| perturbed-reset-oracle | 512 | 116 | 90 | 80 / 86 / 89 / 90 |
| perturbed-reset-acted | 512 | 116 | 92 | 0 / 0 / 0 / 1 |
| perturbed-reset-masked | 512 | 116 | 95 | 0 / 0 / 1 / 3 |
| perturbed-reset-strict | 512 | 116 | 69 | 0 / 0 / 1 / 2 |
| perturbed-contact-oracle | 512 | 116 | 88 | 80 / 85 / 87 / 88 |
| perturbed-contact-acted | 512 | 116 | 92 | 1 / 1 / 1 / 4 |
| perturbed-contact-masked | 512 | 116 | 95 | 0 / 0 / 1 / 4 |
| perturbed-contact-strict | 512 | 116 | 69 | 0 / 0 / 1 / 2 |
| prefix-reset-oracle | 512 | 129 | 100 | 90 / 95 / 97 / 97 |
| prefix-reset-acted | 512 | 129 | 99 | 0 / 0 / 0 / 0 |
| prefix-reset-masked | 512 | 129 | 103 | 0 / 0 / 1 / 6 |
| prefix-reset-strict | 512 | 129 | 76 | 0 / 0 / 0 / 1 |
| prefix-contact-oracle | 512 | 129 | 100 | 89 / 93 / 96 / 97 |
| prefix-contact-acted | 512 | 129 | 99 | 0 / 0 / 0 / 2 |
| prefix-contact-masked | 512 | 129 | 103 | 0 / 1 / 2 / 4 |
| prefix-contact-strict | 512 | 129 | 76 | 0 / 0 / 2 / 2 |
| pilot-stock-eval | 512 | 512 | 490 | 0 / 1 / 7 / 17 |
| pilot-stable-eval | 512 | 122 | 102 | 0 / 0 / 0 / 2 |

The stable-pilot initialization passed in only 122 of 512 trials. Both pilots scored zero 5° terminal successes. The result identifies an initialization and restoration bottleneck and limits what can be inferred about performance from reliably restored grasps.

### A7. Hand state, rotation tracking and physical substitution

The held-out comparison uses episode-level splits on archived physical histories and fresh learner trajectories. Hand estimators compare last-command, filtering, an actuator model, command-only recurrence and tactile-plus-command recurrence. Motion models compare direct prediction, recursive rotation accumulation, recursive rotation with estimated hand state, and the true-hand diagnostic. Training uses windows of 32, 64 and 128 decisions. Recursive models begin with supervised sequence anchors, then train from their own persistent predictions. The primary learned comparison uses 25,000 updates per fit.

| Completed fit | Updates | Joint-position RMSE, degrees | Rotation endpoint error, degrees |

|---|---:|---:|---:|

| A7-actuator-128 | 25,000 | 11.33 | — |
| A7-actuator-32 | 25,000 | 15.43 | — |
| A7-actuator-64 | 25,000 | 12.89 | — |
| A7-command-128 | 25,000 | 5.47 | — |
| A7-command-32 | 25,000 | 6.64 | — |
| A7-command-64 | 25,000 | 5.93 | — |
| A7-direct-128 | 25,000 | — | 103.91 |
| A7-direct-32 | 25,000 | — | 55.85 |
| A7-direct-64 | 25,000 | — | 82.22 |
| A7-estimated-hand-128 | 25,000 | — | 110.50 |
| A7-estimated-hand-32 | 25,000 | — | 42.45 |
| A7-estimated-hand-64 | 25,000 | — | 53.60 |
| A7-filter-128 | 0 | 19.72 | — |
| A7-filter-32 | 0 | 21.56 | — |
| A7-filter-64 | 0 | 20.11 | — |
| A7-last-128 | 0 | 30.32 | — |
| A7-last-32 | 0 | 35.42 | — |
| A7-last-64 | 0 | 32.28 | — |
| A7-recursive-128 | 25,000 | — | 91.26 |
| A7-recursive-32 | 25,000 | — | 46.07 |
| A7-recursive-64 | 25,000 | — | 57.27 |
| A7-touch-128 | 25,000 | 5.05 | — |
| A7-touch-32 | 25,000 | 6.35 | — |
| A7-touch-64 | 25,000 | 5.44 | — |
| A7-true-hand-128 | 25,000 | — | 85.84 |
| A7-true-hand-32 | 25,000 | — | 42.23 |
| A7-true-hand-64 | 25,000 | — | 54.03 |

The table averages the published per-batch held-out metrics across available sources. The four planned simulator trials compare true hand state with estimated rotation, estimated hand state with true rotation, both estimated, and both true. The both-true condition anchors the downstream controller’s attainable performance.

### A7 physical state substitution

| Hand state | Object rotation | Trials | 5° terminal | Strict reach | Drops |

|---|---|---:|---:|---:|---:|

| True | True | 512 | 259 | 400 | 17 |
| Estimated | True | 512 | 213 | 392 | 72 |
| True | Estimated | 512 | 0 | 2 | 61 |
| Estimated | Estimated | 512 | 0 | 1 | 160 |

All 284 A stages are verified complete. With true orientation, replacing true hand state with its estimate cost 46 terminal successes. With estimated orientation, both hand treatments scored zero. That isolates the larger observed penalty to the rotation estimate in this particular controller. The both-true diagnostic still failed almost half its trials, so the controller itself also has limits.

The estimated-hand recursive model’s endpoint error rose from 42.45° at 32 steps to 53.60° at 64 and 110.50° at 128. Tactile-plus-command hand RMSE improved from 6.64° to 6.35° at 32 steps, 5.93° to 5.44° at 64, and 5.47° to 5.05° at 128 compared with command-only recurrence. These values average the available held-out source batches.

[A7 results and estimator artifacts](../runs/tactile-goal-control-followup/remaining/reports/A7-estimation-substitution.json)

## B. Privileged motor preservation and robustness

B1 screened eight update restrictions from R87, spanning the critic-only control and different combinations of trainable embedding, recurrence and motor head. B2 resumed at update 382 for 150 more updates, saved checkpoints every five updates and evaluated densely in the suspected collapse window. B3 compared native PPO with the custom wrapper from the same stock initialization. B4 used clean reference histories to regularize physical action targets. B5 trained bounded residuals around a frozen R87 base using the likelihood of the raw residual sample. B6 tested orientation corruption with clean continuation controls.

### Restricted updates and collapse audit

| B1 arm at +400 updates | Trials | 5° terminal | Strict reach | Drops |

|---|---:|---:|---:|---:|

| B1-F0-eval-400 | 512 | 363 | 467 | 37 |
| B1-F1-eval-400 | 512 | 355 | 467 | 39 |
| B1-F2-eval-400 | 512 | 347 | 457 | 39 |
| B1-F3-eval-400 | 512 | 113 | 336 | 83 |
| B1-F4-eval-400 | 512 | 6 | 104 | 70 |
| B1-F5-eval-400 | 512 | 1 | 23 | 278 |
| B1-F6-eval-400 | 512 | 232 | 332 | 152 |
| B1-F7-eval-400 | 512 | 0 | 2 | 371 |

The instrumented B2 replay detected its first qualifying development-bank regression at +30 updates. This was a local decline and performance subsequently rebounded on that bank. Full-precision streamed and batched recurrent checks and a separate GAE check passed. The PPO replay still showed differences in reproduced old log probabilities, so the audit does not identify a single numerical cause for the performance changes. In B3, native PPO and the custom wrapper each achieved 487/512 terminal successes at +250 updates.

### Reference regularization and residual screening

Each screening arm received 32 updates, equivalent to 1,048,576 decisions. The strongest two arms in each family were extended to approximately 10 million decisions. The archived reference bank contains at least 500,000 valid R87 frames.

| Screening arm | Trials | Terminal at 5° / 10° / 20° / 30° | Retained |

|---|---:|---:|---:|

| B4-reference-0.1 | 512 | 429 / 458 / 472 / 484 | 490 |
| B4-reference-0 | 512 | 419 / 466 / 483 / 489 | 498 |
| B4-reference-1 | 512 | 403 / 434 / 446 / 450 | 458 |
| B4-reference-10 | 512 | 443 / 473 / 483 / 491 | 495 |
| B5-residual-10 | 512 | 444 / 464 / 484 / 493 | 500 |
| B5-residual-2 | 512 | 432 / 461 / 482 / 488 | 495 |
| B5-residual-20 | 512 | 423 / 460 / 480 / 487 | 496 |
| B5-residual-5 | 512 | 427 / 455 / 472 / 479 | 488 |

At the approximately 10M-decision endpoints, reference weights 10 and 0.1 reached 424 and 419 of 512 at 5°, and residual bounds 0.10 and 0.02 reached 433 and 431 of 512.

### Orientation corruption and extension

| Arm | Clean terminal at 5° | 5° fixed bias | Correlated error |

|---|---:|---:|---:|

| Restricted · Clean continuation | 368/512 | 141/512 | 179/512 |
| Restricted · Noise-trained | 365/512 | 144/512 | 160/512 |
| Residual · Clean continuation | 438/512 | 144/512 | 169/512 |
| Residual · Noise-trained | 421/512 | 163/512 | 166/512 |
| Residual · 25M extension | 450/512 | 180/512 | 183/512 |

The residual reached 450/512 clean, 180/512 under bias, and 183/512 under correlated error after the extension. It improves those corrupted conditions relative to the shorter clean continuation. That comparison spans different budgets. The paired 5M runs supply the matched-budget test. The restricted arm did not meet its extension gate. B is complete. Its strongest results depend on access to an orientation channel and therefore do not establish tactile-only control.

## C. Motor interfaces and JEPA generalization

C1–C6 screened a frozen motor, two adapter placements, three residual bounds, final-layer and full adaptation, and a random readout. The shared screen used 1,572,864 queries. The replicated study used the selected adapter-plus-encoder interface for acted JEPA, shuffled-action JEPA, masked reconstruction and scratch. Each of three downstream seeds used 5,000 offline fits and 1,572,864 shared online expert queries. The independent test took the two highest-ranked distinct interfaces and trained separate acted and scratch policies with 1,572,864 learner-driven queries per policy and zero teacher-executed commands.

| Independent policy | 5° terminal | 20° terminal | Retained |

|---|---:|---:|---:|

| adapter-encoder-acted | 0/512 | 8/512 | 503/512 |
| adapter-encoder-scratch | 0/512 | 1/512 | 501/512 |
| random-acted | 0/512 | 4/512 | 466/512 |
| random-scratch | 0/512 | 6/512 | 474/512 |

The robustness matrix crossed four representations, three training seeds and eight sensor or goal conditions. It used 384 trials per cell for 36,864 rollouts. Treatments included clean touch, gain change, noise, dropout, delay, touch removal, swapped requests and a hold command. The clean bank produced 0/1,152 at 5° for each representation. Acted JEPA averaged approximately +3.8 percentage points of normalized final goal progress versus shuffled-action JEPA, −4.6 versus masked reconstruction and −4.4 versus scratch. These are descriptive differences across three training seeds. The independent runs did not meet the 5M-query extension criteria and the replicated arms did not meet the low-label trigger. C is complete.

## GAWM. Recurrent tactile world models

GAWM tests whether a recurrent tactile state and action-conditioned prediction can drive arbitrary-axis reorientation. The strict encoder receives link-local F6 tactile signals and previous commands. The motor head also receives the requested relative rotation and elapsed time. Simulator physical state is used for labels and scoring. G0 qualified the update-20,250 native PPO teacher. G1 collected 10,000 offline episodes and 5,941,712 valid transitions from it. G2 passed its numerical checks on CUDA.

Each primary world-model fit is budgeted for 25,000 optimizer updates. G4 freezes the world model and fits a motor proposal against teacher commands for 10,000 updates. In physical P0 evaluation, the head recomputes the next action from live tactile feedback every decision. The stock trials last up to 600 decisions and use a 10 cm excursion limit. The results count terminal success at 5° and strict reach for at least three consecutive decisions. Holding is a separate zero-rotation task.

| Variant | World-model objective | Latest logged world updates |

|---|---|---:|

| M0 | Multi-step physical prediction with state and contact supervision | 25,000 |
| M1 | Multi-step latent prediction with Gaussian regularization and a detached physical readout | 25,000 |
| M2 | One-step latent prediction, physical supervision and inverse dynamics | 25,000 |
| M3 | Multi-step latent and physical prediction with inverse dynamics | 25,000 |
| M4 | M3 objective without inverse dynamics | 25,000 |
| shuffled | M3 with shuffled transition action conditioning | 21,725 |
| actionless | M3 with zeroed transition action inputs | 1,250 |
| sensory-idm | M3 with direct tactile feature inputs to inverse dynamics | 700 |

The last logged update can be ahead of the saved restart checkpoint. M1’s motor head and all four physical panels finished before M2 resumed and M3 and M4 began. The three workers ran M2, M3 and M4 in parallel. The latest ledger records the three control fits as interrupted and pending.

### Closed-loop physical screening

| Model and panel | Trials | 5° terminal | Strict reach | Drops | Median final error |

|---|---:|---:|---:|---:|---:|

| G0-mixed | 512 | 487 | 498 | 6 | — |
| G0-half-turn | 256 | 246 | 253 | 1 | — |
| G0-haar | 512 | 485 | 501 | 6 | — |
| G0-hold | 128 | 127 | 128 | 0 | — |
| G4-M1-mixed | 256 | 0 | 0 | 32 | 115.2° |
| G4-M1-haar | 256 | 0 | 0 | 30 | 129.3° |
| G4-M1-half-turn | 128 | 0 | 0 | 10 | 153.0° |
| G4-M1-hold | 128 | 0 | 8 | 5 | 50.1° |
| G4-M2-mixed | 256 | 1 | 1 | 54 | 107.3° |
| G4-M2-half-turn | 128 | 0 | 0 | 63 | 147.5° |
| G4-M2-hold | 128 | 0 | 11 | 7 | 43.0° |
| G4-M3-mixed | 256 | 0 | 0 | 41 | 110.8° |
| G4-M3-half-turn | 128 | 0 | 0 | 21 | 153.4° |
| G4-M3-hold | 128 | 0 | 14 | 11 | 51.5° |
| G4-M4-mixed | 256 | 0 | 0 | 39 | 109.9° |
| G4-M4-half-turn | 128 | 0 | 0 | 38 | 142.9° |
| G4-M4-hold | 128 | 0 | 11 | 3 | 51.3° |
| G4-M0-mixed | 256 | 0 | 0 | 23 | 108.4° |
| G4-M0-half-turn | 128 | 0 | 0 | 17 | 150.1° |
| G4-M0-hold | 128 | 0 | 14 | 8 | 47.0° |

### Independent M0 motor-head replication

Two separately seeded M0 heads each received 10,000 updates and then ran on matched goal and reset seeds. The following rows pool both heads descriptively. The earlier canonical M0 rows reuse the seed-84201 checkpoints and matching panels. Treat those rows and the pooled replication as overlapping evidence.

| Panel | Trials | 5° terminal | Strict reach | Drops | Median final error |

|---|---:|---:|---:|---:|---:|

| mixed | 512 | 0 | 1 | 33 | 109.0° |
| haar | 512 | 0 | 0 | 46 | 127.6° |
| half-turn | 256 | 0 | 0 | 26 | 151.9° |
| hold | 256 | 1 | 28 | 12 | 45.9° |

Both M0 seeds together achieved 0/1,280 terminal successes on reorientation panels and 1/256 on holding. The other GAWM variants also remained near zero. The completed data therefore show no demonstrated improvement in successful arbitrary-angle control from the tested latent objectives. The action-conditioning controls and later planning, online adaptation, residual PPO, perturbation and locked-panel comparisons still lack completed outcomes.

[GAWM parallel inventory](../runs/tactile-gawm/parallel_inventory.json) · [GAWM ledger](../runs/tactile-gawm/ledger.json) · [M0 seed results](../runs/tactile-gawm/m0-closed-loop/seed-84201/complete.json) · [M0 replication results](../runs/tactile-gawm/m0-closed-loop/seed-84202/complete.json)

## What the results establish

The strongest motor control still comes from policies with an orientation channel. A’s offline results show some recoverable tactile state information, but its 32-step rotation endpoint errors remain far above the 5° physical target. The physical substitution study shows a larger penalty from estimated rotation than from estimated hand state in the tested controller. GAWM’s initial variants did not close the physical success gap. C measured representation and robustness differences without establishing a JEPA advantage in successful tactile-only reorientation.

## Stage-by-stage execution and results

The appendix records every registered A, B and C stage, its status, verified budget, artifact, and physical outcomes where available. The execution inventory contains exact command lines, schedules, prerequisites and conditional rules.

[Execution inventory](../runs/tactile-goal-control-followup/remaining_inventory.json) · [Continuation reports](../runs/tactile-goal-control-followup/remaining/reports)

| Stage | State | Budget verified / planned | Physical outcomes | Artifact |

|---|---|---|---|---|

| A1-fixed-history | verified complete | 256 / 256 histories | — | [artifact](../runs/tactile-goal-control-followup/A/fixed-history.json) |
| A1-general-oracle | verified complete | 384 / 384 trials | 313/384 terminal · 373 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-oracle/complete.json) |
| A1-swap-oracle-y0 | verified complete | 256 / 256 trials | 240/256 terminal · 256 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-y0/complete.json) |
| A1-swap-oracle-y45 | verified complete | 256 / 256 trials | 185/256 terminal · 251 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-y45/complete.json) |
| A1-swap-oracle-y-45 | verified complete | 256 / 256 trials | 202/256 terminal · 250 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-y-45/complete.json) |
| A1-swap-oracle-y90 | verified complete | 256 / 256 trials | 228/256 terminal · 252 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-y90/complete.json) |
| A1-swap-oracle-y-90 | verified complete | 256 / 256 trials | 217/256 terminal · 249 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-y-90/complete.json) |
| A1-swap-oracle-y180 | verified complete | 256 / 256 trials | 241/256 terminal · 253 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-y180/complete.json) |
| A1-swap-oracle-x90 | verified complete | 256 / 256 trials | 234/256 terminal · 256 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-x90/complete.json) |
| A1-swap-oracle-z90 | verified complete | 256 / 256 trials | 220/256 terminal · 247 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-oracle-z90/complete.json) |
| A1-general-acted-offline | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 341 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-acted-offline/complete.json) |
| A1-swap-acted-offline-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 11 strict · 159 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-y0/complete.json) |
| A1-swap-acted-offline-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 231 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-y45/complete.json) |
| A1-swap-acted-offline-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 83 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-y-45/complete.json) |
| A1-swap-acted-offline-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 242 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-y90/complete.json) |
| A1-swap-acted-offline-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 156 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-y-90/complete.json) |
| A1-swap-acted-offline-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 232 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-y180/complete.json) |
| A1-swap-acted-offline-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 241 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-x90/complete.json) |
| A1-swap-acted-offline-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 249 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-offline-z90/complete.json) |
| A1-general-masked-offline | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 233 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-masked-offline/complete.json) |
| A1-swap-masked-offline-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 21 strict · 130 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-y0/complete.json) |
| A1-swap-masked-offline-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 145 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-y45/complete.json) |
| A1-swap-masked-offline-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 129 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-y-45/complete.json) |
| A1-swap-masked-offline-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 138 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-y90/complete.json) |
| A1-swap-masked-offline-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 188 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-y-90/complete.json) |
| A1-swap-masked-offline-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 145 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-y180/complete.json) |
| A1-swap-masked-offline-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 194 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-x90/complete.json) |
| A1-swap-masked-offline-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 122 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-offline-z90/complete.json) |
| A1-general-acted-online-0 | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 39 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-acted-online-0/complete.json) |
| A1-swap-acted-online-0-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 34 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-y0/complete.json) |
| A1-swap-acted-online-0-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-y45/complete.json) |
| A1-swap-acted-online-0-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-y-45/complete.json) |
| A1-swap-acted-online-0-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-y90/complete.json) |
| A1-swap-acted-online-0-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 25 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-y-90/complete.json) |
| A1-swap-acted-online-0-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-y180/complete.json) |
| A1-swap-acted-online-0-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 4 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-x90/complete.json) |
| A1-swap-acted-online-0-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-0-z90/complete.json) |
| A1-general-masked-online-0 | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-masked-online-0/complete.json) |
| A1-swap-masked-online-0-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 25 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-y0/complete.json) |
| A1-swap-masked-online-0-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-y45/complete.json) |
| A1-swap-masked-online-0-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-y-45/complete.json) |
| A1-swap-masked-online-0-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 5 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-y90/complete.json) |
| A1-swap-masked-online-0-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-y-90/complete.json) |
| A1-swap-masked-online-0-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-y180/complete.json) |
| A1-swap-masked-online-0-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 3 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-x90/complete.json) |
| A1-swap-masked-online-0-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-0-z90/complete.json) |
| A1-general-shuffled-online-0 | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-shuffled-online-0/complete.json) |
| A1-swap-shuffled-online-0-y0 | verified complete | 256 / 256 trials | 1/256 terminal · 30 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-y0/complete.json) |
| A1-swap-shuffled-online-0-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-y45/complete.json) |
| A1-swap-shuffled-online-0-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 4 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-y-45/complete.json) |
| A1-swap-shuffled-online-0-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-y90/complete.json) |
| A1-swap-shuffled-online-0-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-y-90/complete.json) |
| A1-swap-shuffled-online-0-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-y180/complete.json) |
| A1-swap-shuffled-online-0-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 11 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-x90/complete.json) |
| A1-swap-shuffled-online-0-z90 | verified complete | 256 / 256 trials | 1/256 terminal · 0 strict · 25 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-0-z90/complete.json) |
| A1-general-scratch-online-0 | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 40 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-scratch-online-0/complete.json) |
| A1-swap-scratch-online-0-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 24 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-y0/complete.json) |
| A1-swap-scratch-online-0-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-y45/complete.json) |
| A1-swap-scratch-online-0-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-y-45/complete.json) |
| A1-swap-scratch-online-0-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 3 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-y90/complete.json) |
| A1-swap-scratch-online-0-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-y-90/complete.json) |
| A1-swap-scratch-online-0-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-y180/complete.json) |
| A1-swap-scratch-online-0-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 4 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-x90/complete.json) |
| A1-swap-scratch-online-0-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-0-z90/complete.json) |
| A1-general-acted-online-1 | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 24 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-acted-online-1/complete.json) |
| A1-swap-acted-online-1-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 30 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-y0/complete.json) |
| A1-swap-acted-online-1-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-y45/complete.json) |
| A1-swap-acted-online-1-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 3 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-y-45/complete.json) |
| A1-swap-acted-online-1-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-y90/complete.json) |
| A1-swap-acted-online-1-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-y-90/complete.json) |
| A1-swap-acted-online-1-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-y180/complete.json) |
| A1-swap-acted-online-1-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 30 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-x90/complete.json) |
| A1-swap-acted-online-1-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-1-z90/complete.json) |
| A1-general-masked-online-1 | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 38 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-masked-online-1/complete.json) |
| A1-swap-masked-online-1-y0 | verified complete | 256 / 256 trials | 2/256 terminal · 36 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-y0/complete.json) |
| A1-swap-masked-online-1-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-y45/complete.json) |
| A1-swap-masked-online-1-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-y-45/complete.json) |
| A1-swap-masked-online-1-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-y90/complete.json) |
| A1-swap-masked-online-1-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-y-90/complete.json) |
| A1-swap-masked-online-1-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-y180/complete.json) |
| A1-swap-masked-online-1-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 3 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-x90/complete.json) |
| A1-swap-masked-online-1-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-1-z90/complete.json) |
| A1-general-shuffled-online-1 | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 32 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-shuffled-online-1/complete.json) |
| A1-swap-shuffled-online-1-y0 | verified complete | 256 / 256 trials | 1/256 terminal · 41 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-y0/complete.json) |
| A1-swap-shuffled-online-1-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-y45/complete.json) |
| A1-swap-shuffled-online-1-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-y-45/complete.json) |
| A1-swap-shuffled-online-1-y90 | verified complete | 256 / 256 trials | 1/256 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-y90/complete.json) |
| A1-swap-shuffled-online-1-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-y-90/complete.json) |
| A1-swap-shuffled-online-1-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-y180/complete.json) |
| A1-swap-shuffled-online-1-x90 | verified complete | 256 / 256 trials | 1/256 terminal · 7 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-x90/complete.json) |
| A1-swap-shuffled-online-1-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 84 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-1-z90/complete.json) |
| A1-general-scratch-online-1 | verified complete | 384 / 384 trials | 1/384 terminal · 2 strict · 53 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-scratch-online-1/complete.json) |
| A1-swap-scratch-online-1-y0 | verified complete | 256 / 256 trials | 1/256 terminal · 34 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-y0/complete.json) |
| A1-swap-scratch-online-1-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-y45/complete.json) |
| A1-swap-scratch-online-1-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 3 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-y-45/complete.json) |
| A1-swap-scratch-online-1-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-y90/complete.json) |
| A1-swap-scratch-online-1-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-y-90/complete.json) |
| A1-swap-scratch-online-1-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-y180/complete.json) |
| A1-swap-scratch-online-1-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 5 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-x90/complete.json) |
| A1-swap-scratch-online-1-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 40 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-1-z90/complete.json) |
| A1-general-acted-online-2 | verified complete | 384 / 384 trials | 0/384 terminal · 4 strict · 59 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-acted-online-2/complete.json) |
| A1-swap-acted-online-2-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 39 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-y0/complete.json) |
| A1-swap-acted-online-2-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-y45/complete.json) |
| A1-swap-acted-online-2-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-y-45/complete.json) |
| A1-swap-acted-online-2-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 45 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-y90/complete.json) |
| A1-swap-acted-online-2-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-y-90/complete.json) |
| A1-swap-acted-online-2-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-y180/complete.json) |
| A1-swap-acted-online-2-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-x90/complete.json) |
| A1-swap-acted-online-2-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 36 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-acted-online-2-z90/complete.json) |
| A1-general-masked-online-2 | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 82 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-masked-online-2/complete.json) |
| A1-swap-masked-online-2-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 37 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-y0/complete.json) |
| A1-swap-masked-online-2-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-y45/complete.json) |
| A1-swap-masked-online-2-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 6 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-y-45/complete.json) |
| A1-swap-masked-online-2-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 36 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-y90/complete.json) |
| A1-swap-masked-online-2-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 2 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-y-90/complete.json) |
| A1-swap-masked-online-2-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-y180/complete.json) |
| A1-swap-masked-online-2-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 5 strict · 43 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-x90/complete.json) |
| A1-swap-masked-online-2-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 86 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-masked-online-2-z90/complete.json) |
| A1-general-shuffled-online-2 | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 58 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-shuffled-online-2/complete.json) |
| A1-swap-shuffled-online-2-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 39 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-y0/complete.json) |
| A1-swap-shuffled-online-2-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-y45/complete.json) |
| A1-swap-shuffled-online-2-y-45 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-y-45/complete.json) |
| A1-swap-shuffled-online-2-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-y90/complete.json) |
| A1-swap-shuffled-online-2-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-y-90/complete.json) |
| A1-swap-shuffled-online-2-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-y180/complete.json) |
| A1-swap-shuffled-online-2-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 25 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-x90/complete.json) |
| A1-swap-shuffled-online-2-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 121 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-shuffled-online-2-z90/complete.json) |
| A1-general-scratch-online-2 | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 68 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-general-scratch-online-2/complete.json) |
| A1-swap-scratch-online-2-y0 | verified complete | 256 / 256 trials | 0/256 terminal · 31 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-y0/complete.json) |
| A1-swap-scratch-online-2-y45 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-y45/complete.json) |
| A1-swap-scratch-online-2-y-45 | verified complete | 256 / 256 trials | 1/256 terminal · 3 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-y-45/complete.json) |
| A1-swap-scratch-online-2-y90 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-y90/complete.json) |
| A1-swap-scratch-online-2-y-90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-y-90/complete.json) |
| A1-swap-scratch-online-2-y180 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 33 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-y180/complete.json) |
| A1-swap-scratch-online-2-x90 | verified complete | 256 / 256 trials | 0/256 terminal · 5 strict · 24 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-x90/complete.json) |
| A1-swap-scratch-online-2-z90 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 242 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A1-swap-scratch-online-2-z90/complete.json) |
| A2-frozen | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A2-frozen/seed-0/acted.pt) |
| A2-frozen-initial | verified complete | 256 / 256 trials | 22/256 terminal · 47 strict · 117 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-initial/complete.json) |
| A2-final | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A2-final/seed-0/acted.pt) |
| A2-final-initial | verified complete | 256 / 256 trials | 15/256 terminal · 53 strict · 113 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-initial/complete.json) |
| A3-frozen | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A3-frozen/seed-0/acted.pt) |
| A3-frozen-initial | verified complete | 256 / 256 trials | 1/256 terminal · 7 strict · 144 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-initial/complete.json) |
| A3-final | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A3-final/seed-0/acted.pt) |
| A3-final-initial | verified complete | 256 / 256 trials | 3/256 terminal · 6 strict · 142 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-initial/complete.json) |
| A4-frozen | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A4-frozen/seed-0/acted.pt) |
| A4-frozen-initial | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-initial/complete.json) |
| A4-final | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A4-final/seed-0/acted.pt) |
| A4-final-initial | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 23 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-initial/complete.json) |
| A5-frozen | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A5-frozen/seed-0/acted.pt) |
| A5-frozen-initial | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 59 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-initial/complete.json) |
| A5-final | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/A/fits/A5-final/seed-0/acted.pt) |
| A5-final-initial | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 69 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-initial/complete.json) |
| A2-A5-shared | verified complete | 5,013,504 / 5,013,504 queries | — | [artifact](../runs/tactile-goal-control-followup/A/online/seed-0/complete.json) |
| A2-frozen-round-16 | verified complete | 256 / 256 trials | 118/256 terminal · 165 strict · 48 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-round-16/complete.json) |
| A2-frozen-round-32 | verified complete | 256 / 256 trials | 143/256 terminal · 206 strict · 32 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-round-32/complete.json) |
| A2-frozen-round-48 | verified complete | 512 / 512 trials | 310/512 terminal · 432 strict · 65 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-round-48/complete.json) |
| A2-frozen-round-92 | verified complete | 256 / 256 trials | 168/256 terminal · 231 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-round-92/complete.json) |
| A2-frozen-round-153 | verified complete | 512 / 512 trials | 272/512 terminal · 413 strict · 21 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-round-153/complete.json) |
| A2-frozen-hold | verified complete | 128 / 128 trials | 114/128 terminal · 126 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-frozen-hold/complete.json) |
| A2-final-round-16 | verified complete | 256 / 256 trials | 116/256 terminal · 166 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-round-16/complete.json) |
| A2-final-round-32 | verified complete | 256 / 256 trials | 137/256 terminal · 197 strict · 33 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-round-32/complete.json) |
| A2-final-round-48 | verified complete | 512 / 512 trials | 312/512 terminal · 447 strict · 55 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-round-48/complete.json) |
| A2-final-round-92 | verified complete | 256 / 256 trials | 181/256 terminal · 231 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-round-92/complete.json) |
| A2-final-round-153 | verified complete | 512 / 512 trials | 260/512 terminal · 399 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-round-153/complete.json) |
| A2-final-hold | verified complete | 128 / 128 trials | 114/128 terminal · 127 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A2-final-hold/complete.json) |
| A3-frozen-round-16 | verified complete | 256 / 256 trials | 42/256 terminal · 87 strict · 54 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-round-16/complete.json) |
| A3-frozen-round-32 | verified complete | 256 / 256 trials | 63/256 terminal · 133 strict · 53 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-round-32/complete.json) |
| A3-frozen-round-48 | verified complete | 512 / 512 trials | 174/512 terminal · 298 strict · 114 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-round-48/complete.json) |
| A3-frozen-round-92 | verified complete | 256 / 256 trials | 105/256 terminal · 165 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-round-92/complete.json) |
| A3-frozen-round-153 | verified complete | 512 / 512 trials | 153/512 terminal · 328 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-round-153/complete.json) |
| A3-frozen-hold | verified complete | 128 / 128 trials | 88/128 terminal · 123 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-frozen-hold/complete.json) |
| A3-final-round-16 | verified complete | 256 / 256 trials | 29/256 terminal · 81 strict · 66 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-round-16/complete.json) |
| A3-final-round-32 | verified complete | 256 / 256 trials | 77/256 terminal · 146 strict · 52 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-round-32/complete.json) |
| A3-final-round-48 | verified complete | 512 / 512 trials | 166/512 terminal · 288 strict · 126 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-round-48/complete.json) |
| A3-final-round-92 | verified complete | 256 / 256 trials | 85/256 terminal · 169 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-round-92/complete.json) |
| A3-final-round-153 | verified complete | 512 / 512 trials | 143/512 terminal · 306 strict · 61 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-round-153/complete.json) |
| A3-final-hold | verified complete | 128 / 128 trials | 90/128 terminal · 123 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A3-final-hold/complete.json) |
| A4-frozen-round-16 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-round-16/complete.json) |
| A4-frozen-round-32 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-round-32/complete.json) |
| A4-frozen-round-48 | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 26 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-round-48/complete.json) |
| A4-frozen-round-92 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 242 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-round-92/complete.json) |
| A4-frozen-round-153 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-round-153/complete.json) |
| A4-frozen-hold | verified complete | 128 / 128 trials | 0/128 terminal · 8 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-frozen-hold/complete.json) |
| A4-final-round-16 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-round-16/complete.json) |
| A4-final-round-32 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-round-32/complete.json) |
| A4-final-round-48 | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-round-48/complete.json) |
| A4-final-round-92 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 251 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-round-92/complete.json) |
| A4-final-round-153 | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-round-153/complete.json) |
| A4-final-hold | verified complete | 128 / 128 trials | 0/128 terminal · 11 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A4-final-hold/complete.json) |
| A5-frozen-round-16 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-round-16/complete.json) |
| A5-frozen-round-32 | verified complete | 256 / 256 trials | 1/256 terminal · 1 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-round-32/complete.json) |
| A5-frozen-round-48 | verified complete | 512 / 512 trials | 1/512 terminal · 3 strict · 50 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-round-48/complete.json) |
| A5-frozen-round-92 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 66 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-round-92/complete.json) |
| A5-frozen-round-153 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 50 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-round-153/complete.json) |
| A5-frozen-hold | verified complete | 128 / 128 trials | 1/128 terminal · 14 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-frozen-hold/complete.json) |
| A5-final-round-16 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-round-16/complete.json) |
| A5-final-round-32 | verified complete | 256 / 256 trials | 0/256 terminal · 0 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-round-32/complete.json) |
| A5-final-round-48 | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 238 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-round-48/complete.json) |
| A5-final-round-92 | verified complete | 256 / 256 trials | 0/256 terminal · 1 strict · 39 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-round-92/complete.json) |
| A5-final-round-153 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 69 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-round-153/complete.json) |
| A5-final-hold | verified complete | 128 / 128 trials | 0/128 terminal · 14 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/A/rollouts/evaluation/stock/A5-final-hold/complete.json) |
| A6-bank | verified complete | 512 / 512 frames | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/grasp-bank/complete.json) |
| A6-stock-reset-oracle | verified complete | 512 / 512 trials | 429/512 terminal · 492 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-reset-oracle/complete.json) |
| A6-stock-reset-acted | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 60 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-reset-acted/complete.json) |
| A6-stock-reset-masked | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 40 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-reset-masked/complete.json) |
| A6-stock-reset-strict | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 90 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-reset-strict/complete.json) |
| A6-stock-contact-oracle | verified complete | 512 / 512 trials | 429/512 terminal · 492 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-contact-oracle/complete.json) |
| A6-stock-contact-acted | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 60 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-contact-acted/complete.json) |
| A6-stock-contact-masked | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 40 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-contact-masked/complete.json) |
| A6-stock-contact-strict | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 90 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stock-contact-strict/complete.json) |
| A6-fixed-reset-oracle | verified complete | 512 / 512 trials | 426/512 terminal · 496 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-reset-oracle/complete.json) |
| A6-fixed-reset-acted | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 56 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-reset-acted/complete.json) |
| A6-fixed-reset-masked | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 31 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-reset-masked/complete.json) |
| A6-fixed-reset-strict | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 77 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-reset-strict/complete.json) |
| A6-fixed-contact-oracle | verified complete | 512 / 512 trials | 426/512 terminal · 496 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-contact-oracle/complete.json) |
| A6-fixed-contact-acted | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 56 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-contact-acted/complete.json) |
| A6-fixed-contact-masked | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 31 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-contact-masked/complete.json) |
| A6-fixed-contact-strict | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 77 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-fixed-contact-strict/complete.json) |
| A6-stable-reset-oracle | verified complete | 512 / 512 trials | 390/512 terminal · 442 strict · 82 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-reset-oracle/complete.json) |
| A6-stable-reset-acted | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 87 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-reset-acted/complete.json) |
| A6-stable-reset-masked | verified complete | 512 / 512 trials | 1/512 terminal · 1 strict · 59 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-reset-masked/complete.json) |
| A6-stable-reset-strict | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 132 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-reset-strict/complete.json) |
| A6-stable-contact-oracle | verified complete | 512 / 512 trials | 375/512 terminal · 438 strict · 82 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-contact-oracle/complete.json) |
| A6-stable-contact-acted | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 87 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-contact-acted/complete.json) |
| A6-stable-contact-masked | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 59 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-contact-masked/complete.json) |
| A6-stable-contact-strict | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 132 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-stable-contact-strict/complete.json) |
| A6-perturbed-reset-oracle | verified complete | 512 / 512 trials | 385/512 terminal · 444 strict · 80 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-reset-oracle/complete.json) |
| A6-perturbed-reset-acted | verified complete | 512 / 512 trials | 1/512 terminal · 2 strict · 93 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-reset-acted/complete.json) |
| A6-perturbed-reset-masked | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 76 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-reset-masked/complete.json) |
| A6-perturbed-reset-strict | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 141 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-reset-strict/complete.json) |
| A6-perturbed-contact-oracle | verified complete | 512 / 512 trials | 372/512 terminal · 442 strict · 86 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-contact-oracle/complete.json) |
| A6-perturbed-contact-acted | verified complete | 512 / 512 trials | 1/512 terminal · 4 strict · 93 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-contact-acted/complete.json) |
| A6-perturbed-contact-masked | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 76 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-contact-masked/complete.json) |
| A6-perturbed-contact-strict | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 141 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-perturbed-contact-strict/complete.json) |
| A6-prefix-reset-oracle | verified complete | 512 / 512 trials | 390/512 terminal · 442 strict · 82 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-reset-oracle/complete.json) |
| A6-prefix-reset-acted | verified complete | 512 / 512 trials | 1/512 terminal · 1 strict · 79 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-reset-acted/complete.json) |
| A6-prefix-reset-masked | verified complete | 512 / 512 trials | 1/512 terminal · 2 strict · 74 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-reset-masked/complete.json) |
| A6-prefix-reset-strict | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 124 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-reset-strict/complete.json) |
| A6-prefix-contact-oracle | verified complete | 512 / 512 trials | 375/512 terminal · 438 strict · 82 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-contact-oracle/complete.json) |
| A6-prefix-contact-acted | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 79 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-contact-acted/complete.json) |
| A6-prefix-contact-masked | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 74 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-contact-masked/complete.json) |
| A6-prefix-contact-strict | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 124 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-prefix-contact-strict/complete.json) |
| A6-pilot-stock | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A6-pilot-stock/seed-0/complete.json) |
| A6-pilot-stock-eval | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-pilot-stock-eval/complete.json) |
| A6-pilot-stable | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A6-pilot-stable/seed-0/complete.json) |
| A6-pilot-stable-eval | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 55 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A6-pilot-stable-eval/complete.json) |
| A6-physically-settled | verified complete | 45 / 45 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/A6-physically-settled.json) |
| A7-corpus-A2 | verified complete | 128 / 128 trials | 59/128 terminal · 95 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-corpus-A2/complete.json) |
| A7-corpus-A3 | verified complete | 128 / 128 trials | 44/128 terminal · 85 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-corpus-A3/complete.json) |
| A7-corpus-A4 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-corpus-A4/complete.json) |
| A7-corpus-A5 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-corpus-A5/complete.json) |
| A7-corpus-stable | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-corpus-stable/complete.json) |
| A7-last-32 | verified complete | 0 / 0 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-last-32/complete.json) |
| A7-filter-32 | verified complete | 0 / 0 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-filter-32/complete.json) |
| A7-actuator-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-actuator-32/complete.json) |
| A7-command-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-command-32/complete.json) |
| A7-touch-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-touch-32/complete.json) |
| A7-direct-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-direct-32/complete.json) |
| A7-recursive-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-recursive-32/complete.json) |
| A7-estimated-hand-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-estimated-hand-32/complete.json) |
| A7-true-hand-32 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-true-hand-32/complete.json) |
| A7-last-64 | verified complete | 0 / 0 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-last-64/complete.json) |
| A7-filter-64 | verified complete | 0 / 0 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-filter-64/complete.json) |
| A7-actuator-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-actuator-64/complete.json) |
| A7-command-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-command-64/complete.json) |
| A7-touch-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-touch-64/complete.json) |
| A7-direct-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-direct-64/complete.json) |
| A7-recursive-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-recursive-64/complete.json) |
| A7-estimated-hand-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-estimated-hand-64/complete.json) |
| A7-true-hand-64 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-true-hand-64/complete.json) |
| A7-last-128 | verified complete | 0 / 0 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-last-128/complete.json) |
| A7-filter-128 | verified complete | 0 / 0 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-filter-128/complete.json) |
| A7-actuator-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-actuator-128/complete.json) |
| A7-command-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-command-128/complete.json) |
| A7-touch-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-touch-128/complete.json) |
| A7-direct-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-direct-128/complete.json) |
| A7-recursive-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-recursive-128/complete.json) |
| A7-estimated-hand-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-estimated-hand-128/complete.json) |
| A7-true-hand-128 | verified complete | 25,000 / 25,000 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/A/A7-true-hand-128/complete.json) |
| A7-substitution-estimated-hand | verified complete | 512 / 512 trials | 213/512 terminal · 392 strict · 72 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-substitution-estimated-hand/complete.json) |
| A7-substitution-estimated-rotation | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 61 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-substitution-estimated-rotation/complete.json) |
| A7-substitution-both-estimated | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 160 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-substitution-both-estimated/complete.json) |
| A7-substitution-both-true | verified complete | 512 / 512 trials | 259/512 terminal · 400 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/A7-substitution-both-true/complete.json) |
| A7-estimation-substitution | verified complete | 36 / 36 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/A7-estimation-substitution.json) |
| B1-F0 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F0/complete.json) |
| B1-F0-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-0/complete.json) |
| B1-F0-eval-10 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-10/complete.json) |
| B1-F0-eval-25 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-25/complete.json) |
| B1-F0-eval-50 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-50/complete.json) |
| B1-F0-eval-75 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-75/complete.json) |
| B1-F0-eval-100 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-100/complete.json) |
| B1-F0-eval-200 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-200/complete.json) |
| B1-F0-eval-300 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-300/complete.json) |
| B1-F0-eval-400 | verified complete | 512 / 512 trials | 363/512 terminal · 467 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F0-eval-400/complete.json) |
| B1-F1 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F1/complete.json) |
| B1-F1-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-0/complete.json) |
| B1-F1-eval-10 | verified complete | 128 / 128 trials | 89/128 terminal · 121 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-10/complete.json) |
| B1-F1-eval-25 | verified complete | 128 / 128 trials | 92/128 terminal · 117 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-25/complete.json) |
| B1-F1-eval-50 | verified complete | 128 / 128 trials | 85/128 terminal · 112 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-50/complete.json) |
| B1-F1-eval-75 | verified complete | 128 / 128 trials | 97/128 terminal · 118 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-75/complete.json) |
| B1-F1-eval-100 | verified complete | 128 / 128 trials | 91/128 terminal · 114 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-100/complete.json) |
| B1-F1-eval-200 | verified complete | 128 / 128 trials | 80/128 terminal · 115 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-200/complete.json) |
| B1-F1-eval-300 | verified complete | 128 / 128 trials | 97/128 terminal · 122 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-300/complete.json) |
| B1-F1-eval-400 | verified complete | 512 / 512 trials | 355/512 terminal · 467 strict · 39 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F1-eval-400/complete.json) |
| B1-F2 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F2/complete.json) |
| B1-F2-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-0/complete.json) |
| B1-F2-eval-10 | verified complete | 128 / 128 trials | 90/128 terminal · 113 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-10/complete.json) |
| B1-F2-eval-25 | verified complete | 128 / 128 trials | 90/128 terminal · 111 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-25/complete.json) |
| B1-F2-eval-50 | verified complete | 128 / 128 trials | 93/128 terminal · 115 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-50/complete.json) |
| B1-F2-eval-75 | verified complete | 128 / 128 trials | 84/128 terminal · 117 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-75/complete.json) |
| B1-F2-eval-100 | verified complete | 128 / 128 trials | 93/128 terminal · 118 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-100/complete.json) |
| B1-F2-eval-200 | verified complete | 128 / 128 trials | 98/128 terminal · 118 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-200/complete.json) |
| B1-F2-eval-300 | verified complete | 128 / 128 trials | 95/128 terminal · 121 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-300/complete.json) |
| B1-F2-eval-400 | verified complete | 512 / 512 trials | 347/512 terminal · 457 strict · 39 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F2-eval-400/complete.json) |
| B1-F3 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F3/complete.json) |
| B1-F3-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-0/complete.json) |
| B1-F3-eval-10 | verified complete | 128 / 128 trials | 82/128 terminal · 110 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-10/complete.json) |
| B1-F3-eval-25 | verified complete | 128 / 128 trials | 88/128 terminal · 120 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-25/complete.json) |
| B1-F3-eval-50 | verified complete | 128 / 128 trials | 89/128 terminal · 114 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-50/complete.json) |
| B1-F3-eval-75 | verified complete | 128 / 128 trials | 83/128 terminal · 110 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-75/complete.json) |
| B1-F3-eval-100 | verified complete | 128 / 128 trials | 5/128 terminal · 54 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-100/complete.json) |
| B1-F3-eval-200 | verified complete | 128 / 128 trials | 9/128 terminal · 23 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-200/complete.json) |
| B1-F3-eval-300 | verified complete | 128 / 128 trials | 7/128 terminal · 43 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-300/complete.json) |
| B1-F3-eval-400 | verified complete | 512 / 512 trials | 113/512 terminal · 336 strict · 83 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F3-eval-400/complete.json) |
| B1-F4 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F4/complete.json) |
| B1-F4-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-0/complete.json) |
| B1-F4-eval-10 | verified complete | 128 / 128 trials | 90/128 terminal · 115 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-10/complete.json) |
| B1-F4-eval-25 | verified complete | 128 / 128 trials | 22/128 terminal · 96 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-25/complete.json) |
| B1-F4-eval-50 | verified complete | 128 / 128 trials | 21/128 terminal · 88 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-50/complete.json) |
| B1-F4-eval-75 | verified complete | 128 / 128 trials | 29/128 terminal · 66 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-75/complete.json) |
| B1-F4-eval-100 | verified complete | 128 / 128 trials | 7/128 terminal · 47 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-100/complete.json) |
| B1-F4-eval-200 | verified complete | 128 / 128 trials | 3/128 terminal · 31 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-200/complete.json) |
| B1-F4-eval-300 | verified complete | 128 / 128 trials | 0/128 terminal · 29 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-300/complete.json) |
| B1-F4-eval-400 | verified complete | 512 / 512 trials | 6/512 terminal · 104 strict · 70 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F4-eval-400/complete.json) |
| B1-F5 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F5/complete.json) |
| B1-F5-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-0/complete.json) |
| B1-F5-eval-10 | verified complete | 128 / 128 trials | 92/128 terminal · 117 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-10/complete.json) |
| B1-F5-eval-25 | verified complete | 128 / 128 trials | 53/128 terminal · 99 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-25/complete.json) |
| B1-F5-eval-50 | verified complete | 128 / 128 trials | 62/128 terminal · 105 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-50/complete.json) |
| B1-F5-eval-75 | verified complete | 128 / 128 trials | 37/128 terminal · 65 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-75/complete.json) |
| B1-F5-eval-100 | verified complete | 128 / 128 trials | 33/128 terminal · 68 strict · 39 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-100/complete.json) |
| B1-F5-eval-200 | verified complete | 128 / 128 trials | 12/128 terminal · 24 strict · 85 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-200/complete.json) |
| B1-F5-eval-300 | verified complete | 128 / 128 trials | 1/128 terminal · 11 strict · 83 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-300/complete.json) |
| B1-F5-eval-400 | verified complete | 512 / 512 trials | 1/512 terminal · 23 strict · 278 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F5-eval-400/complete.json) |
| B1-F6 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F6/complete.json) |
| B1-F6-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-0/complete.json) |
| B1-F6-eval-10 | verified complete | 128 / 128 trials | 86/128 terminal · 114 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-10/complete.json) |
| B1-F6-eval-25 | verified complete | 128 / 128 trials | 93/128 terminal · 117 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-25/complete.json) |
| B1-F6-eval-50 | verified complete | 128 / 128 trials | 96/128 terminal · 113 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-50/complete.json) |
| B1-F6-eval-75 | verified complete | 128 / 128 trials | 94/128 terminal · 114 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-75/complete.json) |
| B1-F6-eval-100 | verified complete | 128 / 128 trials | 87/128 terminal · 111 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-100/complete.json) |
| B1-F6-eval-200 | verified complete | 128 / 128 trials | 88/128 terminal · 114 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-200/complete.json) |
| B1-F6-eval-300 | verified complete | 128 / 128 trials | 53/128 terminal · 75 strict · 45 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-300/complete.json) |
| B1-F6-eval-400 | verified complete | 512 / 512 trials | 232/512 terminal · 332 strict · 152 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F6-eval-400/complete.json) |
| B1-F7 | verified complete | 400 / 400 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B1-F7/complete.json) |
| B1-F7-eval-0 | verified complete | 128 / 128 trials | 88/128 terminal · 113 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-0/complete.json) |
| B1-F7-eval-10 | verified complete | 128 / 128 trials | 95/128 terminal · 117 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-10/complete.json) |
| B1-F7-eval-25 | verified complete | 128 / 128 trials | 85/128 terminal · 112 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-25/complete.json) |
| B1-F7-eval-50 | verified complete | 128 / 128 trials | 36/128 terminal · 96 strict · 30 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-50/complete.json) |
| B1-F7-eval-75 | verified complete | 128 / 128 trials | 36/128 terminal · 98 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-75/complete.json) |
| B1-F7-eval-100 | verified complete | 128 / 128 trials | 13/128 terminal · 54 strict · 74 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-100/complete.json) |
| B1-F7-eval-200 | verified complete | 128 / 128 trials | 0/128 terminal · 4 strict · 77 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-200/complete.json) |
| B1-F7-eval-300 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 97 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-300/complete.json) |
| B1-F7-eval-400 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 371 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B1-F7-eval-400/complete.json) |
| B2-replay | verified complete | 150 / 150 updates | — | [artifact](../runs/tactile-goal-control-followup/B/training/B2/complete.json) |
| B2-eval-10 | verified complete | 128 / 128 trials | 95/128 terminal · 117 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-10/complete.json) |
| B2-eval-20 | verified complete | 128 / 128 trials | 83/128 terminal · 112 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-20/complete.json) |
| B2-eval-30 | verified complete | 128 / 128 trials | 47/128 terminal · 106 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-30/complete.json) |
| B2-eval-40 | verified complete | 128 / 128 trials | 50/128 terminal · 103 strict · 23 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-40/complete.json) |
| B2-eval-45 | verified complete | 128 / 128 trials | 50/128 terminal · 94 strict · 34 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-45/complete.json) |
| B2-eval-50 | verified complete | 128 / 128 trials | 36/128 terminal · 96 strict · 30 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-50/complete.json) |
| B2-eval-55 | verified complete | 128 / 128 trials | 13/128 terminal · 77 strict · 41 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-55/complete.json) |
| B2-eval-60 | verified complete | 128 / 128 trials | 11/128 terminal · 71 strict · 46 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-60/complete.json) |
| B2-eval-65 | verified complete | 128 / 128 trials | 54/128 terminal · 100 strict · 26 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-65/complete.json) |
| B2-eval-70 | verified complete | 128 / 128 trials | 54/128 terminal · 94 strict · 32 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-70/complete.json) |
| B2-eval-75 | verified complete | 128 / 128 trials | 36/128 terminal · 98 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-75/complete.json) |
| B2-eval-80 | verified complete | 128 / 128 trials | 30/128 terminal · 90 strict · 28 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-80/complete.json) |
| B2-eval-85 | verified complete | 128 / 128 trials | 26/128 terminal · 76 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-85/complete.json) |
| B2-eval-90 | verified complete | 128 / 128 trials | 20/128 terminal · 77 strict · 48 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-90/complete.json) |
| B2-eval-95 | verified complete | 128 / 128 trials | 13/128 terminal · 66 strict · 65 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-95/complete.json) |
| B2-eval-100 | verified complete | 128 / 128 trials | 13/128 terminal · 54 strict · 74 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-100/complete.json) |
| B2-eval-105 | verified complete | 128 / 128 trials | 1/128 terminal · 23 strict · 77 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-105/complete.json) |
| B2-eval-110 | verified complete | 128 / 128 trials | 1/128 terminal · 21 strict · 89 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-110/complete.json) |
| B2-eval-120 | verified complete | 128 / 128 trials | 1/128 terminal · 15 strict · 92 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-120/complete.json) |
| B2-eval-130 | verified complete | 128 / 128 trials | 2/128 terminal · 11 strict · 97 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-130/complete.json) |
| B2-eval-140 | verified complete | 128 / 128 trials | 0/128 terminal · 6 strict · 100 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-140/complete.json) |
| B2-eval-150 | verified complete | 128 / 128 trials | 1/128 terminal · 10 strict · 90 drops | [artifact](../runs/tactile-goal-control-followup/B/rollouts/evaluation/stock/B2-eval-150/complete.json) |
| B2-instrumented | verified complete | 150 / 150 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B2-instrumented/complete.json) |
| B2-instrumented-10 | verified complete | 128 / 128 trials | 82/128 terminal · 114 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-10/complete.json) |
| B2-instrumented-20 | verified complete | 128 / 128 trials | 97/128 terminal · 116 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-20/complete.json) |
| B2-instrumented-30 | verified complete | 128 / 128 trials | 75/128 terminal · 107 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-30/complete.json) |
| B2-instrumented-40 | verified complete | 128 / 128 trials | 90/128 terminal · 110 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-40/complete.json) |
| B2-instrumented-45 | verified complete | 128 / 128 trials | 88/128 terminal · 114 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-45/complete.json) |
| B2-instrumented-50 | verified complete | 128 / 128 trials | 81/128 terminal · 111 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-50/complete.json) |
| B2-instrumented-55 | verified complete | 128 / 128 trials | 79/128 terminal · 110 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-55/complete.json) |
| B2-instrumented-60 | verified complete | 128 / 128 trials | 8/128 terminal · 39 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-60/complete.json) |
| B2-instrumented-65 | verified complete | 128 / 128 trials | 11/128 terminal · 35 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-65/complete.json) |
| B2-instrumented-70 | verified complete | 128 / 128 trials | 14/128 terminal · 38 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-70/complete.json) |
| B2-instrumented-75 | verified complete | 128 / 128 trials | 13/128 terminal · 44 strict · 30 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-75/complete.json) |
| B2-instrumented-80 | verified complete | 128 / 128 trials | 10/128 terminal · 33 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-80/complete.json) |
| B2-instrumented-85 | verified complete | 128 / 128 trials | 7/128 terminal · 27 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-85/complete.json) |
| B2-instrumented-90 | verified complete | 128 / 128 trials | 10/128 terminal · 34 strict · 36 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-90/complete.json) |
| B2-instrumented-95 | verified complete | 128 / 128 trials | 14/128 terminal · 36 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-95/complete.json) |
| B2-instrumented-100 | verified complete | 128 / 128 trials | 2/128 terminal · 14 strict · 34 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-100/complete.json) |
| B2-instrumented-105 | verified complete | 128 / 128 trials | 7/128 terminal · 24 strict · 60 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-105/complete.json) |
| B2-instrumented-110 | verified complete | 128 / 128 trials | 3/128 terminal · 25 strict · 62 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-110/complete.json) |
| B2-instrumented-120 | verified complete | 128 / 128 trials | 6/128 terminal · 26 strict · 60 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-120/complete.json) |
| B2-instrumented-130 | verified complete | 128 / 128 trials | 4/128 terminal · 18 strict · 60 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-130/complete.json) |
| B2-instrumented-140 | verified complete | 128 / 128 trials | 9/128 terminal · 28 strict · 60 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-140/complete.json) |
| B2-instrumented-150 | verified complete | 128 / 128 trials | 0/128 terminal · 4 strict · 58 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-instrumented-150/complete.json) |
| B2-collapse-selection | verified complete | 23 / 23 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B2-collapse-selection.json) |
| B2-regression-before | verified complete | 512 / 512 trials | 349/512 terminal · 450 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-regression-before/complete.json) |
| B2-regression-after | verified complete | 512 / 512 trials | 353/512 terminal · 444 strict · 52 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B2-regression-after/complete.json) |
| B2-gradient-replay-audit | verified complete | 26 / 26 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B2-gradient-replay-audit.json) |
| B3-custom | verified complete | 32,768,000 / 32,768,000 decisions | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom/complete.json) |
| B3-native-0 | verified complete | 512 / 512 trials | 483/512 terminal · 501 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-0/complete.json) |
| B3-native-1 | verified complete | 512 / 512 trials | 484/512 terminal · 502 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-1/complete.json) |
| B3-native-5 | verified complete | 512 / 512 trials | 482/512 terminal · 498 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-5/complete.json) |
| B3-native-10 | verified complete | 512 / 512 trials | 489/512 terminal · 503 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-10/complete.json) |
| B3-native-25 | verified complete | 512 / 512 trials | 481/512 terminal · 500 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-25/complete.json) |
| B3-native-50 | verified complete | 512 / 512 trials | 483/512 terminal · 497 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-50/complete.json) |
| B3-native-100 | verified complete | 512 / 512 trials | 480/512 terminal · 495 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-100/complete.json) |
| B3-native-250 | verified complete | 512 / 512 trials | 487/512 terminal · 498 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-native-250/complete.json) |
| B3-custom-0 | verified complete | 512 / 512 trials | 483/512 terminal · 501 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-0/complete.json) |
| B3-custom-1 | verified complete | 512 / 512 trials | 484/512 terminal · 502 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-1/complete.json) |
| B3-custom-5 | verified complete | 512 / 512 trials | 482/512 terminal · 498 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-5/complete.json) |
| B3-custom-10 | verified complete | 512 / 512 trials | 489/512 terminal · 503 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-10/complete.json) |
| B3-custom-25 | verified complete | 512 / 512 trials | 481/512 terminal · 500 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-25/complete.json) |
| B3-custom-50 | verified complete | 512 / 512 trials | 483/512 terminal · 497 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-50/complete.json) |
| B3-custom-100 | verified complete | 512 / 512 trials | 480/512 terminal · 495 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-100/complete.json) |
| B3-custom-250 | verified complete | 512 / 512 trials | 487/512 terminal · 498 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/B/B3-custom-250/complete.json) |
| B3-native-wrapper | verified complete | 17 / 17 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B3-native-wrapper.json) |
| B4-reference-data | verified complete | 605,177 / 500,000 frames | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/R87-reference/complete.json) |
| B4-reference-0-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B4-reference-0-fit/complete.json) |
| B4-reference-0-eval | verified complete | 512 / 512 trials | 419/512 terminal · 495 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B4-reference-0-eval/complete.json) |
| B4-reference-0 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B4-reference-0.json) |
| B4-reference-0.1-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B4-reference-0.1-fit/complete.json) |
| B4-reference-0.1-eval | verified complete | 512 / 512 trials | 429/512 terminal · 487 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B4-reference-0.1-eval/complete.json) |
| B4-reference-0.1 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B4-reference-0.1.json) |
| B4-reference-1-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B4-reference-1-fit/complete.json) |
| B4-reference-1-eval | verified complete | 512 / 512 trials | 403/512 terminal · 463 strict · 54 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B4-reference-1-eval/complete.json) |
| B4-reference-1 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B4-reference-1.json) |
| B4-reference-10-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B4-reference-10-fit/complete.json) |
| B4-reference-10-eval | verified complete | 512 / 512 trials | 443/512 terminal · 492 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B4-reference-10-eval/complete.json) |
| B4-reference-10 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B4-reference-10.json) |
| B5-residual-2-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B5-residual-2-fit/complete.json) |
| B5-residual-2-eval | verified complete | 512 / 512 trials | 432/512 terminal · 500 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B5-residual-2-eval/complete.json) |
| B5-residual-2 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B5-residual-2.json) |
| B5-residual-5-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B5-residual-5-fit/complete.json) |
| B5-residual-5-eval | verified complete | 512 / 512 trials | 427/512 terminal · 491 strict · 24 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B5-residual-5-eval/complete.json) |
| B5-residual-5 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B5-residual-5.json) |
| B5-residual-10-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B5-residual-10-fit/complete.json) |
| B5-residual-10-eval | verified complete | 512 / 512 trials | 444/512 terminal · 495 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B5-residual-10-eval/complete.json) |
| B5-residual-10 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B5-residual-10.json) |
| B5-residual-20-fit | verified complete | 32 / 32 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B5-residual-20-fit/complete.json) |
| B5-residual-20-eval | verified complete | 512 / 512 trials | 423/512 terminal · 495 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B5-residual-20-eval/complete.json) |
| B5-residual-20 | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B5-residual-20.json) |
| B6-reference-screen | verified complete | 4 / 4 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-reference-screen.json) |
| B6-reference-extended-0 | verified complete | 274 / 274 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-reference-extended-0/complete.json) |
| B6-reference-extended-0-eval-77 | verified complete | 512 / 512 trials | 398/512 terminal · 464 strict · 36 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-extended-0-eval-77/complete.json) |
| B6-reference-extended-0-eval-153 | verified complete | 512 / 512 trials | 425/512 terminal · 482 strict · 31 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-extended-0-eval-153/complete.json) |
| B6-reference-extended-0-eval-306 | verified complete | 512 / 512 trials | 424/512 terminal · 479 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-extended-0-eval-306/complete.json) |
| B6-reference-extended-1 | verified complete | 274 / 274 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-reference-extended-1/complete.json) |
| B6-reference-extended-1-eval-77 | verified complete | 512 / 512 trials | 410/512 terminal · 466 strict · 41 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-extended-1-eval-77/complete.json) |
| B6-reference-extended-1-eval-153 | verified complete | 512 / 512 trials | 440/512 terminal · 481 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-extended-1-eval-153/complete.json) |
| B6-reference-extended-1-eval-306 | verified complete | 512 / 512 trials | 419/512 terminal · 467 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-extended-1-eval-306/complete.json) |
| B6-reference-extended-rank | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-reference-extended-rank.json) |
| B6-reference-source | verified complete | 1 / 1 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-reference-source.json) |
| B6-residual-screen | verified complete | 4 / 4 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-residual-screen.json) |
| B6-residual-extended-0 | verified complete | 274 / 274 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-residual-extended-0/complete.json) |
| B6-residual-extended-0-eval-77 | verified complete | 512 / 512 trials | 430/512 terminal · 497 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-extended-0-eval-77/complete.json) |
| B6-residual-extended-0-eval-153 | verified complete | 512 / 512 trials | 437/512 terminal · 504 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-extended-0-eval-153/complete.json) |
| B6-residual-extended-0-eval-306 | verified complete | 512 / 512 trials | 433/512 terminal · 497 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-extended-0-eval-306/complete.json) |
| B6-residual-extended-1 | verified complete | 274 / 274 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-residual-extended-1/complete.json) |
| B6-residual-extended-1-eval-77 | verified complete | 512 / 512 trials | 429/512 terminal · 495 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-extended-1-eval-77/complete.json) |
| B6-residual-extended-1-eval-153 | verified complete | 512 / 512 trials | 444/512 terminal · 498 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-extended-1-eval-153/complete.json) |
| B6-residual-extended-1-eval-306 | verified complete | 512 / 512 trials | 431/512 terminal · 490 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-extended-1-eval-306/complete.json) |
| B6-residual-extended-rank | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-residual-extended-rank.json) |
| B6-residual-source | verified complete | 1 / 1 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-residual-source.json) |
| B6-restricted-clean | verified complete | 153 / 153 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-restricted-clean/complete.json) |
| B6-restricted-noise | verified complete | 153 / 153 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-restricted-noise/complete.json) |
| B6-restricted-clean-main | verified complete | 512 / 512 trials | 368/512 terminal · 472 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-main/complete.json) |
| B6-restricted-clean-bias-major | verified complete | 512 / 512 trials | 141/512 terminal · 342 strict · 40 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-bias-major/complete.json) |
| B6-restricted-clean-ou-major | verified complete | 512 / 512 trials | 179/512 terminal · 480 strict · 32 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-ou-major/complete.json) |
| B6-restricted-clean-bias-1 | verified complete | 256 / 256 trials | 178/256 terminal · 237 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-bias-1/complete.json) |
| B6-restricted-clean-bias-3 | verified complete | 256 / 256 trials | 124/256 terminal · 214 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-bias-3/complete.json) |
| B6-restricted-clean-bias-5 | verified complete | 256 / 256 trials | 67/256 terminal · 189 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-bias-5/complete.json) |
| B6-restricted-clean-bias-7.5 | verified complete | 256 / 256 trials | 24/256 terminal · 109 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-bias-7.5/complete.json) |
| B6-restricted-clean-bias-10 | verified complete | 256 / 256 trials | 3/256 terminal · 43 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-bias-10/complete.json) |
| B6-restricted-clean-delay-1 | verified complete | 256 / 256 trials | 193/256 terminal · 234 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-delay-1/complete.json) |
| B6-restricted-clean-delay-2 | verified complete | 256 / 256 trials | 138/256 terminal · 208 strict · 30 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-delay-2/complete.json) |
| B6-restricted-clean-delay-4 | verified complete | 256 / 256 trials | 29/256 terminal · 146 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-clean-delay-4/complete.json) |
| B6-restricted-noise-main | verified complete | 512 / 512 trials | 365/512 terminal · 455 strict · 42 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-main/complete.json) |
| B6-restricted-noise-bias-major | verified complete | 512 / 512 trials | 144/512 terminal · 353 strict · 38 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-bias-major/complete.json) |
| B6-restricted-noise-ou-major | verified complete | 512 / 512 trials | 160/512 terminal · 467 strict · 54 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-ou-major/complete.json) |
| B6-restricted-noise-bias-1 | verified complete | 256 / 256 trials | 179/256 terminal · 237 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-bias-1/complete.json) |
| B6-restricted-noise-bias-3 | verified complete | 256 / 256 trials | 140/256 terminal · 215 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-bias-3/complete.json) |
| B6-restricted-noise-bias-5 | verified complete | 256 / 256 trials | 65/256 terminal · 184 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-bias-5/complete.json) |
| B6-restricted-noise-bias-7.5 | verified complete | 256 / 256 trials | 15/256 terminal · 93 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-bias-7.5/complete.json) |
| B6-restricted-noise-bias-10 | verified complete | 256 / 256 trials | 2/256 terminal · 35 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-bias-10/complete.json) |
| B6-restricted-noise-delay-1 | verified complete | 256 / 256 trials | 173/256 terminal · 230 strict · 23 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-delay-1/complete.json) |
| B6-restricted-noise-delay-2 | verified complete | 256 / 256 trials | 135/256 terminal · 216 strict · 33 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-delay-2/complete.json) |
| B6-restricted-noise-delay-4 | verified complete | 256 / 256 trials | 30/256 terminal · 120 strict · 44 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-restricted-noise-delay-4/complete.json) |
| B6-restricted-gain | verified complete | 22 / 22 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-restricted-gain.json) |
| B6-restricted-25M | conditional extension not justified | 0 / 610 updates | — | — |
| B6-restricted-25M-main | conditional extension not justified | 0 / 512 trials | — | — |
| B6-restricted-25M-bias-major | conditional extension not justified | 0 / 512 trials | — | — |
| B6-restricted-25M-ou-major | conditional extension not justified | 0 / 512 trials | — | — |
| B6-reference-qualified-bias | verified complete | 512 / 512 trials | 143/512 terminal · 372 strict · 35 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-reference-qualified-bias/complete.json) |
| B6-noise-restricted | verified complete | 27 / 27 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-noise-restricted.json) |
| B6-residual-clean | verified complete | 153 / 153 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-residual-clean/complete.json) |
| B6-residual-noise | verified complete | 153 / 153 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-residual-noise/complete.json) |
| B6-residual-clean-main | verified complete | 512 / 512 trials | 438/512 terminal · 499 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-main/complete.json) |
| B6-residual-clean-bias-major | verified complete | 512 / 512 trials | 144/512 terminal · 420 strict · 23 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-bias-major/complete.json) |
| B6-residual-clean-ou-major | verified complete | 512 / 512 trials | 169/512 terminal · 494 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-ou-major/complete.json) |
| B6-residual-clean-bias-1 | verified complete | 256 / 256 trials | 214/256 terminal · 249 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-bias-1/complete.json) |
| B6-residual-clean-bias-3 | verified complete | 256 / 256 trials | 184/256 terminal · 247 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-bias-3/complete.json) |
| B6-residual-clean-bias-5 | verified complete | 256 / 256 trials | 90/256 terminal · 216 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-bias-5/complete.json) |
| B6-residual-clean-bias-7.5 | verified complete | 256 / 256 trials | 8/256 terminal · 98 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-bias-7.5/complete.json) |
| B6-residual-clean-bias-10 | verified complete | 256 / 256 trials | 2/256 terminal · 38 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-bias-10/complete.json) |
| B6-residual-clean-delay-1 | verified complete | 256 / 256 trials | 186/256 terminal · 233 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-delay-1/complete.json) |
| B6-residual-clean-delay-2 | verified complete | 256 / 256 trials | 63/256 terminal · 196 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-delay-2/complete.json) |
| B6-residual-clean-delay-4 | verified complete | 256 / 256 trials | 5/256 terminal · 79 strict · 30 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-clean-delay-4/complete.json) |
| B6-residual-noise-main | verified complete | 512 / 512 trials | 421/512 terminal · 485 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-main/complete.json) |
| B6-residual-noise-bias-major | verified complete | 512 / 512 trials | 163/512 terminal · 415 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-bias-major/complete.json) |
| B6-residual-noise-ou-major | verified complete | 512 / 512 trials | 166/512 terminal · 500 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-ou-major/complete.json) |
| B6-residual-noise-bias-1 | verified complete | 256 / 256 trials | 204/256 terminal · 247 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-bias-1/complete.json) |
| B6-residual-noise-bias-3 | verified complete | 256 / 256 trials | 188/256 terminal · 245 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-bias-3/complete.json) |
| B6-residual-noise-bias-5 | verified complete | 256 / 256 trials | 96/256 terminal · 223 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-bias-5/complete.json) |
| B6-residual-noise-bias-7.5 | verified complete | 256 / 256 trials | 8/256 terminal · 106 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-bias-7.5/complete.json) |
| B6-residual-noise-bias-10 | verified complete | 256 / 256 trials | 1/256 terminal · 45 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-bias-10/complete.json) |
| B6-residual-noise-delay-1 | verified complete | 256 / 256 trials | 187/256 terminal · 238 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-delay-1/complete.json) |
| B6-residual-noise-delay-2 | verified complete | 256 / 256 trials | 65/256 terminal · 180 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-delay-2/complete.json) |
| B6-residual-noise-delay-4 | verified complete | 256 / 256 trials | 2/256 terminal · 69 strict · 37 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-noise-delay-4/complete.json) |
| B6-residual-gain | verified complete | 22 / 22 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-residual-gain.json) |
| B6-residual-25M | verified complete | 610 / 610 updates | — | [artifact](../runs/tactile-goal-control-followup/remaining/B/B6-residual-25M/complete.json) |
| B6-residual-25M-main | verified complete | 512 / 512 trials | 450/512 terminal · 495 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-25M-main/complete.json) |
| B6-residual-25M-bias-major | verified complete | 512 / 512 trials | 180/512 terminal · 404 strict · 24 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-25M-bias-major/complete.json) |
| B6-residual-25M-ou-major | verified complete | 512 / 512 trials | 183/512 terminal · 492 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/B6-residual-25M-ou-major/complete.json) |
| B6-noise-residual | verified complete | 26 / 26 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/B6-noise-residual.json) |
| C1-C6-screen | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/C/shared/seed-0/complete.json) |
| C1-acted-frozen-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-acted-frozen-eval-0/complete.json) |
| C1-acted-frozen-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-acted-frozen-eval-8/complete.json) |
| C1-acted-frozen-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-acted-frozen-eval-16/complete.json) |
| C1-acted-frozen-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-acted-frozen-eval-32/complete.json) |
| C1-acted-frozen-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-acted-frozen-eval-48/complete.json) |
| C2-acted-adapter-only-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-only-eval-0/complete.json) |
| C2-acted-adapter-only-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-only-eval-8/complete.json) |
| C2-acted-adapter-only-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-only-eval-16/complete.json) |
| C2-acted-adapter-only-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-only-eval-32/complete.json) |
| C2-acted-adapter-only-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 34 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-only-eval-48/complete.json) |
| C2-acted-adapter-encoder-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-encoder-eval-0/complete.json) |
| C2-acted-adapter-encoder-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-encoder-eval-8/complete.json) |
| C2-acted-adapter-encoder-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-encoder-eval-16/complete.json) |
| C2-acted-adapter-encoder-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-encoder-eval-32/complete.json) |
| C2-acted-adapter-encoder-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-acted-adapter-encoder-eval-48/complete.json) |
| C3-acted-res05-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res05-eval-0/complete.json) |
| C3-acted-res05-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res05-eval-8/complete.json) |
| C3-acted-res05-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res05-eval-16/complete.json) |
| C3-acted-res05-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res05-eval-32/complete.json) |
| C3-acted-res05-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res05-eval-48/complete.json) |
| C3-acted-res10-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res10-eval-0/complete.json) |
| C3-acted-res10-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res10-eval-8/complete.json) |
| C3-acted-res10-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res10-eval-16/complete.json) |
| C3-acted-res10-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res10-eval-32/complete.json) |
| C3-acted-res10-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res10-eval-48/complete.json) |
| C3-acted-res20-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res20-eval-0/complete.json) |
| C3-acted-res20-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res20-eval-8/complete.json) |
| C3-acted-res20-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res20-eval-16/complete.json) |
| C3-acted-res20-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res20-eval-32/complete.json) |
| C3-acted-res20-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 21 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-acted-res20-eval-48/complete.json) |
| C4-acted-final-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-acted-final-eval-0/complete.json) |
| C4-acted-final-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-acted-final-eval-8/complete.json) |
| C4-acted-final-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-acted-final-eval-16/complete.json) |
| C4-acted-final-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-acted-final-eval-32/complete.json) |
| C4-acted-final-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-acted-final-eval-48/complete.json) |
| C5-acted-full-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-acted-full-eval-0/complete.json) |
| C5-acted-full-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-acted-full-eval-8/complete.json) |
| C5-acted-full-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-acted-full-eval-16/complete.json) |
| C5-acted-full-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-acted-full-eval-32/complete.json) |
| C5-acted-full-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 4 strict · 51 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-acted-full-eval-48/complete.json) |
| C6-acted-random-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-acted-random-eval-0/complete.json) |
| C6-acted-random-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-acted-random-eval-8/complete.json) |
| C6-acted-random-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-acted-random-eval-16/complete.json) |
| C6-acted-random-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-acted-random-eval-32/complete.json) |
| C6-acted-random-eval-48 | verified complete | 512 / 512 trials | 1/512 terminal · 2 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-acted-random-eval-48/complete.json) |
| C1-masked-frozen-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-masked-frozen-eval-0/complete.json) |
| C1-masked-frozen-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-masked-frozen-eval-8/complete.json) |
| C1-masked-frozen-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-masked-frozen-eval-16/complete.json) |
| C1-masked-frozen-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-masked-frozen-eval-32/complete.json) |
| C1-masked-frozen-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 21 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-masked-frozen-eval-48/complete.json) |
| C2-masked-adapter-only-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-only-eval-0/complete.json) |
| C2-masked-adapter-only-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-only-eval-8/complete.json) |
| C2-masked-adapter-only-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-only-eval-16/complete.json) |
| C2-masked-adapter-only-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-only-eval-32/complete.json) |
| C2-masked-adapter-only-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 25 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-only-eval-48/complete.json) |
| C2-masked-adapter-encoder-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-encoder-eval-0/complete.json) |
| C2-masked-adapter-encoder-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-encoder-eval-8/complete.json) |
| C2-masked-adapter-encoder-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-encoder-eval-16/complete.json) |
| C2-masked-adapter-encoder-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-encoder-eval-32/complete.json) |
| C2-masked-adapter-encoder-eval-48 | verified complete | 512 / 512 trials | 1/512 terminal · 5 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-masked-adapter-encoder-eval-48/complete.json) |
| C3-masked-res05-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res05-eval-0/complete.json) |
| C3-masked-res05-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res05-eval-8/complete.json) |
| C3-masked-res05-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res05-eval-16/complete.json) |
| C3-masked-res05-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res05-eval-32/complete.json) |
| C3-masked-res05-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 5 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res05-eval-48/complete.json) |
| C3-masked-res10-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res10-eval-0/complete.json) |
| C3-masked-res10-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res10-eval-8/complete.json) |
| C3-masked-res10-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res10-eval-16/complete.json) |
| C3-masked-res10-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res10-eval-32/complete.json) |
| C3-masked-res10-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res10-eval-48/complete.json) |
| C3-masked-res20-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res20-eval-0/complete.json) |
| C3-masked-res20-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res20-eval-8/complete.json) |
| C3-masked-res20-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res20-eval-16/complete.json) |
| C3-masked-res20-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res20-eval-32/complete.json) |
| C3-masked-res20-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 5 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-masked-res20-eval-48/complete.json) |
| C4-masked-final-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-masked-final-eval-0/complete.json) |
| C4-masked-final-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-masked-final-eval-8/complete.json) |
| C4-masked-final-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-masked-final-eval-16/complete.json) |
| C4-masked-final-eval-32 | verified complete | 128 / 128 trials | 1/128 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-masked-final-eval-32/complete.json) |
| C4-masked-final-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 6 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-masked-final-eval-48/complete.json) |
| C5-masked-full-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-masked-full-eval-0/complete.json) |
| C5-masked-full-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-masked-full-eval-8/complete.json) |
| C5-masked-full-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-masked-full-eval-16/complete.json) |
| C5-masked-full-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-masked-full-eval-32/complete.json) |
| C5-masked-full-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 24 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-masked-full-eval-48/complete.json) |
| C6-masked-random-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-masked-random-eval-0/complete.json) |
| C6-masked-random-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-masked-random-eval-8/complete.json) |
| C6-masked-random-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-masked-random-eval-16/complete.json) |
| C6-masked-random-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-masked-random-eval-32/complete.json) |
| C6-masked-random-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 25 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-masked-random-eval-48/complete.json) |
| C1-scratch-frozen-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-scratch-frozen-eval-0/complete.json) |
| C1-scratch-frozen-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-scratch-frozen-eval-8/complete.json) |
| C1-scratch-frozen-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-scratch-frozen-eval-16/complete.json) |
| C1-scratch-frozen-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-scratch-frozen-eval-32/complete.json) |
| C1-scratch-frozen-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 7 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C1-scratch-frozen-eval-48/complete.json) |
| C2-scratch-adapter-only-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-only-eval-0/complete.json) |
| C2-scratch-adapter-only-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-only-eval-8/complete.json) |
| C2-scratch-adapter-only-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-only-eval-16/complete.json) |
| C2-scratch-adapter-only-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-only-eval-32/complete.json) |
| C2-scratch-adapter-only-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-only-eval-48/complete.json) |
| C2-scratch-adapter-encoder-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-encoder-eval-0/complete.json) |
| C2-scratch-adapter-encoder-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-encoder-eval-8/complete.json) |
| C2-scratch-adapter-encoder-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-encoder-eval-16/complete.json) |
| C2-scratch-adapter-encoder-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-encoder-eval-32/complete.json) |
| C2-scratch-adapter-encoder-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C2-scratch-adapter-encoder-eval-48/complete.json) |
| C3-scratch-res05-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res05-eval-0/complete.json) |
| C3-scratch-res05-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res05-eval-8/complete.json) |
| C3-scratch-res05-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res05-eval-16/complete.json) |
| C3-scratch-res05-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res05-eval-32/complete.json) |
| C3-scratch-res05-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res05-eval-48/complete.json) |
| C3-scratch-res10-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res10-eval-0/complete.json) |
| C3-scratch-res10-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res10-eval-8/complete.json) |
| C3-scratch-res10-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res10-eval-16/complete.json) |
| C3-scratch-res10-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res10-eval-32/complete.json) |
| C3-scratch-res10-eval-48 | verified complete | 512 / 512 trials | 1/512 terminal · 2 strict · 13 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res10-eval-48/complete.json) |
| C3-scratch-res20-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res20-eval-0/complete.json) |
| C3-scratch-res20-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res20-eval-8/complete.json) |
| C3-scratch-res20-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res20-eval-16/complete.json) |
| C3-scratch-res20-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res20-eval-32/complete.json) |
| C3-scratch-res20-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 7 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C3-scratch-res20-eval-48/complete.json) |
| C4-scratch-final-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-scratch-final-eval-0/complete.json) |
| C4-scratch-final-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-scratch-final-eval-8/complete.json) |
| C4-scratch-final-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-scratch-final-eval-16/complete.json) |
| C4-scratch-final-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 1 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-scratch-final-eval-32/complete.json) |
| C4-scratch-final-eval-48 | verified complete | 512 / 512 trials | 1/512 terminal · 5 strict · 23 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C4-scratch-final-eval-48/complete.json) |
| C5-scratch-full-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-scratch-full-eval-0/complete.json) |
| C5-scratch-full-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-scratch-full-eval-8/complete.json) |
| C5-scratch-full-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-scratch-full-eval-16/complete.json) |
| C5-scratch-full-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-scratch-full-eval-32/complete.json) |
| C5-scratch-full-eval-48 | verified complete | 512 / 512 trials | 1/512 terminal · 2 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C5-scratch-full-eval-48/complete.json) |
| C6-scratch-random-eval-0 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-scratch-random-eval-0/complete.json) |
| C6-scratch-random-eval-8 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-scratch-random-eval-8/complete.json) |
| C6-scratch-random-eval-16 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-scratch-random-eval-16/complete.json) |
| C6-scratch-random-eval-32 | verified complete | 128 / 128 trials | 0/128 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-scratch-random-eval-32/complete.json) |
| C6-scratch-random-eval-48 | verified complete | 512 / 512 trials | 0/512 terminal · 3 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C6-scratch-random-eval-48/complete.json) |
| C7-interface | verified complete | 1 / 1 selection | — | [artifact](../runs/tactile-goal-control-followup/C/C7-interface.json) |
| C7-fit-0-acted | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-0/acted.pt) |
| C7-fit-0-masked | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-0/masked.pt) |
| C7-fit-0-shuffled | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-0/shuffled.pt) |
| C7-fit-0-scratch | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-0/scratch.pt) |
| C7-shared-0 | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-online/seed-0/complete.json) |
| C7-0-acted-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-acted-touch/complete.json) |
| C7-0-acted-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-acted-zero/complete.json) |
| C7-0-masked-touch | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-masked-touch/complete.json) |
| C7-0-masked-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 57 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-masked-zero/complete.json) |
| C7-0-shuffled-touch | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-shuffled-touch/complete.json) |
| C7-0-shuffled-zero | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-shuffled-zero/complete.json) |
| C7-0-scratch-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-scratch-touch/complete.json) |
| C7-0-scratch-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-0-scratch-zero/complete.json) |
| C7-fit-1-acted | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-1/acted.pt) |
| C7-fit-1-masked | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-1/masked.pt) |
| C7-fit-1-shuffled | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-1/shuffled.pt) |
| C7-fit-1-scratch | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-1/scratch.pt) |
| C7-shared-1 | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-online/seed-1/complete.json) |
| C7-1-acted-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-acted-touch/complete.json) |
| C7-1-acted-zero | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-acted-zero/complete.json) |
| C7-1-masked-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-masked-touch/complete.json) |
| C7-1-masked-zero | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-masked-zero/complete.json) |
| C7-1-shuffled-touch | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-shuffled-touch/complete.json) |
| C7-1-shuffled-zero | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-shuffled-zero/complete.json) |
| C7-1-scratch-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-scratch-touch/complete.json) |
| C7-1-scratch-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-1-scratch-zero/complete.json) |
| C7-fit-2-acted | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-2/acted.pt) |
| C7-fit-2-masked | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-2/masked.pt) |
| C7-fit-2-shuffled | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-2/shuffled.pt) |
| C7-fit-2-scratch | verified complete | 5,000 / 5,000 updates | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-offline/seed-2/scratch.pt) |
| C7-shared-2 | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/C/replicated-online/seed-2/complete.json) |
| C7-2-acted-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-acted-touch/complete.json) |
| C7-2-acted-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-acted-zero/complete.json) |
| C7-2-masked-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-masked-touch/complete.json) |
| C7-2-masked-zero | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 21 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-masked-zero/complete.json) |
| C7-2-shuffled-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-shuffled-touch/complete.json) |
| C7-2-shuffled-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-shuffled-zero/complete.json) |
| C7-2-scratch-touch | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-scratch-touch/complete.json) |
| C7-2-scratch-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/C/rollouts/evaluation/stock/C7-2-scratch-zero/complete.json) |
| C7-independent-adapter-encoder-acted-start | verified complete | 512 / 512 trials | 0/512 terminal · 2 strict · 28 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-adapter-encoder-acted-start/complete.json) |
| C7-independent-adapter-encoder-acted | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/remaining/C/C7-independent-adapter-encoder-acted/seed-0/complete.json) |
| C7-independent-adapter-encoder-acted-eval | verified complete | 512 / 512 trials | 0/512 terminal · 4 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-adapter-encoder-acted-eval/complete.json) |
| C7-independent-adapter-encoder-acted-gate | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-independent-adapter-encoder-acted-gate.json) |
| C7-independent-adapter-encoder-acted-5M | conditional extension not justified | 0 / 3,440,640 queries | — | — |
| C7-independent-adapter-encoder-acted-5M-eval | conditional extension not justified | 0 / 512 trials | — | — |
| C7-independent-adapter-encoder-scratch-start | verified complete | 512 / 512 trials | 0/512 terminal · 1 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-adapter-encoder-scratch-start/complete.json) |
| C7-independent-adapter-encoder-scratch | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/remaining/C/C7-independent-adapter-encoder-scratch/seed-0/complete.json) |
| C7-independent-adapter-encoder-scratch-eval | verified complete | 512 / 512 trials | 0/512 terminal · 4 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-adapter-encoder-scratch-eval/complete.json) |
| C7-independent-adapter-encoder-scratch-gate | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-independent-adapter-encoder-scratch-gate.json) |
| C7-independent-adapter-encoder-scratch-5M | conditional extension not justified | 0 / 3,440,640 queries | — | — |
| C7-independent-adapter-encoder-scratch-5M-eval | conditional extension not justified | 0 / 512 trials | — | — |
| C7-independent-random-acted-start | verified complete | 512 / 512 trials | 0/512 terminal · 4 strict · 22 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-random-acted-start/complete.json) |
| C7-independent-random-acted | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/remaining/C/C7-independent-random-acted/seed-0/complete.json) |
| C7-independent-random-acted-eval | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 46 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-random-acted-eval/complete.json) |
| C7-independent-random-acted-gate | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-independent-random-acted-gate.json) |
| C7-independent-random-acted-5M | conditional extension not justified | 0 / 3,440,640 queries | — | — |
| C7-independent-random-acted-5M-eval | conditional extension not justified | 0 / 512 trials | — | — |
| C7-independent-random-scratch-start | verified complete | 512 / 512 trials | 0/512 terminal · 5 strict · 16 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-random-scratch-start/complete.json) |
| C7-independent-random-scratch | verified complete | 1,572,864 / 1,572,864 queries | — | [artifact](../runs/tactile-goal-control-followup/remaining/C/C7-independent-random-scratch/seed-0/complete.json) |
| C7-independent-random-scratch-eval | verified complete | 512 / 512 trials | 0/512 terminal · 0 strict · 38 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-independent-random-scratch-eval/complete.json) |
| C7-independent-random-scratch-gate | verified complete | 2 / 2 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-independent-random-scratch-gate.json) |
| C7-independent-random-scratch-5M | conditional extension not justified | 0 / 3,440,640 queries | — | — |
| C7-independent-random-scratch-5M-eval | conditional extension not justified | 0 / 512 trials | — | — |
| C7-independent-two-interfaces | verified complete | 12 / 12 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-independent-two-interfaces.json) |
| C7-robust-acted-0-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-clean/complete.json) |
| C7-robust-acted-0-gain | verified complete | 384 / 384 trials | 1/384 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-gain/complete.json) |
| C7-robust-acted-0-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-noise/complete.json) |
| C7-robust-acted-0-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-dropout/complete.json) |
| C7-robust-acted-0-delay | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-delay/complete.json) |
| C7-robust-acted-0-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-swap/complete.json) |
| C7-robust-acted-0-hold | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-hold/complete.json) |
| C7-robust-acted-0-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-0-zero/complete.json) |
| C7-robust-masked-0-clean | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-clean/complete.json) |
| C7-robust-masked-0-gain | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-gain/complete.json) |
| C7-robust-masked-0-noise | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-noise/complete.json) |
| C7-robust-masked-0-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-dropout/complete.json) |
| C7-robust-masked-0-delay | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-delay/complete.json) |
| C7-robust-masked-0-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-swap/complete.json) |
| C7-robust-masked-0-hold | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-hold/complete.json) |
| C7-robust-masked-0-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 57 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-0-zero/complete.json) |
| C7-robust-shuffled-0-clean | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-clean/complete.json) |
| C7-robust-shuffled-0-gain | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-gain/complete.json) |
| C7-robust-shuffled-0-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-noise/complete.json) |
| C7-robust-shuffled-0-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-dropout/complete.json) |
| C7-robust-shuffled-0-delay | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-delay/complete.json) |
| C7-robust-shuffled-0-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-swap/complete.json) |
| C7-robust-shuffled-0-hold | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-hold/complete.json) |
| C7-robust-shuffled-0-zero | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-0-zero/complete.json) |
| C7-robust-scratch-0-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-clean/complete.json) |
| C7-robust-scratch-0-gain | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-gain/complete.json) |
| C7-robust-scratch-0-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-noise/complete.json) |
| C7-robust-scratch-0-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-dropout/complete.json) |
| C7-robust-scratch-0-delay | verified complete | 384 / 384 trials | 1/384 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-delay/complete.json) |
| C7-robust-scratch-0-swap | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-swap/complete.json) |
| C7-robust-scratch-0-hold | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-hold/complete.json) |
| C7-robust-scratch-0-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-0-zero/complete.json) |
| C7-robust-acted-1-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-clean/complete.json) |
| C7-robust-acted-1-gain | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 10 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-gain/complete.json) |
| C7-robust-acted-1-noise | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-noise/complete.json) |
| C7-robust-acted-1-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-dropout/complete.json) |
| C7-robust-acted-1-delay | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 29 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-delay/complete.json) |
| C7-robust-acted-1-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-swap/complete.json) |
| C7-robust-acted-1-hold | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 0 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-hold/complete.json) |
| C7-robust-acted-1-zero | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 27 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-1-zero/complete.json) |
| C7-robust-masked-1-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 19 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-clean/complete.json) |
| C7-robust-masked-1-gain | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-gain/complete.json) |
| C7-robust-masked-1-noise | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-noise/complete.json) |
| C7-robust-masked-1-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-dropout/complete.json) |
| C7-robust-masked-1-delay | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 11 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-delay/complete.json) |
| C7-robust-masked-1-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 15 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-swap/complete.json) |
| C7-robust-masked-1-hold | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-hold/complete.json) |
| C7-robust-masked-1-zero | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-1-zero/complete.json) |
| C7-robust-shuffled-1-clean | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-clean/complete.json) |
| C7-robust-shuffled-1-gain | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-gain/complete.json) |
| C7-robust-shuffled-1-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-noise/complete.json) |
| C7-robust-shuffled-1-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-dropout/complete.json) |
| C7-robust-shuffled-1-delay | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 25 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-delay/complete.json) |
| C7-robust-shuffled-1-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 12 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-swap/complete.json) |
| C7-robust-shuffled-1-hold | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-hold/complete.json) |
| C7-robust-shuffled-1-zero | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 9 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-1-zero/complete.json) |
| C7-robust-scratch-1-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-clean/complete.json) |
| C7-robust-scratch-1-gain | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 17 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-gain/complete.json) |
| C7-robust-scratch-1-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 23 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-noise/complete.json) |
| C7-robust-scratch-1-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 14 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-dropout/complete.json) |
| C7-robust-scratch-1-delay | verified complete | 384 / 384 trials | 0/384 terminal · 3 strict · 40 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-delay/complete.json) |
| C7-robust-scratch-1-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 28 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-swap/complete.json) |
| C7-robust-scratch-1-hold | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-hold/complete.json) |
| C7-robust-scratch-1-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 18 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-1-zero/complete.json) |
| C7-robust-acted-2-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-clean/complete.json) |
| C7-robust-acted-2-gain | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-gain/complete.json) |
| C7-robust-acted-2-noise | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-noise/complete.json) |
| C7-robust-acted-2-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-dropout/complete.json) |
| C7-robust-acted-2-delay | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-delay/complete.json) |
| C7-robust-acted-2-swap | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-swap/complete.json) |
| C7-robust-acted-2-hold | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-hold/complete.json) |
| C7-robust-acted-2-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 8 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-acted-2-zero/complete.json) |
| C7-robust-masked-2-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 4 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-clean/complete.json) |
| C7-robust-masked-2-gain | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-gain/complete.json) |
| C7-robust-masked-2-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-noise/complete.json) |
| C7-robust-masked-2-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-dropout/complete.json) |
| C7-robust-masked-2-delay | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-delay/complete.json) |
| C7-robust-masked-2-swap | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-swap/complete.json) |
| C7-robust-masked-2-hold | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-hold/complete.json) |
| C7-robust-masked-2-zero | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 21 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-masked-2-zero/complete.json) |
| C7-robust-shuffled-2-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-clean/complete.json) |
| C7-robust-shuffled-2-gain | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 2 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-gain/complete.json) |
| C7-robust-shuffled-2-noise | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 5 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-noise/complete.json) |
| C7-robust-shuffled-2-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-dropout/complete.json) |
| C7-robust-shuffled-2-delay | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 7 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-delay/complete.json) |
| C7-robust-shuffled-2-swap | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-swap/complete.json) |
| C7-robust-shuffled-2-hold | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-hold/complete.json) |
| C7-robust-shuffled-2-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 20 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-shuffled-2-zero/complete.json) |
| C7-robust-scratch-2-clean | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-clean/complete.json) |
| C7-robust-scratch-2-gain | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-gain/complete.json) |
| C7-robust-scratch-2-noise | verified complete | 384 / 384 trials | 0/384 terminal · 1 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-noise/complete.json) |
| C7-robust-scratch-2-dropout | verified complete | 384 / 384 trials | 0/384 terminal · 2 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-dropout/complete.json) |
| C7-robust-scratch-2-delay | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 6 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-delay/complete.json) |
| C7-robust-scratch-2-swap | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-swap/complete.json) |
| C7-robust-scratch-2-hold | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 1 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-hold/complete.json) |
| C7-robust-scratch-2-zero | verified complete | 384 / 384 trials | 0/384 terminal · 0 strict · 3 drops | [artifact](../runs/tactile-goal-control-followup/remaining/rollouts/evaluation/stock/C7-robust-scratch-2-zero/complete.json) |
| C7-robustness-paired | verified complete | 36,864 / 36,864 samples | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-sensor-paired.json) |
| C7-low-label-trigger | verified complete | 12 / 12 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-low-label-trigger.json) |
| C7-label-.01-0-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-0-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-0-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-0-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-0-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-0-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-0-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-0-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-1-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-1-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-1-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-1-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-1-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-1-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-1-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-1-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-2-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-2-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-2-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-2-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-2-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-2-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.01-2-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.01-2-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-0-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-0-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-0-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-0-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-0-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-0-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-0-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-0-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-1-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-1-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-1-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-1-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-1-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-1-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-1-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-1-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-2-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-2-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-2-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-2-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-2-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-2-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-.10-2-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-.10-2-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-0-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-0-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-0-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-0-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-0-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-0-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-0-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-0-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-1-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-1-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-1-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-1-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-1-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-1-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-1-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-1-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-2-acted | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-2-acted-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-2-masked | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-2-masked-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-2-shuffled | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-2-shuffled-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-label-1-2-scratch | conditional extension not justified | 0 / 5,000 updates | — | — |
| C7-label-1-2-scratch-eval | conditional extension not justified | 0 / 384 trials | — | — |
| C7-robustness | verified complete | 38 / 38 aggregate | — | [artifact](../runs/tactile-goal-control-followup/remaining/reports/C7-robustness.json) |

## GAWM stage-by-stage execution

| Stage | Status | Verified / planned budget | Artifact or recorded blocker |

|---|---|---:|---|

| G0-mixed | verified complete | 512 / 512 episodes | [artifact](../runs/tactile-gawm/G0/mixed/complete.json) |
| G0-half-turn | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G0/half-turn/complete.json) |
| G0-haar | verified complete | 512 / 512 episodes | [artifact](../runs/tactile-gawm/G0/haar/complete.json) |
| G0-hold | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G0/hold/complete.json) |
| G0-qualification | verified complete | 1 / 1 qualified | [artifact](../runs/tactile-gawm/G0/teacher_qualification.json) |
| G2-validation | verified complete | 1 / 1 verified | [artifact](../runs/tactile-gawm/G2/complete.json) |
| G1-smoke | verified complete | 192 / 192 episodes | [artifact](../runs/tactile-gawm/G1/smoke/complete.json) |
| G1-sizing | verified complete | 1,536 / 1,536 episodes | [artifact](../runs/tactile-gawm/G1/sizing/complete.json) |
| G1-offline | verified complete | 10,000 / 10,000 episodes | [artifact](../runs/tactile-gawm/G1/offline/complete.json) |
| G3-M0-84201 | verified complete | 25,000 / 25,000 updates | [artifact](../runs/tactile-gawm/G3/M0-84201/complete.json) |
| G3-M1-84201 | verified complete | 25,000 / 25,000 updates | [artifact](../runs/tactile-gawm/G3/M1-84201/complete.json) |
| G4-M1-motor | verified complete | 10,000 / 10,000 updates | [artifact](../runs/tactile-gawm/G4/M1/complete.json) |
| G4-M1-mixed | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G4/G4-M1-mixed/complete.json) |
| G4-M1-haar | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G4/G4-M1-haar/complete.json) |
| G4-M1-half-turn | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M1-half-turn/complete.json) |
| G4-M1-hold | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M1-hold/complete.json) |
| G3-M2-84201 | verified complete | 25,000 / 25,000 updates | [artifact](../runs/tactile-gawm/G3/M2-84201/complete.json) |
| G4-M2-motor | verified complete | 10,000 / 10,000 updates | [artifact](../runs/tactile-gawm/G4/M2/complete.json) |
| G4-M2-mixed | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G4/G4-M2-mixed/complete.json) |
| G4-M2-half-turn | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M2-half-turn/complete.json) |
| G4-M2-hold | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M2-hold/complete.json) |
| G3-M3-84201 | verified complete | 25,000 / 25,000 updates | [artifact](../runs/tactile-gawm/G3/M3-84201/complete.json) |
| G4-M3-motor | verified complete | 10,000 / 10,000 updates | [artifact](../runs/tactile-gawm/G4/M3/complete.json) |
| G4-M3-mixed | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G4/G4-M3-mixed/complete.json) |
| G4-M3-half-turn | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M3-half-turn/complete.json) |
| G4-M3-hold | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M3-hold/complete.json) |
| G3-M4-84201 | verified complete | 25,000 / 25,000 updates | [artifact](../runs/tactile-gawm/G3/M4-84201/complete.json) |
| G4-M4-motor | verified complete | 10,000 / 10,000 updates | [artifact](../runs/tactile-gawm/G4/M4/complete.json) |
| G4-M4-mixed | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G4/G4-M4-mixed/complete.json) |
| G4-M4-half-turn | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M4-half-turn/complete.json) |
| G4-M4-hold | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M4-hold/complete.json) |
| G3-shuffled-84201 | pending | 0 / 25,000 updates | Process exited -15. See runs/tactile-gawm/logs/G3-shuffled-84201-8703628.log |
| G4-shuffled-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G4-shuffled-mixed | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G4-shuffled-half-turn | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G4-shuffled-hold | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G3-actionless-84201 | pending | 0 / 25,000 updates | Process exited -15. See runs/tactile-gawm/logs/G3-actionless-84201-8703629.log |
| G3-sensory-idm-84201 | pending | 0 / 25,000 updates | Process exited -15. See runs/tactile-gawm/logs/G3-sensory-idm-84201-8703630.log |
| G4-M0-motor | verified complete | 10,000 / 10,000 updates | [artifact](../runs/tactile-gawm/G4/M0/complete.json) |
| G4-M0-mixed | verified complete | 256 / 256 episodes | [artifact](../runs/tactile-gawm/G4/G4-M0-mixed/complete.json) |
| G4-M0-half-turn | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M0-half-turn/complete.json) |
| G4-M0-hold | verified complete | 128 / 128 episodes | [artifact](../runs/tactile-gawm/G4/G4-M0-hold/complete.json) |
| G5-probe-M0 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-M1 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-M2 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-M3 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-M4 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-shuffled | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-actionless | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-probe-sensory-idm | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-O0-84201 | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G5-probe-O0 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-O0-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G5-O0-physical | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G5-O1-84201 | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G5-probe-O1 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-O1-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G5-O1-physical | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G5-O2-84201 | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G5-probe-O2 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-O2-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G5-O2-physical | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G5-O3-84201 | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G5-probe-O3 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-O3-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G5-O3-physical | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G5-counterfactual-M0 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-counterfactual-M1 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-counterfactual-M2 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-counterfactual-M3 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-counterfactual-M4 | blocked | 0 / 128 trials | Waiting for required verified stage |
| G5-counterfactual-shuffled | blocked | 0 / 128 trials | Waiting for required verified stage |
| G6-M0-mixed-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M0-half-turn-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M0-hold-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M1-mixed-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M1-half-turn-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M1-hold-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M2-mixed-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M2-half-turn-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M2-hold-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-mixed-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M3-half-turn-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-hold-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-P1-mixed | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M3-P1-half-turn | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-P1-hold | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-P3-mixed | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M3-P3-half-turn | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-P3-hold | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-horizon-3 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-horizon-5 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-horizon-15 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M3-horizon-20 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M4-mixed-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M4-half-turn-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-M4-hold-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-shuffled-mixed-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-shuffled-half-turn-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-shuffled-hold-P2 | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-O0-oracle-planner | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G6-M3-ensemble-86201 | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G6-M3-ensemble-86202 | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G6-M3-ensemble-86203 | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G6-M3-ensemble-eval | blocked | 0 / 128 episodes | Waiting for required verified stage |
| G6-locked-M0-P0 | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G6-locked-M0-P2 | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G6-locked-M1-P0 | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G6-locked-M1-P2 | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G6-locked-M3-P0 | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G6-locked-M3-P2 | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G7-collect | blocked | 0 / 1,048,576 transitions | Waiting for required verified stage |
| G7-M0-adapt | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G7-M0-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G7-M0-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G7-M0-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G7-M1-adapt | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G7-M1-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G7-M1-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G7-M1-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G7-M3-adapt | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G7-M3-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G7-M3-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G7-M3-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G8-dagger | blocked | 0 / 1,572,864 transitions | Waiting for required verified stage |
| G8-M0-adapt | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G8-M0-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G8-M0-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G8-M3-adapt | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G8-M3-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G8-M3-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G8-M3-frozen-adapt | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G8-M3-frozen-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G8-M3-frozen-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-residual-M3-05 | blocked | 0 / 1,048,576 decisions | Waiting for required verified stage |
| G9-M3-05-32 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-residual-M3-10 | blocked | 0 / 10,027,008 decisions | Waiting for required verified stage |
| G9-M3-10-77 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-M3-10-153 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-M3-10-229 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-M3-10-306 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-residual-M3-20 | blocked | 0 / 1,048,576 decisions | Waiting for required verified stage |
| G9-M3-20-32 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-residual-M0-10 | blocked | 0 / 10,027,008 decisions | Waiting for required verified stage |
| G9-M0-10-77 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-M0-10-153 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-M0-10-229 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G9-M0-10-306 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M0-84202 | blocked | 0 / 25,000 updates | Waiting for required verified stage |
| G10-M0-84202-proposal-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G10-M0-84202-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M0-84202-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M1-84202 | blocked | 0 / 25,000 updates | Waiting for required verified stage |
| G10-M1-84202-proposal-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G10-M1-84202-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M1-84202-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M3-84202 | blocked | 0 / 25,000 updates | Waiting for required verified stage |
| G10-M3-84202-proposal-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G10-M3-84202-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M3-84202-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M0-84203 | blocked | 0 / 25,000 updates | Waiting for required verified stage |
| G10-M0-84203-proposal-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G10-M0-84203-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M0-84203-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M1-84203 | blocked | 0 / 25,000 updates | Waiting for required verified stage |
| G10-M1-84203-proposal-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G10-M1-84203-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M1-84203-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M3-84203 | blocked | 0 / 25,000 updates | Waiting for required verified stage |
| G10-M3-84203-proposal-motor | blocked | 0 / 10,000 updates | Waiting for required verified stage |
| G10-M3-84203-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-M3-84203-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-clean | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-gain | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-dropout | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-noise | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-delay | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-mass | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-friction | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M3-actuator | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-clean | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-gain | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-dropout | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-noise | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-delay | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-mass | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-friction | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-robust-M0-actuator | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-shared-online-84202 | blocked | 0 / 1,048,576 transitions | Waiting for required verified stage |
| G10-adapt-M0-84202 | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G10-M0-84202-adapt-proposal-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G10-adapt-M0-84202-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M0-84202-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M1-84202 | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G10-M1-84202-adapt-proposal-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G10-adapt-M1-84202-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M1-84202-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M3-84202 | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G10-M3-84202-adapt-proposal-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G10-adapt-M3-84202-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M3-84202-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-shared-online-84203 | blocked | 0 / 1,048,576 transitions | Waiting for required verified stage |
| G10-adapt-M0-84203 | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G10-M0-84203-adapt-proposal-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G10-adapt-M0-84203-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M0-84203-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M1-84203 | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G10-M1-84203-adapt-proposal-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G10-adapt-M1-84203-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M1-84203-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M3-84203 | blocked | 0 / 8,000 updates | Waiting for required verified stage |
| G10-M3-84203-adapt-proposal-motor | blocked | 0 / 5,000 updates | Waiting for required verified stage |
| G10-adapt-M3-84203-P0 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G10-adapt-M3-84203-P2 | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G11-M3-mixed | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M3-haar | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M3-half-turn | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M3-hold | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G11-M3-polar | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M3-world-y | blocked | 0 / 1,440 episodes | Waiting for required verified stage |
| G11-M0-mixed | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M0-haar | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M0-half-turn | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M0-hold | blocked | 0 / 256 episodes | Waiting for required verified stage |
| G11-M0-polar | blocked | 0 / 512 episodes | Waiting for required verified stage |
| G11-M0-world-y | blocked | 0 / 1,440 episodes | Waiting for required verified stage |
| G11-geometry | blocked | 0 / 0  | Conditional transfer requires meaningful nominal tactile control and a compatible teacher |
