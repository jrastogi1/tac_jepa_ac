# Multimodal JEPA representation qualification

## Executive summary

S0, J0 and J1 completed exactly 5,000 encoder updates. S0 trained with physical supervision. J0 used same-time cross-modal JEPA optimization following supervised visual initialization. J1 combined physical supervision and JEPA. The original checkpoints and J0 controls were preserved. The diagnostic campaign froze the encoders and corrected a masking-unit bug in the original evaluator.

**J1 retained tactile information about current cube geometry, while strict blind reset-relative tracking remained weak.** The reliability sweep showed that probe data and initialization explained part of the apparent geometry deficit. The rotation experiments isolated symmetry-representative switching as a cause of catastrophic early errors. Even after addressing it, strict blind accumulated rotation remained far outside the task’s 5° criterion. The residual ambiguity between encoder information loss and sensor observability remains unresolved.

Matched frozen probe results through optimizer update 5,000. S0 uses supervised optimization. J0 uses JEPA-only optimization following supervised visual initialization. J1 combines clean physical supervision with masked cross-modal JEPA. Each arm uses the same initialized causal encoder, training sample stream and optimizer budget. A fully blind trajectory has no visual history from reset.

The AP-JEPA teacher serves only as an evaluation reference on the same 32 recorded held-out episodes. The 320 inspected E3 replay archives lack synchronized RGB. The matched training stream therefore uses Stage 1 and action-diverse replay, including Stage 1 exploration. The earlier T2 result averaged 57.70° of accumulated error on a different 208-episode bank with a different architecture and longer budget. That result provides historical context for the masking experiment.

## Frozen MLP readouts

| Arm | Mask | Absolute median ° | Geometry median ° | Accumulated median / P90 ° | Incremental median ° | Position RMSE mm | Context rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 | 0% | 10.06 | 34.49 | 13.70 / 23.17 | 4.36 | 5.61 | 10.7 |
| S0 | 25% | 14.23 | 33.27 | 19.05 / 29.01 | 3.94 | 11.80 | 10.7 |
| S0 | 50% | 24.29 | 33.96 | 32.39 / 53.61 | 3.54 | 18.85 | 11.0 |
| S0 | 75% | 55.12 | 36.84 | 62.95 / 153.39 | 3.05 | 25.94 | 10.5 |
| S0 | 100% | 121.92 | 29.78 | 143.27 / 169.23 | 0.84 | 30.17 | 3.0 |
| J0 | 0% | 25.90 | 38.95 | 28.58 / 51.67 | 2.99 | 42.51 | 7.9 |
| J0 | 25% | 25.27 | 37.20 | 29.18 / 59.24 | 2.64 | 41.50 | 7.8 |
| J0 | 50% | 24.56 | 42.81 | 34.65 / 67.37 | 2.88 | 42.34 | 7.8 |
| J0 | 75% | 40.62 | 37.50 | 53.57 / 92.48 | 2.94 | 39.35 | 8.4 |
| J0 | 100% | 139.26 | 41.75 | 126.18 / 159.96 | 0.54 | 33.24 | 6.6 |
| J1 | 0% | 12.07 | 29.45 | 16.62 / 23.89 | 3.28 | 6.03 | 11.7 |
| J1 | 25% | 15.17 | 28.12 | 18.16 / 34.15 | 3.57 | 8.65 | 11.8 |
| J1 | 50% | 19.96 | 30.34 | 24.79 / 39.92 | 2.96 | 9.82 | 12.1 |
| J1 | 75% | 32.61 | 33.38 | 42.54 / 100.99 | 3.00 | 12.02 | 12.4 |
| J1 | 100% | 130.24 | 19.17 | 137.10 / 173.22 | 1.56 | 16.54 | 6.5 |

The probe JSON files also contain linear readouts, every evaluation horizon, contact transitions, individual cohorts, velocity readouts, coordinate variances and the matched AP-JEPA reference. Color-face orientation under blind input is diagnostic. Symmetry-invariant geometry and explicit reset-relative rotation are the blind comparison metrics.

## Comparative findings

S0's clean accumulated median changed from 82.09° to 13.70°. J0 changed from 82.09° to 28.58°. J1 changed from 82.09° to 16.62°.

S0 had the lowest clean accumulated median. J0 had the lowest blind accumulated median. J1 had the lowest blind geometric median. Its blind median is 126.18° against 143.09° for identity on the same episodes. The frozen AP-JEPA reference scored 2.74° median and 10.04° P90 with full vision.

From clean input to blind input, accumulated median changed by +129.57° for S0, +97.60° for J0, +120.48° for J1.

| Arm | Blind matched L1 | Blind shuffled L1 | Blind EMA rank | Blind predicted rank |
|---|---:|---:|---:|---:|
| J0 | 0.8402 | 0.8476 | 6.9 | 3.9 |
| J1 | 0.6856 | 0.9357 | 11.3 | 5.6 |

The maximum logged J1 weighted JEPA-to-physical gradient ratio on the shared GRU and projection was 0.643.

[Comparison curves](multimodal-qualification-figures/comparison.png) · [Training and validation curves](multimodal-qualification-figures/training-curves.png) · [GPU ledger](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/ledger.json)


## Protocol correction and execution

All three original encoders reached 5,000 updates. The legacy evaluation sent fractions to an integer-quarter mask and labeled a 25% mask as blind. Training supplied integer quarters. The corrected pipeline rejects incompatible input types and archives prior evaluations as invalid. CPU tests checked both cameras, fresh blind history, RGB invariance, noncommuting rotations, half-turns and pre-action labels.

The 32 previously studied recordings are development episodes. A distinct 32-episode group from the AP-JEPA offline recordings provides an additional holdout for final readout comparisons. The two groups use separate reset seeds. Native heads and the frozen probe share inputs and histories for the controlled comparison.

## Evaluation populations

The recurring 32-episode development bank was used to compare checkpoints. A separate, reset-disjoint 32-episode final bank was used in the readout diagnostics. The probe reliability experiment also used a distinct 32-episode validation bank for readout selection. Both angular error and apparent improvement can shift with episode composition and survival. The machine-readable results include counts, cohort summaries, contact-aligned windows and fixed-survivor comparisons. Training replication is limited to a single encoder per arm. The three-seed sweep measures probe initialization variability.

![Corrected learning and masking curves](multimodal-qualification-figures/comparison.png)

## Strict blind accumulated rotation

| Arm | Bank | R0 absolute | R1 causal symmetry | R2 increment integration | R3 direct probe | Identity |
|---|---|---:|---:|---:|---:|---:|
| S0 | dev | 143.27° | 107.47° | 135.37° | 127.48° | 143.09° |
| S0 | holdout | 133.43° | 119.36° | 124.16° | 124.21° | 124.07° |
| J0 | dev | 126.18° | 139.13° | 129.36° | 135.14° | 143.09° |
| J0 | holdout | 122.35° | 115.72° | 127.08° | 114.78° | 124.07° |
| J1 | dev | 137.10° | 141.53° | 119.68° | 120.92° | 143.09° |
| J1 | holdout | 139.25° | 124.55° | 115.80° | 139.00° | 124.07° |

The rotation data includes time-specific identity, activity-conditioned metrics, jump and representative-switch rates, and privileged oracle variants. Oracle alignment uses simulator labels for localization only.

## Initial-state recovery and modality ablations

| Arm | Initial geometry at reset | At decision 16 | At decision 256 | Initial position RMSE at reset | At decision 256 |
|---|---:|---:|---:|---:|---:|
| S0 | 38.69 | 37.19 | 36.69 | 11.73 | 12.68 |
| J0 | 33.88 | 33.48 | 40.98 | 11.91 | 11.77 |
| J1 | 37.52 | 39.49 | 42.13 | 11.99 | 14.98 |

Geometry is in degrees and position in millimetres. This table holds the episode population fixed through decision 256. The diagnostic JSON also includes the full survivor curves, contact-aligned values, cohort breakdowns and modality ablations.

## Probe adequacy and statistical comparisons

| Arm | Clean geometry median at 200 updates | At 800 updates | Native head |
|---|---:|---:|---:|
| S0 | 23.40° | 22.54° | 9.83° |
| J0 | 28.12° | 27.65° | — |
| J1 | 20.16° | 20.67° | 10.06° |

The bootstrap uses 10,000 paired resamples of episode means. It describes variation across episodes for these fitted models. The main tables use pooled-frame medians. Comparisons across masks and readouts are exploratory.

| Mask | J1 minus S0 accumulated mean, development | Holdout |
|---|---|---|
| 0% | +1.63° [-0.15, +3.33] | +2.99° [+1.14, +4.98] |
| 25% | -0.71° [-2.58, +1.30] | +3.09° [+0.58, +5.72] |
| 50% | -5.55° [-9.74, -1.86] | -1.75° [-5.29, +1.94] |
| 75% | -18.91° [-31.18, -7.64] | -25.84° [-36.45, -15.63] |
| 100% | +3.28° [-9.53, +15.47] | +7.83° [-3.47, +19.31] |

## Stopping decision

The leading development readout, S0 with R1, recorded a holdout blind accumulated median of 119.36°. Use the qualified AP-JEPA orientation reference and neural representations as separate experimental conditions in any later masking work. A future S1 control should expose supervised training to the same masks as J1 to distinguish masking exposure from JEPA. Retrospective estimation along replay is a diagnostic of information availability. An embodied intervention is required to test learned information acquisition.

[Matched probes and convergence](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/role-0.json) · [Rotation diagnostics](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/role-1.json) · [Retrospective, temporal, ablation and gradient diagnostics](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/role-2.json) · [Bootstrap](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/bootstrap.json) · [Invalid historical results](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/invalid-mask-evaluations/INVALID.md) · [Numerical tests](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/numerical-tests.json)

## Blind latent geometry and temporal discrimination

| Arm | Geometry median | Position RMSE | Matched normalized L1 | Within episode | Across episodes |
|---|---:|---:|---:|---:|---:|
| S0 | 19.76° | 25.06 mm | — | — | — |
| J0 | 34.79° | 27.23 mm | 0.8610 | 0.8638 | 0.8258 |
| J1 | 12.42° | 14.57 mm | 0.6899 | 0.7391 | 0.9182 |

| J1 gradient group | Mean weighted JEPA / physical norm | Mean cosine | Samples |
|---|---:|---:|---:|
| visual | 0.916 | +0.025 | 48 |
| fuse | 0.654 | +0.096 | 48 |
| tactile | 0.511 | +0.034 | 48 |
| hand | 0.526 | +0.078 | 48 |
| gru latent | 0.579 | +0.096 | 48 |

[Blind rotation readout curves](multimodal-qualification-figures/blind-rotation-readouts.png)


## Probe reliability and generalization

The reliability sweep uses frozen S0 and J1 encoders at 2,000 and 5,000 updates. Fit sets are nested and balanced across the four cohorts. It uses 32 independent validation episodes and a separate 32-episode final bank. The fixed-budget series continues through 2,000 updates. The early-stopped result restores the checkpoint with the lowest sum of normalized validation losses among checkpoints saved every 100 updates.

| Arm | Encoder update | Mask | Probe episodes | Best fit update | Final geometry at 200 → 2,000 fit updates | Final geometry at selected fit | Native geometry | Selected absolute-derived geometry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | 2,000 | 0% | 48 | 100 | 28.61° → 34.87° | 29.31° | 13.77° | 14.81° |
| S0 | 2,000 | 0% | 128 | 100 | 20.27° → 23.20° | 18.72° | 13.77° | 11.40° |
| S0 | 2,000 | 0% | 256 | 200 | 11.88° → 13.59° | 11.88° | 13.77° | 8.77° |
| S0 | 2,000 | 100% | 48 | 1,700 | 23.27° → 27.56° | 29.64° | 26.72° | 42.87° |
| S0 | 2,000 | 100% | 128 | 1,100 | 17.57° → 18.29° | 17.47° | 26.72° | 41.85° |
| S0 | 2,000 | 100% | 256 | 1,600 | 17.30° → 16.69° | 15.57° | 26.72° | 42.43° |
| S0 | 5,000 | 0% | 48 | 200 | 29.03° → 26.57° | 29.03° | 9.83° | 9.76° |
| S0 | 5,000 | 0% | 128 | 300 | 20.69° → 21.25° | 19.53° | 9.83° | 6.45° |
| S0 | 5,000 | 0% | 256 | 300 | 8.25° → 9.38° | 7.68° | 9.83° | 5.94° |
| S0 | 5,000 | 100% | 48 | 100 | 26.41° → 26.33° | 27.93° | 43.68° | 43.42° |
| S0 | 5,000 | 100% | 128 | 1,700 | 19.31° → 20.08° | 18.85° | 43.68° | 47.58° |
| S0 | 5,000 | 100% | 256 | 1,100 | 18.75° → 17.22° | 17.70° | 43.68° | 44.06° |
| J1 | 2,000 | 0% | 48 | 100 | 33.28° → 32.64° | 29.07° | 13.66° | 13.01° |
| J1 | 2,000 | 0% | 128 | 100 | 14.55° → 19.97° | 13.87° | 13.66° | 9.18° |
| J1 | 2,000 | 0% | 256 | 200 | 13.47° → 16.79° | 13.47° | 13.66° | 7.69° |
| J1 | 2,000 | 100% | 48 | 300 | 16.77° → 18.47° | 17.50° | 18.08° | 42.67° |
| J1 | 2,000 | 100% | 128 | 100 | 12.45° → 14.13° | 12.99° | 18.08° | 42.09° |
| J1 | 2,000 | 100% | 256 | 500 | 11.94° → 12.25° | 14.10° | 18.08° | 41.07° |
| J1 | 5,000 | 0% | 48 | 100 | 23.30° → 22.39° | 25.99° | 10.06° | 12.35° |
| J1 | 5,000 | 0% | 128 | 200 | 21.97° → 19.97° | 21.97° | 10.06° | 8.02° |
| J1 | 5,000 | 0% | 256 | 1,100 | 10.20° → 10.62° | 11.11° | 10.06° | 6.15° |
| J1 | 5,000 | 100% | 48 | 100 | 12.29° → 12.62° | 13.44° | 13.69° | 41.40° |
| J1 | 5,000 | 100% | 128 | 400 | 11.16° → 11.07° | 12.62° | 13.69° | 41.29° |
| J1 | 5,000 | 100% | 256 | 300 | 10.84° → 11.26° | 11.74° | 13.69° | 44.90° |

Three probe seeds were used for each 128-episode condition. These are readout-level differences for fixed encoders.

| Arm | Encoder update | Mask | Mean selected geometry | Sample SD |
|---|---:|---:|---:|---:|
| S0 | 2,000 | 0% | 18.60° | 5.22° |
| S0 | 2,000 | 100% | 17.09° | 0.49° |
| S0 | 5,000 | 0% | 14.75° | 4.47° |
| S0 | 5,000 | 100% | 18.74° | 0.12° |
| J1 | 2,000 | 0% | 17.01° | 5.34° |
| J1 | 2,000 | 100% | 12.83° | 0.14° |
| J1 | 5,000 | 0% | 14.44° | 6.56° |
| J1 | 5,000 | 100% | 12.21° | 0.39° |

The fit-budget comparison holds the training data fixed. The data-size comparison uses validation-selected fits. The loss-gap columns compare the same symmetry-aware chordal geometry objective on training and validation.

| Arm | Encoder update | Mask | Longer fit delta | More episodes delta | Training geometry loss | Validation geometry loss |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 2,000 | 0% | +6.26° | -17.43° | 0.1437 | 0.1220 |
| S0 | 2,000 | 100% | +4.29° | -14.07° | 0.2381 | 0.2289 |
| S0 | 5,000 | 0% | -2.46° | -21.36° | 0.0743 | 0.0904 |
| S0 | 5,000 | 100% | -0.08° | -10.23° | 0.2185 | 0.2012 |
| J1 | 2,000 | 0% | -0.64° | -15.60° | 0.1449 | 0.1382 |
| J1 | 2,000 | 100% | +1.70° | -3.39° | 0.2017 | 0.1644 |
| J1 | 5,000 | 0% | -0.91° | -14.88° | 0.0493 | 0.1022 |
| J1 | 5,000 | 100% | +0.33° | -1.70° | 0.1549 | 0.1349 |

Dotted curves show training loss. Solid curves show independent validation loss.

[Probe convergence curves](multimodal-qualification-figures/probe-reliability.png) · [S0 reliability configuration](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/reliability/S0/config.json) · [J1 reliability configuration](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/reliability/J1/config.json)

## Interpreting the rotation and retrospective results

At decision 8 on the final bank, J1 underpredicted inter-frame motion magnitude by a large margin. Its median predicted increment was 1.12° against a true 8.88°. Replacing only the reset or only the current orientation with ground truth left early accumulated errors at 132.23° and 128.85°, respectively. Privileged framewise symmetry alignment reduced pooled error to 45.95°, establishing that gauge ambiguity contributed substantially while geometric accuracy remained insufficient. This oracle is a localization experiment.

Among final-bank episodes surviving through decision 256, J1’s blind current geometry improved from 42.12° at reset to 12.48° at decision 256. Its retrospective initial geometry moved from 37.52° to 42.13° on the same episodes. This separates improved current-state estimates from recovery of information about the original state.

![Blind rotation readout curves](multimodal-qualification-figures/blind-rotation-readouts.png)

![Probe convergence and validation loss](multimodal-qualification-figures/probe-reliability.png)

## Bottleneck assessment

At fixed data size, extending J1's blind probe fit from 200 to 2,000 updates changed final geometry from 12.29° to 12.62°. Growing the fit set from 48 to 256 episodes changed validation-selected final geometry from 13.44° to 11.74°.

The blind J1 development probe measured 19.17° current geometry with tactile input and 38.72° with tactile removed. On the final bank, strict accumulated rotation error at decision 8 was 133.09° using absolute composition, 41.70° with causal symmetry tracking, and 46.45° using the direct probe. Actual rotation from reset had a median of 42.81°. Of 31 episodes crossing 100° by decision 8, 26 changed symmetry representative at the first crossing. The predicted incremental magnitude at decision 8 was 1.12° against 8.88° of true motion. These comparisons measure optimization, data-size and readout effects at fixed encoder weights. Remaining error could reflect information lost by the encoder or physical ambiguity in the available observations.

## J1 checkpoint comparison

Checkpoint minima below use development episodes only. The final checkpoint is included as a control.

| Metric | Mask | Best update | Best result | Update 5,000 |
|---|---:|---:|---:|---:|
| accumulated | 0% | 2,000 | 11.55 ° | 16.62 ° |
| accumulated | 25% | 3,000 | 16.97 ° | 18.16 ° |
| accumulated | 50% | 5,000 | 24.79 ° | 24.79 ° |
| accumulated | 75% | 5,000 | 42.54 ° | 42.54 ° |
| accumulated | 100% | 3,000 | 119.15 ° | 137.10 ° |
| geometry | 0% | 4,000 | 25.11 ° | 29.45 ° |
| geometry | 25% | 4,000 | 26.98 ° | 28.12 ° |
| geometry | 50% | 2,000 | 28.33 ° | 30.34 ° |
| geometry | 75% | 4,000 | 30.57 ° | 33.38 ° |
| geometry | 100% | 5,000 | 19.17 ° | 19.17 ° |
| position | 0% | 3,000 | 5.93 mm | 6.03 mm |
| position | 25% | 5,000 | 8.65 mm | 8.65 mm |
| position | 50% | 5,000 | 9.82 mm | 9.82 mm |
| position | 75% | 5,000 | 12.02 mm | 12.02 mm |
| position | 100% | 4,000 | 16.27 mm | 16.54 mm |

[Reallocated Slurm job ledger](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/submission-ledger.txt)

## Reproduction and data

- [Implementation and inference protocol](../scripts/representation_qualification/README.md)
- [Corrected run directory](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected)
- [Original training logs and checkpoints](/fs/nexus-scratch/shane10j/multimodal-representation-qualification)
