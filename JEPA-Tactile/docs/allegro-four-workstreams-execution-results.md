# Allegro four workstream experiments and results

Snapshot taken December 02, 2026 at 02:24 EST.

The strict tactile policy comparison finished. Each of the four offline representations scored zero terminal successes across three seeds. Shared online imitation improved retention substantially for both seed-0 policies, while neither achieved a terminal success. The shape experiment is still training a privileged motor reference for the target cuboid. Its first two evaluations failed during setup, leaving target-teacher performance unmeasured at those checkpoints.

## Execution and benchmark

Slurm jobs 8686272–8686275 each received one RTX A4000 on the Nexus `tron` partition, four CPUs, 28 GB requested RAM and a 22-hour allocation. Experiment stages ran serially inside each allocation. The runtime used the repository's Isaac Sim 5.1.0 image. The coordinator verified the archived R87 and precision-PPO checkpoint hashes. A, B and C finished their submitted stage inventories. D was still running at the check.

Strict deployment uses link-local F6 tactile features, last issued command, the requested world-frame rotation relative to reset, and elapsed time. Object state and measured joints were available to oracle references and trainers. Physical scoring uses a fixed wrist, 120 Hz physics, 30 Hz control, 600 decisions, the stock drop rule plus 10 cm excursion, and full SO(3) error. Terminal success requires ending within 5° while retaining the object. Strict reach requires three consecutive decisions within 5°. Every initiated episode remains in the denominator. In-band, held-out axis, exact half-turn and Haar goals are separate cohorts. The campaign did not qualify a policy on the 72-angle world-Y panel or hardware.

[Job registry](../runs/four-workstreams/jobs.json) · [Run instructions and scope](../scripts/four_workstreams/README.md) · [Combined stage ledger](../runs/four-workstreams/combined.md) · [Physical evaluator](../scripts/relative_touch/evaluate.py)

## A. Contact initialization

All six conditions used seed 804291 and the same requested-goal bank within each screen size. Each started with a 32-reset engineering screen and then ran 512 resets. Original used stock randomized reset and R87 from the first decision. Fixed disabled hand-position reset noise and likewise ran R87 from the start. Settle commanded the nominal stock joint target. Ramp moved toward a nominal target with a small closing offset, with each increment bounded by 0.03 in normalized command coordinates. Latch froze contacted fingers during closure, with 2.5 mN on and 2.0 mN off thresholds and two-frame debounce. Probe added a small scheduled finger pulse to the latched condition. The readiness proxy required two contacting fingers and nonparallel forces for four frames. The scripted phase lasted at most 30 decisions. Downstream control used frozen R87 with oracle orientation and retained the original reset reference throughout.

Each outcome cell lists terminal / strict / drops. Readiness and rotation use the first observed readiness event within the initial 30 decisions. Medians for rotation are conditional on readiness.

| Initialization | Smoke, 32 each | Main, 512 each | Ready | Initial drops | Median rotation at readiness |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 28 / 32 / 0 | 434 / 499 / 16 | 241/512 | 7 | 55.4° |
| fixed | 30 / 32 / 0 | 428 / 497 / 10 | 244/512 | 3 | 64.1° |
| settle | 26 / 30 / 3 | 418 / 477 / 27 | 3/512 | 6 | 45.1° |
| ramp | 24 / 28 / 4 | 431 / 487 / 22 | 7/512 | 7 | 17.3° |
| latch | 23 / 27 / 4 | 413 / 473 / 33 | 8/512 | 7 | 28.7° |
| probe | 27 / 30 / 2 | 419 / 482 / 31 | 8/512 | 5 | 11.6° |

Fixed reset improved readiness by three trials, and its oracle terminal count was six lower. Each scripted controller reached readiness in at most eight trials, far below the proposed 90% target. Their later terminal successes reflect the oracle takeover. The report contains force onset and readiness timing, rotation percentiles and fractions below 1°, 2° and 5°. A did not train a hand-state or relative-orientation estimator or run contact-relative control.

[Initialization rankings and event statistics](../runs/four-workstreams/A/init-ranking.json) · [Stage ledger](../runs/four-workstreams/A/summary.json) · [Initialization implementation](../scripts/four_workstreams/init_control.py)

## B. Motor regression

Three deterministic 128-reset mixed-goal evaluations compared the original R87 and archived clean continuation checkpoints with true orientation supplied. These are the physical scores in this allocation. An older audit reported 101/128, 95/128 and 11/128 at the corresponding checkpoints. Use the measured counts from each bank for its own comparison.

| Oracle controller | Terminal | Strict | Drops |
| --- | ---: | ---: | ---: |
| B-parity-r87 | 116/128 | 127 | 3 |
| B-collapse-382 | 88/128 | 107 | 18 |
| B-collapse-763 | 11/128 | 28 | 53 |

The native stock checkpoint at update 20,000 restored and published update 20,001 at 8,192 environments × 16 decisions, adding 131,072 decisions. This checks the training and save path. The allocation did not physically evaluate the resumed native checkpoint. The update-382 restart, optimizer-isolation arms, reference regularization and residual-policy tests were outside the stage list loaded by job B. The results show collapse under oracle input without identifying its initiating update or cause.

[B stage ledger](../runs/four-workstreams/B/summary.json) · [Native resume completion](../runs/four-workstreams/B/B-native-resume/training/complete.json)

## C. Controlled JEPA comparison

Offline fitting used seed IDs 0, 1 and 2 and four encoder treatments. Acted used the archived action-conditioned JEPA encoder, shuffled used the corresponding shuffled-action pretraining, masked used masked reconstruction, and scratch used a trainable random initialization. The experiment fine-tuned the encoder in each arm. The recurrent policy learned to match frozen R87 hidden states and bounded motor outputs while keeping the R87 motor head fixed. The input rotation representation is invariant to quaternion sign. The first fit ran 5,000 updates successfully after disabling TF32 and checking the recurrence on a matching sequence prefix. Subsequent code checks also compared streaming and batched recurrence.

Each fit used AdamW at 0.001, up to 48 sampled lanes per batch, 24-decision sequence blocks and gradient clipping at 1.0. The archived fixed-goal corpus split comprised 1,243 training, 80 development and 156 offline test trajectories after filtering. Training goal commands excluded absolute axis Z above 0.8 and magnitudes over 175°. Those exclusions apply to requested goals, with no corresponding guarantee about physical motion in pretraining. Early parts of trajectories were oversampled. The development rollout bank used seed 912631 and 32 resets per cohort. The locked bank used seed 902631 and 96 per cohort.

Each physical evaluation cell lists terminal / strict / drops. Development uses 128 trials. Locked tests use 384 trials. Offline errors are validation and test bounded normalized action RMSE.

| Seed | Encoder | Offline dev / test RMSE | Development | Locked with touch | Locked zeroed touch |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | acted | 0.2196 / 0.2232 | 0 / 0 / 110 | 0 / 0 / 341 | 0 / 1 / 349 |
| 0 | masked | 0.2210 / 0.2222 | 0 / 0 / 78 | 0 / 0 / 233 | 1 / 1 / 283 |
| 0 | shuffled | 0.2206 / 0.2151 | 0 / 0 / 105 | 0 / 0 / 330 | 0 / 1 / 337 |
| 0 | scratch | 0.2145 / 0.2147 | 0 / 0 / 92 | 0 / 0 / 275 | 0 / 2 / 285 |
| 1 | acted | 0.2098 / 0.2214 | 0 / 0 / 76 | 0 / 0 / 220 | 0 / 0 / 358 |
| 1 | masked | 0.2180 / 0.2191 | 0 / 1 / 52 | 0 / 1 / 154 | 0 / 0 / 301 |
| 1 | shuffled | 0.2160 / 0.2252 | 0 / 0 / 93 | 0 / 0 / 277 | 0 / 0 / 325 |
| 1 | scratch | 0.2174 / 0.2205 | 0 / 0 / 93 | 0 / 0 / 271 | 0 / 0 / 375 |
| 2 | acted | 0.2122 / 0.2161 | 0 / 0 / 68 | 0 / 0 / 211 | 0 / 0 / 261 |
| 2 | masked | 0.2093 / 0.2126 | 0 / 1 / 110 | 0 / 0 / 329 | 0 / 0 / 382 |
| 2 | shuffled | 0.2139 / 0.2164 | 0 / 0 / 88 | 0 / 0 / 261 | 0 / 0 / 362 |
| 2 | scratch | 0.2233 / 0.2174 | 0 / 1 / 122 | 0 / 0 / 347 | 0 / 1 / 384 |

### Shared online imitation

The acted and masked seed-0 students shared the same learner-visited targets. The driver chose an arm uniformly on reset. Its episode mixture was 50% pure learner, 35% teacher prefix of 1–120 decisions, and 15% full teacher. Training used 512 environments × 32 decisions × 96 rounds, for 1,572,864 shared R87 queries. The executed decisions included 303,953 teacher commands and 1,268,911 learner commands across 3,170 logged resets. The trainer used AdamW at 0.0003, 128-lane minibatches, two current passes, one replay pass, and replay depth three. Locked deployment had no teacher intervention.

| Seed-0 checkpoint | Terminal | Strict | Drops | Retained |
| --- | ---: | ---: | ---: | ---: |
| Acted before online imitation | 0/384 | 0 | 341 | 43 |
| Acted after online imitation | 0/384 | 1 | 34 | 350 |
| Masked before online imitation | 0/384 | 0 | 233 | 151 |
| Masked after online imitation | 0/384 | 1 | 68 | 316 |

All 26 locked evaluations published. With touch enabled, every offline arm was 0/1,152 across seeds. Zeroing touch produced one isolated terminal success in the seed-0 masked arm. Online imitation greatly improved retention for both arms. The 34-drop advantage of acted over masked after online imitation is descriptive on this single training seed. Both arms produced only one strict reach and zero terminal successes. These measurements supply no evidence of better JEPA endpoint generalization to held-out axes, half-turns or Haar goals. Independent DAgger, low-label tiers and residual-head comparisons were outside this allocation.

[C stage ledger and artifact paths](../runs/four-workstreams/C/summary.json) · [Online manifest](../runs/four-workstreams/C/online/seed-0/manifest.json) · [Online completion and checkpoints](../runs/four-workstreams/C/online/seed-0/complete.json)

## D. Geometry and target-specific privileged training

### Fixed-controller geometry screens

Frozen R87 received its oracle-relative interface on all geometries. Seed 902631 supplied 64 trials in each of four cohorts, or 256 per geometry. The goal bank was shared across shapes. Identical goal draws do not imply identical contact mechanics. Cells list terminal / strict / drops.

| Geometry | In-band | Held-out axes | Exact half-turn | Haar | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock | 55 / 64 / 0 | 50 / 58 / 4 | 57 / 63 / 1 | 57 / 64 / 1 | 219 / 249 / 6 |
| scale62 | 47 / 61 / 2 | 50 / 64 / 1 | 46 / 61 / 2 | 52 / 62 / 2 | 195 / 248 / 7 |
| scale52 | 12 / 45 / 4 | 13 / 37 / 2 | 15 / 39 / 7 | 10 / 37 / 4 | 50 / 158 / 17 |
| target-volume-cube | 2 / 11 / 10 | 2 / 11 / 12 | 1 / 8 / 19 | 0 / 8 / 14 | 5 / 38 / 55 |
| aspect-mild | 4 / 15 / 10 | 2 / 22 / 7 | 1 / 18 / 15 | 5 / 22 / 9 | 12 / 77 / 41 |
| target | 4 / 9 / 14 | 2 / 10 / 16 | 1 / 5 / 15 | 2 / 13 / 8 | 9 / 37 / 53 |

The target-volume cube also degraded sharply, establishing that the archived controller is sensitive to scale even on a cube. This comparison bundles size-dependent contact mechanics, the default reset, and any changes in mass and inertia under asset scaling. The allocation did not independently vary matched mass or add a tactile symmetry-breaking feature.

### Live target teacher

Native privileged PPO trains the 45 × 35 × 55 mm target-specific teacher with seed 2501 and 2,048 lanes × 16 decisions per update. The first segment loaded archived stock precision weights with a fresh optimizer. Subsequent segments resumed prior target checkpoints and their optimizer. The actor has the 146-field privileged observation contract. Training uses 10-second episodes and fixed/successive goals with equal nominal probability. Milestone evaluation is a separate fixed-goal, 600-decision diagnostic.

| Milestone | Training status | Latest updates | Latest decisions | Physical evaluation |
| --- | --- | ---: | ---: | --- |
| 25M | complete | 763 | 25,001,984 | failed |
| 50M | complete | 1,526 | 50,003,968 | failed |
| 100M | running | 2,158 | 70,713,344 | pending |
| 250M | pending | 0 | 0 | pending |
| 500M | pending | 0 | 0 | pending |

The latest published line was update **2,158**, with **70,713,344 decisions** and **282,853,376 physics substeps**. The recent median was **1.33 seconds per update**. At that rate the remaining training to the 500M checkpoint takes about **4.8 hours**, projecting roughly **07:13 EST on December 02**, plus evaluation and simulator startup.

The runtime log records tolerance **0.200 rad** and dwell requirement **3 decisions**, while the target manifest lists **0.0873 rad** and **30 decisions**. Use the runtime values for interpreting training until the curriculum discrepancy is resolved. Reward, behavior during training and a published checkpoint do not establish 5° terminal competence.

The 25M evaluation failed because its output directory already contained the coordinator's log. The 50M evaluation passed that point and then failed when the launcher requested the legacy 124-field actor for a 146-field precision checkpoint. Both setup issues were corrected for upcoming evaluations. The earlier failed evaluations still need separate replays. There is no qualified target teacher, multi-geometry transfer result, or tactile target policy in this snapshot.

[D stage ledger](../runs/four-workstreams/D/summary.json) · [Active training log](../runs/four-workstreams/D/D2-target-100M/training/training.jsonl) · [Target training manifest](../runs/four-workstreams/D/D2-target-100M/training/manifest.json) · [Earlier failure logs](../runs/four-workstreams/D)
