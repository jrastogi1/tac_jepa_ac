# Allegro tactile reorientation experiments and results

The two GPU campaigns improved retention and isolated a failure in continued recurrent PPO. The best target-specific privileged teacher improved from **1/512 at 25M decisions to 143/512 at 500M** on a matched 5° terminal test. Across three seeds, each of the four strict-touch representations finished at **0/1,152** after shared online imitation. No checkpoint qualified for arbitrary-axis tactile-only reorientation.

This report covers the initial four-workstream allocation and its successor. The [complete stage appendix](allegro-four-workstreams-stage-results.md) lists every recorded stage, its realized budget or trial denominator, physical outcome where available, and links to the underlying artifact. The [research dossier](tactile-reorientation-research-dossier.md) covers the earlier project history, including tactile observation, motion tracking, latent planning and the historical motor audits.

## Experiment and evaluation contract

The fixed-wrist simulated Allegro hand receives 16 joint commands at 30 Hz with physics at 120 Hz. The main physical panels run 600 decisions. Terminal success requires retention under the stock drop rule and 10 cm excursion cutoff, plus full orientation error at most 5° at the deadline. Strict reach requires three consecutive valid decisions within 5°. Each initiated episode contributes to the denominator. Goal cohorts include in-band axes, held-out polar-cap axes, exact random-axis half-turns and Haar orientations. The initial and follow-up checkpoint banks differ in size and seed. Compare treatments within a bank.

Strict deployment receives link-local F6 contacts, the previous issued command, the requested world-frame rotation relative to reset and elapsed time. R87 oracle and native privileged PPO scores use explicitly permitted diagnostic state. DAgger teachers receive privileged observations only during training. Simulated contact features and simulator evaluation do not establish real-hardware performance.

| Campaign | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Initial | 8686272 | 8686273 | 8686274 | 8686275 |
| Follow-up | 8687549 | 8687550 | 8687551 | 8687552 |

Each allocation used one RTX A4000 and ran GPU stages serially. The follow-up D job waited for the initial D allocation and reused its checkpoints. [Initial job registry](../runs/four-workstreams/jobs.json) · [Follow-up job registry](../runs/four-workstreams-v2/jobs.json) · [Execution specification](Allegro_Four_GPU_Execution_Plan.md)

## A. Contact initialization and control behavior

The first A job screened six starts on 32 and then 512 matched trials per treatment. All used frozen oracle R87 after the initial scripted phase and retained the original reset-relative target. Fixed reset removed initial joint position noise. Settle held the nominal targets, ramp bounded closure increments, latch stopped contacted fingers, and probe added small scheduled pulses. Readiness required contact on two fingers and nonparallel forces for four decisions in the first 30 decisions.

| Start | Ready / 512 | Terminal / 512 | Strict reach | Drops |
| --- | ---: | ---: | ---: | ---: |
| Stock randomized | 241 | 434 | 499 | 16 |
| Fixed joints | 244 | 428 | 497 | 10 |
| Settle | 3 | 418 | 477 | 27 |
| Ramp | 7 | 431 | 487 | 22 |
| Latch | 8 | 413 | 473 | 33 |
| Probe | 8 | 419 | 482 | 31 |

Fixed reset reduced drops but changed readiness little. The final successes in the scripted arms include oracle takeover. These trials leave genuine stable-grasp restoration and learned contact establishment open. [Initialization ranking and readiness statistics](../runs/four-workstreams/A/init-ranking.json)

The follow-up replayed five checkpoints on the 384-trial historical bank and measured full motion, added a 128-trial zero-goal hold panel, and compared eight goals on 256 physical resets each. The goals were 0°, ±45°, ±90° and 180° about Y, plus +90° about X and Z. The analysis verified matching physical initial state fields across goal swaps.

| Controller | Historical terminal / 384 | Zero-goal terminal / 128 | Goal swaps, nonzero terminal / 1,792 |
| --- | ---: | ---: | ---: |
| Oracle R87 | 313 | 119 | 1,527 |
| Acted JEPA offline | 0 | 0 | 0 |
| Masked reconstruction offline | 0 | 0 | 0 |
| Acted JEPA online | 0 | 0 | 0 |
| Masked reconstruction online | 0 | 0 | 0 |

Each adapted student finished one zero-goal trial within 5° on the separate 256-reset goal-swap bank. On 384 historical trials, their median cumulative rotations were **4,655° and 4,623°**, with median net rotations of **118° and 124°**. Median final progress was **5% and 6%**, compared with **98%** for R87. The policies retained the object much more often after online imitation while rotating extensively without reliable goal acquisition. The privileged-input factorial, stable-grasp reset, and supervised pose and hand-state estimators did not run. [Motion analysis](../runs/four-workstreams-v2/A/motion.json)

## B. PPO motor regression

The initial B evaluation found **116/128** terminal successes for archived R87, **88/128** for continued update 382, and **11/128** for update 763. A native stock PPO resume at 8,192 environments × 16 decisions produced update 20,001 from the archived 20,000 checkpoint. The follow-up evaluated both checkpoints and continued native PPO for 250 updates on the same batch geometry. Native PPO scored **483/512** initially, **484/512** after one update and **487/512** after 250 updates. All intermediate milestones are in the appendix.

The recurrent wrapper isolation branches started from R87 update 382 with 2,048 environments × 16 decisions and restored optimizer state. Evaluation used clean oracle orientation. Each branch trained for 400 additional updates, or 13,107,200 decisions. Intermediate screens used 128 resets and the final screen used 512. The ordinary continuation began at **91/128**, recorded **91/128** after 50 updates, fell to **3/128** after 100 updates, and scored zero at the final screen.

| Branch | Terminal / 512 | Strict | Drops |
| --- | ---: | ---: | ---: |
| Unmodified wrapper | 0 | 0 | 95 |
| Freeze exploration standard deviation | 0 | 6 | 362 |
| Freeze embedding and recurrent memory | 359 | 441 | 59 |
| Normalization-labeled control | 0 | 0 | 95 |
| Critic-only | 367 | 461 | 36 |
| Train recurrent memory with embedding and head frozen | 364 | 458 | 50 |

The normalization-labeled arm used the same fixed-normalization implementation as the unmodified wrapper and reproduced it. It provides no independent test of normalization. The results show that several restricted updates preserved useful control. The ordinary wrapper failure still has no uniquely identified initiating mechanism. The restarted physical simulator did not restore its previous rollout state. The stochastic sweeps, stock-wrapper comparison, new component swaps and reference or residual PPO experiments remain outstanding. [B follow-up ledger](../runs/four-workstreams-v2/B/ledger.json)

## C. JEPA, reconstruction and scratch policies

The original C job ran 12 offline fits across three seeds and four representations. Each fit used 5,000 optimizer updates, shared archived fixed-goal data and a frozen R87 motor head. The student learned from hidden-state and motor targets. Requested training angles excluded magnitudes over 175° and polar caps with absolute Z above 0.8. The physical motion experienced during pretraining can still overlap test motion. Every offline arm scored **0/1,152** on its locked touch-enabled tests.

The first shared online pilot compared seed-0 acted JEPA and masked reconstruction at **1,572,864** shared R87 queries. Drops fell from **341 to 34** and **233 to 68**, respectively, on 384 matched trials per model. Each adapted model had one strict reach and zero terminal successes.

The follow-up verified all 12 offline checkpoints, then trained all four treatments together in each of three separate seeds. Each seed used 512 lanes × 32 decisions × 96 rounds, or 1,572,864 shared queries. This is **4,718,592 unique queries across the three shared collectors**. They rotated the learner driver on resets, used a common teacher mixture and fed matched training batches to the four treatments. Each representation used its corresponding offline checkpoint. Evaluation used autonomous execution with a fresh locked bank, plus controlled touch removal and zero-goal holding. The development bank measured rounds 0, 16, 32, 64 and 96.

| Representation | Terminal with touch / 1,152 | Strict | Drops with touch | Drops without touch |
| --- | ---: | ---: | ---: | ---: |
| Action-conditioned JEPA | 0 | 4 | 133 | 742 |
| Shuffled-action JEPA | 0 | 3 | 141 | 831 |
| Masked reconstruction | 0 | 6 | 162 | 776 |
| Scratch | 0 | 2 | 178 | 804 |

Action-conditioned JEPA had the fewest pooled drops. Its drop rate was 11.5% versus 14.1% for masked reconstruction and 15.5% for scratch. The ordering varies by seed, including a seed where masked reconstruction had fewer drops than acted JEPA. Zeroing touch at inference raised drops substantially for every encoder. No shared-treatment checkpoint attained locked terminal success, so the retention comparison does not establish superior endpoint control.

Each independent seed-0 DAgger pilot collected another 1,572,864 queries from its own treatment, for **6,291,456** total. Scratch recorded the only locked terminal success across the four pilots, **1/1,536**. The 60 nested low-label runs crossed five tiers (1%, 5%, 10%, 25%, 100%), four representations and three seeds with 5,000 updates per fit. They recorded **2/23,040** terminal successes, one for acted JEPA at 100% and one for masked reconstruction at 10%, both seed 2. These isolated outcomes leave a terminal sample-efficiency advantage unestablished. The motor-head, residual and trained no-touch controls did not run. [Initial C report](allegro-four-workstreams-execution-results.md#c-controlled-jepa-comparison) · [Follow-up ledger](../runs/four-workstreams-v2/C/ledger.json)

## D. Size sensitivity and target-specific control

The two campaigns ran frozen R87 on stock, intermediate scales, a volume-matched cube and a target cuboid. The table keeps each evaluation seed and denominator in its own column. A blank cell indicates that the condition was absent from that campaign.

| Geometry | Initial terminal | Follow-up terminal |
| --- | ---: | ---: |
| Stock cube | 219/256 | 425/512 |
| 62 mm cube | 195/256 | |
| 57 mm cube | | 144/256 |
| 52 mm cube | 50/256 | 101/512 |
| 48 mm cube | | 15/256 |
| Target-volume cube | 5/256 | 6/512 |
| Mild-aspect cuboid | 12/256 | |
| Target cuboid | 9/256 | 13/512 |

Oracle orientation was supplied throughout. The size effect therefore persists with the tracking problem removed. The asset scaling and reset affect several physical factors together. Matched mass, inertia, and stable reset controls would be needed to separate them.

### Target teacher training and evaluation

The original D job initialized the 45 × 35 × 55 mm teacher from archived stock precision weights with a fresh optimizer, then resumed cumulatively under native PPO. It used seed 2501, 2,048 environments × 16 decisions, 10-second training episodes and an equal nominal fixed/successive goal mixture. All five checkpoints published. The runtime used 0.200 rad (11.46°) and three decisions of dwell throughout. The curriculum audit reproduced the cause. The constructor sets stage index zero for the stock schedule, and switching to the target schedule at index zero does not refresh the tolerance and dwell fields. The checkpoints preserve the settings they actually trained under.

The 25M original evaluation failed because the coordinator log occupied the output directory. The 50M original evaluation failed on a 124 versus 146 observation-width mismatch. The corrected evaluator ran within the same allocation from 100M onward. The follow-up reused all five saved checkpoints and evaluated them on a common 512-trial four-cohort bank with 5° scoring and 20-second episodes.

| Checkpoint | Actual cumulative decisions | Original terminal / 128 | Follow-up terminal / 512 | Follow-up strict | Follow-up drops |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25M | 25,001,984 | Unmeasured | 1 | 30 | 226 |
| 50M | 50,003,968 | Unmeasured | 7 | 42 | 166 |
| 100M | 100,007,936 | 6 | 27 | 88 | 279 |
| 250M | 250,019,840 | 26 | 96 | 242 | 180 |
| 500M | 500,006,912 | 38 | 143 | 364 | 95 |

The 500M teacher achieved **27.9% terminal**, **71.1% strict reach**, and **18.6% drops** on the follow-up bank. The gap between acquisition and terminal success motivates precision training with explicit dwell and stabilization checks. This is target-specific privileged learning. The progressive size curriculum, multi-geometry teacher, matched dynamics and symmetry controls, and new precision fine-tuning remain outstanding. [Original D ledger](../runs/four-workstreams/D/summary.json) · [Curriculum audit](../runs/four-workstreams-v2/D/curriculum.json) · [Follow-up D ledger](../runs/four-workstreams-v2/D/ledger.json)

## Completion and remaining questions

The follow-up verified **360 of 502** canonical entries. A verified entry may be a physical evaluation, a completed fit or an engineering validation, according to its expected state. The other **142** have explicit blockers in the stage appendix. None of the eight allocations is still active at the latest scheduler check. The evidence supports three distinct next tests. The adapted information factorial can separate loss of joint feedback from loss of orientation identity. Matched motor-head treatments can test whether the frozen interface contributes to the gap between retention and endpoint control. Explicit, runtime-verified target precision training can test whether the competent but coarse target teacher can hold a 5° endpoint. [Complete stage appendix](allegro-four-workstreams-stage-results.md) · [Canonical ledger](../runs/four-workstreams-v2/combined.md)
