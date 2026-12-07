# Continuous tactile motion tracking and reorientation

Final results as of November 30, 2026. This run extends the stock Allegro cube results in [the earlier experiment report](tactile-tracking-followup-results.md). The confirmed results establish sustained rotation, measurable local motion from tactile observations, and stronger oracle-relative reorientation. Reliable continuous orientation identity and speed regulation remain open.

## Contact fix and data collection

PhysX reports compression with a negative signed pair weight in this object–link convention. The old centroid code accepted only a positive summed weight, so the contact-presence and centroid fields of F2 and F8 were suppressed. The corrected path uses the magnitude of valid negative compression for centroid weighting and preserves the signed normal-force vector. The checkpoint reproduction path keeps the original observation convention. F1 uses the force matrix, F3 uses signed moments, F4 appends friction forces, and F6 bins signed forces and contact presence into named surface sites. Those computations bypass the centroid arithmetic. The local-motion ablations below quantify the effect of the missing centroid signal. Historical F2 and F8 policy performance remains an open comparison.

The exact-contact pilot recorded 256 independent resets across CT0, F0, F1, and F6, with 600 decisions per episode at 30 Hz. One F6 shard also recorded all 2,400 physics steps at 120 Hz. It matched the final substep to the post-decision orientation within 0.000003°. Across the pilot the audit counted 346,592 negative compression pairs and zero positive pairs. The corrected signed force agreed with the existing F1 force matrix at about 2 µN maximum component discrepancy per frame averaged within each shard. Exact contact positions, normals, weights, and link transforms are separate from supervised object pose and velocity. The motion split assigns whole physical reset IDs to training, development, or test. [Pilot validation and per-shard manifests](../runs/tactile-motion-tracking-and-control/pilot-summary.json)

| Reproduced 20-second policy | ≥1 commanded-axis revolution | Retained | Mean net commanded-axis progress |
| --- | ---: | ---: | ---: |
| Privileged teacher CT0 | 249/256 | 243/256 | 2,668° |
| Proprioceptive F0 | 251/256 | 250/256 | 1,974° |
| Aggregate-force F1 | 255/256 | 252/256 | 2,256° |
| Spatial tactile F6 | 255/256 | 254/256 | 2,587° |

[Reproduction summary](../runs/tactile-motion-tracking-and-control/reproduction-summary.json)

## Geometric correction and orientation identity

On 226,941 identical valid archived frames, previous true-pose persistence averaged **1.77°** full orientation error, oracle two-frame velocity extrapolation averaged **1.86°**, and the earlier geometric correction averaged **2.53°**. Geometry improved 24.5% of the frames and increased average error by 0.76°. On the first corrected, motion-rich pilot replay of 12 held-out lanes and 6,229 valid frames, persistence averaged 9.31°, velocity extrapolation 7.84°, exact geometry 11.78°, and centroid-only geometry 11.14°. Exact geometry without palm contacts averaged 11.77° on that pilot. The paired tests use true previous states to isolate the effect of the current measurement. [Archived paired replay](../runs/tactile-motion-tracking-and-control/previous-pose-paired.json) · [Corrected pilot paired replay](../runs/tactile-motion-tracking-and-control/paired-new-pilot.json)

The temporal association code enumerated all 24 proper cube rotations and passed synthetic tests for representative changes, quaternion sign flips, and 55 measurement dropouts. The synthetic run supplied exact motion increments. On four matched physical F6 trajectories, the learned-plus-kinematic hybrid at 30 Hz achieved **104.36°** mean full orientation error, **40.03°** cube-equivalent error, and a **60.5%** identity-loss fraction. The learned model alone reduced mean absolute accumulated signed-progress drift from **495°** for command-average propagation to **63°** on that pilot. It still averaged 105.84° full orientation error. Among the comparable no-learning methods, weighted correction gave 112.21° at 30 Hz and 112.55° at 120 Hz. Its identity-loss fractions were 73.0% and 74.2%. The four-trajectory rate comparison gives no evidence of an identity benefit from increasing the update rate alone. [Synthetic checks](../runs/tactile-motion-tracking-and-control/correctness.json) · [30 Hz replay](../runs/tactile-motion-tracking-and-control/replay-pilot-matched-30hz.json) · [120 Hz replay](../runs/tactile-motion-tracking-and-control/replay-pilot-120hz.json)

The broader 30 Hz replay included 23 held-out pilot lanes and 12,807 valid paired frames. Previous true-pose persistence averaged 8.80° and exact geometry averaged 11.74°. The learned-kinematic hybrid averaged **111.95°** full error and lost orientation identity on **74.1%** of valid frames. It reduced mean absolute signed-progress drift from 399.6° for command-average propagation to 106.2°. [Broader 30 Hz replay](../runs/tactile-motion-tracking-and-control/tracking-pilot-30hz.json)

## Local motion models

The retrospective GRUs infer completed motion from observations through the current decision. The predictive models receive the action selected at the current decision and predict its future physical result. The target is the world-frame relative quaternion and translation increment. The retrospective comparison below used 500 optimizer updates and identical splits of 177 train, 38 development, and 41 test resets. The command-average baseline uses only training trajectories to fit nominal speed. Numbers are mean geodesic errors in degrees.

| Retrospective input | 1 decision | 5 decisions | 10 decisions | 30 decisions | 60 decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero motion | 8.85 | 29.67 | 48.37 | 110.83 | 102.00 |
| Command average | 8.39 | 25.87 | 37.63 | 72.38 | 102.83 |
| Proprioception | 7.16 | 20.47 | 29.08 | 52.09 | 76.14 |
| Aggregate force | 7.06 | 19.84 | 27.98 | 50.43 | 72.24 |
| Force and zeroed centroid channels | 7.12 | 19.99 | 28.21 | 51.04 | 74.51 |
| Force and corrected centroids | **6.92** | **19.03** | **26.66** | **48.46** | **69.35** |
| Spatial force bins | 6.99 | 19.05 | 26.71 | 48.86 | 71.28 |

Most of the local improvement was already present with proprioception. Tactile channels gave a smaller additional improvement in this pilot. In the width-matched ablation, corrected centroids reduced five-decision retrospective error from 19.99° to 19.03°. Zeroed centroid fields reproduce the missing-signal behavior on the audited pilot. This comparison uses new local-motion models. The predictive pilot averaged 7.04° at one decision with corrected centroids. At five decisions, the strongest predictive mean was 21.70° with spatial force bins. [Machine-readable motion results](../runs/tactile-motion-tracking-and-control/results.json)

## Velocity tracking and finite-angle control

The variable-offset teacher ST0 failed the speed screen at all six fixed commands and all six braking conditions. With a 120°/s command it averaged 181.3°/s steady speed, 199.6°/s mean absolute speed error, and approximately 93% retention. With a 0°/s command it retained 128/128, yet its instantaneous signed-speed MAE was 28.8°/s. Small net braking displacement can coexist with large motion in opposing directions. The fallback ST1 warm-starts the 25,000-update privileged precision actor, appends a normalized angular-velocity command, and uses explicit speed, off-axis, position, action, retention, and zero-speed anchor rewards. True angular velocity enters the reward and metrics. Its actor input slots are masked. The simulator smoke is a prerequisite for the 25M-decision fit. The privileged teacher must pass held-out speed and braking tests before the 10M, 25M, and 50M tactile DAgger trials advance. [ST0 per-command qualification](../runs/tactile-motion-tracking-and-control/speed-ST0-summary.json)

The initial ST1 simulator smoke ran four PPO updates and preserved deterministic actor outputs exactly on the masked input contract. It also revealed inherited Gaussian action noise with standard deviation 8.54 for actions clipped to ±1. The revised warm start sets exploration standard deviation to 0.18 and resets the value head for the new reward. The revised four-update smoke passed, and Slurm job `8649592` completed 382 updates and 25,034,752 decisions. [Initial PPO smoke](../runs/tactile-motion-tracking-and-control/speed-teacher/smoke/training.jsonl) · [Corrected warm-start check](../runs/tactile-motion-tracking-and-control/speed-teacher/smoke-controlled-noise/warm-start.json)

The finite-angle bank uses 0°, ±15°, ±30°, ±45°, ±60°, ±90°, ±120°, ±150°, and the two signed routes to 180°. Fixed elapsed time scored **2/512** terminal successes. The oracle 5° passive hold scored **4/512** and the oracle 5° plus low-speed hold scored **2/512**. Direct oracle relative control scored **436/512**, reaching strictly in 505/512 and dropping in 7/512. The continuous-to-relative handoff scored **430/512**. Speed-scheduled and active stabilization variants depend on a qualified speed student. The signed-progress pilot compares the same physical resets with fixed-time and oracle-angle controls. Full-pose control and estimator-aware adaptation require independent orientation-identity and end-to-end checks. [Full oracle-stopping results and per-angle diagnostics](../runs/tactile-motion-tracking-and-control/oracle-stopping-summary.json)

In the matched 128-trial autonomous pilot, learned-progress stopping and fixed-time stopping each succeeded in **1/128** trials and reached strictly in 4/128. Learned stopping dropped in 20/128 and fixed-time stopping in 13/128. Median final error was 66.8° and 56.0°, respectively. The matched oracle-angle passive hold succeeded in **2/128**. Each method froze the current joint targets when its stopping rule fired. An additional diagnostic bank pairs learned and oracle acquisition timing with the same active oracle-relative stabilizer. [Matched pilot results](../runs/tactile-motion-tracking-and-control/autonomous-finite-pilot-summary.json)

## Oracle-relative controller qualification

These fresh tests run for 600 decisions. Terminal success means the retained cube ends within 5° in full SO(3). Strict reach means at least three consecutive decisions within 5°. The dense panel uses 72 world-Y angles with 16 trials per angle. The arbitrary half-turn bank samples the rotation axis and fixes the angle at 180°.

| Completed matched panel | Archived O2 terminal | R87 terminal | Archived / R87 strict reach | Archived / R87 drops |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 351/512 | 423/512 | 481 / 496 | 12 / 13 |
| Dense world Y | 761/1,152 | 998/1,152 | 1,075 / 1,136 | 39 / 19 |
| Arbitrary exact half-turn | 157/256 | 219/256 | 219 / 246 | 23 / 8 |
| Haar-distributed full SO(3) | 325/512 | 416/512 | 451 / 492 | 32 / 16 |
| Mixed with a 10 cm excursion cutoff | 342/512 | 434/512 | 476 / 500 | 21 / 15 |

R87 improves terminal precision on those matched panels. On the fresh mixed benchmark it scored **82.6%** terminal success and **96.9%** strict reach. The remaining mixed-panel gap is predominantly post-acquisition. The first local-stabilization smoke stopped at the action replay check. The maximum streamed-versus-batched difference was about 0.00049 normalized action units. The retry requires exact streamed replay within tolerance, disables TensorFloat-32 for the checks and training, and uses streamed training if the batched kernel exceeds tolerance. The exact-half-turn result evaluates a policy given the true relative quaternion. All 20 perturbation conditions completed. [Per-angle and retention results](../runs/tactile-motion-tracking-and-control/results.json)

## Arbitrary-axis teacher qualification

CT0 completed the ten evaluation shards. Every principal, oblique, and random axis cohort produced at least one signed revolution in over 98% of trials. Mean off-axis angular velocity across cohorts ranged from 206°/s to 280°/s, above the 120°/s screening maximum. Positive X retained 46/64 and the random axes retained 114/128. This measures directional progress with substantial off-axis motion. A student launch requires an improved privileged teacher to meet the rotation, off-axis, and retention criteria. [Principal and random-axis qualification](../runs/tactile-motion-tracking-and-control/principal-axis-teacher-summary.json)

## Full-corpus motion and tracking

The full corpus comprises 60 shards, 3,000 independent resets, and 1,749,338 active decisions. The source mix was 400 CT0, 400 F0, 500 F1, 1,000 F6, 400 recovery, and 300 controlled-hold episodes. The full conventional sweep used 5,000 AdamW updates per model, reset-disjoint splits, and a development-selected checkpoint. The supervised targets included physical rotation and translation increments and endpoint angular velocity. Predictive models used the selected current action, while retrospective models used the measurements available after the motion. [Corpus manifest](../runs/tactile-motion-tracking-and-control/corpus-summary.json) · [Full optimizer and test results](../runs/tactile-motion-tracking-and-control/motion-full-summary.json)

| Input or baseline | Predictive error at one decision | Retrospective error at one decision |
| --- | ---: | ---: |
| Zero motion | 8.83° | 8.83° |
| Training-set command average | 8.36° | 8.36° |
| Command and gait history | 6.58° | 6.61° |
| Proprioceptive MLP | 6.59° | 6.56° |
| Proprioceptive GRU | 6.38° | 6.24° |
| Aggregate force | 6.18° | 5.90° |
| Force and zeroed centroid channels | — | 5.92° |
| Force and corrected centroids | **5.93°** | **5.55°** |
| Spatial force bins | 5.97° | 5.58° |

In the full-corpus paired replay, the true previous pose gave 9.18° mean error and two-frame velocity extrapolation gave 8.16°. Contact kinematics gave 9.01°, exact geometry 12.14°, centroid geometry 11.38°, geometry without the palm 12.16°, and quantized contacts 13.08°. The contact geometry had full local rank on only 71 of 14,254 evaluated frames. The development-selected learned-kinematic tracker reduced mean absolute signed-progress drift from 351.7° to 105.2° against command-average propagation on 24 held-out trajectories. Its full orientation error was 108.0°, its cube-equivalent error was 38.7°, and its identity-loss fraction was 70.9%. The eligibility limits were 12° mean full error and 5% identity loss. [Full tracking replay](../runs/tactile-motion-tracking-and-control/tracking-full-30hz.json) · [Tracking gate](../runs/tactile-motion-tracking-and-control/tracking-gate-summary.json)

## Final control outcomes

ST1 passed **0 of 12** held-out conditions, with 128 episodes per condition. At 0°/s it retained 128/128 and had 26.3°/s signed-speed MAE. At 60°/s it had 188.4°/s MAE and retained 109/128. At 120°/s it averaged 193.2°/s steady speed, had 210.1°/s MAE, and retained 97/128. At that command, ST0 previously recorded 199.6°/s MAE. The failed qualification blocked speed-conditioned tactile DAgger, speed-scheduled stopping, and the ST1-backed arbitrary-axis teacher. [ST1 qualification](../runs/tactile-motion-tracking-and-control/speed-ST1-summary.json)

With the full-data estimator, learned-progress passive stopping succeeded in **2/512**, both on 0° targets. It reached strictly in 11/512 and retained the cube in 447/512. The matched fixed-time baseline also succeeded in 2/512. In the separate 128-trial counterfactual, learned handoff timing plus the **same oracle-relative active stabilizer** succeeded in 114/128, versus 110/128 with oracle handoff timing. That four-trial difference is descriptive. The comparison supports testing estimated progress as a handoff signal when active stabilization has access to true orientation. The autonomous full-pose and adaptation gates remained closed. [Full stopping and adaptation gate](../runs/tactile-motion-tracking-and-control/adaptation-gate-summary.json) · [Matched handoff bank](../runs/tactile-motion-tracking-and-control/autonomous-finite-handoff-diagnostic-summary.json)

R87’s sensitivity sweep used 256 trials per condition. Terminal success fell from 217/256 at 1° static bias to 185/256 at 3°, 88/256 at 5°, 7/256 at 7.5°, and 0/256 at 10°. Delaying the orientation input by one, two, or four decisions yielded 201/256, 52/256, and 6/256. These delays correspond to about 33, 67, and 133 ms. The local-stabilization retry cleared the replay check and then failed on the first backward pass because cuDNN requires the recurrent model to be in training mode for backpropagation. No local-stabilization checkpoint was produced. [Sensitivity and per-angle results](../runs/tactile-motion-tracking-and-control/results.json) · [Stabilization retry log](../logs/motion-track-8649688_4294967294.log)

## JEPA and representation comparisons

The matched study used the same F6 spatial inputs and reset split. Six encoders were pretrained for 2,000 updates on the corrected corpus and the matched motion heads trained for 5,000 updates. The JEPA predictors targeted future 32-dimensional embeddings at 1, 5, 10, 20, and 30 decisions. The target encoder used stop-gradient and an exponential moving average of 0.995. The action-conditioned and shuffled versions differed in whether the actual executed action sequence stayed aligned to the trajectory. [Pretraining matrix](../runs/tactile-motion-tracking-and-control/representation-pretrain-matrix.json) · [Matched representation results](../runs/tactile-motion-tracking-and-control/representation-results.json)

| Representation | 1 decision | 5 decisions | 30 decisions | Hybrid full orientation error |
| --- | ---: | ---: | ---: | ---: |
| Raw spatial tactile | 5.58° | 14.71° | 39.26° | 108.0° |
| Trainable projection | 5.50° | 14.63° | 38.65° | 110.1° |
| Frozen random encoder | 5.94° | 16.08° | 41.59° | 103.8° |
| Reconstruction | 5.83° | 15.79° | 40.57° | 108.3° |
| Masked reconstruction | 5.79° | 15.67° | 40.23° | 102.4° |
| Observation-only JEPA | 5.79° | 15.58° | 40.13° | 111.7° |
| Frozen action-conditioned JEPA | 5.84° | 15.71° | 40.07° | 114.0° |
| Frozen shuffled-action JEPA | 5.79° | 15.62° | 40.10° | 114.4° |
| Persistent-history JEPA | 5.88° | 15.74° | 40.48° | 101.3° |
| Fine-tuned action-conditioned JEPA | **5.47°** | **14.54°** | **38.41°** | 114.7° |

Fine-tuning improved the one-decision error by 0.03° relative to the trainable projection. That comparison lacks a replicated-seed uncertainty estimate. The same encoder increased full trajectory error relative to raw tactile. Persistent-history JEPA gave the lowest observed full orientation error among these replays, at 101.3°. Masked reconstruction gave the lowest observed hybrid progress drift, at 77.0°. These are descriptive comparisons across the matched tracking runs. No representation advanced to a closed-loop JEPA controller. [Tracker artifact directory](../runs/tactile-motion-tracking-and-control/representation-heads)

| Fraction of labeled training trajectories | Raw one-decision error | Frozen action-conditioned JEPA |
| --- | ---: | ---: |
| 1% | 7.017° | 7.017° |
| 5% | 6.014° | 6.148° |
| 10% | 5.774° | 5.952° |
| 25% | 5.641° | 5.869° |
| 50% | 5.563° | 5.801° |
| 100% | 5.575° | 5.842° |

Frozen JEPA gave lower 30-decision error at the smallest label budgets, including 53.97° versus 59.38° at 1% labels. Raw tactile gave lower one-decision error from 5% through 100%. These comparisons used matched label subsets. The JEPA encoder also consumed the unlabeled training split during pretraining. [Label-efficiency matrix](../runs/tactile-motion-tracking-and-control/representation-label-efficiency-matrix.json)

## Execution status and reproducibility

Slurm jobs and downstream dependencies are recorded in [the job registry](../runs/tactile-motion-tracking-and-control/jobs.json). The [result aggregator](../scripts/tactile_motion_tracking/results.py) records expected and published counts independently. Empty and incomplete shards are represented separately. From the repository root, refresh the snapshot with `.venv/bin/python scripts/tactile_motion_tracking/results.py`.

The registry uses idempotent launch commands from the repository root. `schedule.py` below refers to `scripts/tactile_motion_tracking/schedule.py`.

| Replayable launch | Validation before advancement |
| --- | --- |
| `.venv/bin/python scripts/tactile_motion_tracking/schedule.py validate_pilot` | Eight sensor shards, 256 resets, physical motion, same-tick labels, and one aligned 120 Hz capture. The command submitted the full collection and pilot fits. |
| `.venv/bin/python scripts/tactile_motion_tracking/schedule.py start_st1_smoke` | Both 120°/s ST0 shards showed excessive speed error. The command submitted warm-start compatibility and its 25M-decision dependency. |
| `.venv/bin/python scripts/tactile_motion_tracking/schedule.py finite_pilot` | The completed 30 Hz replay showed lower signed-progress drift for the learned prior. The command submitted three matched stopping panels. |
| `.venv/bin/python scripts/tactile_motion_tracking/schedule.py relative` | The mixed, dense, half-turn, Haar, and excursion banks use the archived and R87 checkpoints on matching resets. The command submitted both qualification and perturbation panels. |
| Full-corpus and closed-loop callbacks in the registry | `validate_full` requires the full artifact inventory before conventional fits. `validate_motion` activates full-corpus JEPA after the matched raw baselines. `qualify_tracking`, `qualify_adaptation`, and `qualify_axes` enforce the measured downstream gates. |

| Workstream | Execution and remaining dependency |
| --- | --- |
| Corrected sensing and continuous corpus | Correctness tests, all four reproduction panels, and the 256-episode pilot completed. The 3,000-episode collection completed, with teacher, policy, perturbation, and controlled-hold sources. |
| Conventional local motion and symmetry | All eight 500-update pilot fits and the 30/120 Hz physical replays completed. All 13 full-corpus 5,000-update fits completed. Development replay selects the tracker configuration before the held-out check. |
| Speed-conditioned motor and oracle stopping | ST0 failed. The oracle stopping bank and corrected ST1 warm-start smoke completed. The 25M ST1 run and its held-out evaluation completed. Distillation requires speed and braking qualification of its held-out checkpoint. |
| Relative orientation | All matched panels and perturbations completed. Local stabilization fine-tuning stopped at its simulator smoke. |
| Signed progress and estimator-aware control | The exploratory signed-progress bank is complete, and Slurm accepted the active-stabilization counterfactual. Full-pose evaluation requires a replay with mean error at most 12° and at most 5% identity-loss frames. The measured pilot remains above both limits. The A2 adapter is wired behind the physical stopping gate. |
| JEPA | Action-conditioned and persistent-history pretraining passed CPU smoke runs on pilot data. The persistent-history path also passed a two-update local-motion-head integration check. The full-corpus matched comparison includes raw, trainable projection, random frozen, ordinary and masked reconstruction, observation-only, action-conditioned, shuffled-action, persistent-history, and fine-tuned variants. All matched motion heads, tracking replays, and label-efficiency runs completed. |
| Arbitrary axes | The CT0 evaluation completed and failed qualification. A qualified ST1 can initialize the arbitrary-axis teacher. The 25M-query arbitrary-axis student then requires that teacher to pass its own held-out gate. |

The four-trajectory rate comparison provides pilot-scale evidence. The full tracker and closed-loop gates determine eligibility for estimator-aware DAgger and asymmetric PPO, including the online-estimator update path. Tracker confidence remains a heuristic. The 5,000-update full motion sweep is the first optimization milestone. Longer optimization budgets require evidence of continued improvement.
