# Repairing online DAgger and tracking tactile orientation

**Results through November 29, 2026.** Online DAgger preserved a competent privileged clone and trained a randomly initialized feedforward policy to 238/256 terminal successes. Autonomous students also learned continuous rotation about either direction of world Y. The finite-angle tactile controller remained unsuccessful because the tested estimators could not reliably maintain the cube's absolute orientation over time. The geometric experiments separate accurate local pose correction from the harder problem of preserving orientation identity through contact changes.

## Benchmark and policy interfaces

The work reused the stock Isaac Sim Allegro hand and cube, the frozen 25,000-update privileged PPO teacher, and the earlier teacher-sized raw-action behavior clone. The archived oracle-relative student retained its original observation contract. It received the actual object quaternion multiplied by the inverse of the goal quaternion, in the order used during training. Estimated-state deployment replaced only that relative-orientation input. Current simulator pose was used for scoring and for explicitly marked oracle controls.

Physics ran at 120 Hz and policy decisions at 30 Hz. The main fixed-goal panels used deterministic execution, stock retention and a 600-decision horizon. **Terminal success** required keeping the object and ending within 5° in full SO(3). **Strict reach** required three consecutive decisions within 5° at any point. The PPO teacher's separate verification bonus required 30 consecutive ticks within tolerance in its final curriculum. Its per-tick reward combined inverse rotation error, position and raw-action penalties, an in-tolerance bonus, near-goal angular damping and a one-time +250 verification bonus. DAgger optimized supervised teacher labels collected before the student executed its own action.

## Online distillation repair

The earlier full-state recurrent online arm scored 80/512 at 52.4M decisions. The retrospective sampled 144,000 expert states and found that **99.21%** of raw action components exceeded unit magnitude and **88.76%** exceeded ten. The average raw-action reward penalty was **−1.30 per decision** in that sample. Large raw errors can occur even when clipping maps both commands to the same joint target.

The repaired comparisons kept the archived feedforward clone architecture, normalizer and raw-action objective for the warm-start arms. At 2,048 environments and 64 decisions per rollout, 8, 39, 77 and 191 iterations correspond to 1.05M, 5.11M, 10.09M and 25.03M expert queries. The first screen used 8,192 supervised targets per minibatch and AdamW at 0.0001. The longer continuations used the selected 8,192 and 0.0003 settings. The fixed-data GRU grid compared 512 through 32,768 examples per minibatch at two learning rates, and the recurrent trainer verified agreement between collected actions and replay of masked sequences before updates.

| Arm | 1.05M terminal | 5.11M terminal | 10.09M terminal | 25.03M terminal | Drops at 25.03M |
|---|---:|---:|---:|---:|---:|
| Warm clone, online only | 485/512 | 240/256 | 239/256 | 248/256 | 2 |
| Warm clone, 25% teacher replay | 487/512 | 246/256 | 245/256 | 247/256 | 3 |
| Warm clone, 50% teacher replay | 492/512 | 243/256 | 248/256 | 243/256 | 3 |
| Random feedforward, online only | 0/512 | 232/256 | 239/256 | 238/256 | 1 |
| Random recurrent, online only | 0/512 | Pending | Pending | Pending | Pending |

The untouched clone scored **489/512 terminal, 508/512 strict and 6 drops**. The same-setting 5.11M online-only continuation scored **241/256 terminal**. Further offline optimization of that clone gave **244/256** after 10,000 optimizer updates. The online-only and replay arms preserved strong control, with no consistent advantage for replay in these evaluations. The random feedforward result shows that recovery was possible under the repaired settings with sufficient online experience. The comparisons do not isolate a single cause for the earlier recurrent failure.

| Matched full-state online loss at 25.03M | Terminal out of 256 | Strict out of 256 | Drops |
|---|---:|---:|---:|
| Raw MSE | 242 | 254 | 3 |
| Bounded normalized MSE | 243 | 255 | 3 |
| Physical joint-target MSE | 239 | 256 | 0 |
| Raw Huber | 244 | 252 | 2 |

The terminal counts were close across objectives. The physical-target objective had the best observed retention and strict reach on this panel. Independent training seeds would be needed to separate the small terminal differences.

## Contact sensing and archived tracking

The archived 6,000-episode corpus contained **3,557,974 active decisions**. All 60 shards had zero centroid-presence flags and zero nonzero centroid values despite **14,075,274 nonzero link-force readings**. The corrected audit separated signed solver values from their magnitudes. All **11,161 usable contacts** in the 16-lane pilot had negative raw force values. This explains why the old positive-sum presence criterion suppressed the centroid channels.

The stock collision mesh measured **72 mm per side** in its rigid-body frame. Exact measured points lay **0.35 mm** from the true box surface on average, and solver normals had mean cosine **0.990** against clearly identified outward faces. Palm contact appeared in **56/2,400 frames** and **7/16 episodes**. This sensor provides idealized simulator contact geometry. The archival centroid reconstruction used spatial-region centers as an approximation and produced **51.18°** mean test error.

| Held-out full-episode estimator | Full error | Modulo cube symmetry | One-step rotation error | Five-step rotation error |
|---|---:|---:|---:|---:|
| Proprioception | 45.63° | 30.19° | 3.23° | 7.00° |
| Aggregate touch | 47.63° | 31.40° | 3.23° | 6.95° |
| Medium spatial touch | 47.68° | 31.02° | 3.53° | 7.48° |

The archived approximately 16° probe predicted the relative goal quaternion from sampled eight-frame windows. On the same 65,420 samples, assuming the object was already at the goal scored **15.77°**. The reset-orientation baseline scored **103.72°**. This explains why that probe cannot substantiate accurate trajectory tracking. The held-out full-episode set likewise had strong goal-holding coverage, so its constant-goal score is an offline distribution check and has no deployment interpretation.

## Geometric and multi-hypothesis tracking

The solver jointly fit rotation and translation with a box surface residual, robust weighting, optional normal alignment and temporal priors. The oracle-previous condition supplied the true preceding pose at every decision. The reset-only trackers started with the permitted reset quaternion and estimated subsequent poses from contacts. Cube symmetry scoring minimized over the 24 proper cube rotations. The full quaternion score retained orientation identity.

| Exact-contact pilot | Full orientation error | Symmetry-aware error | Translation error |
|---|---:|---:|---:|
| Reset quaternion held constant | 90.35° | — | — |
| Oracle previous pose | 3.79° | 3.77° | 2.84 mm |
| Single hypothesis, position and normals | 89.28° | 15.81° | 11.89 mm |
| Single hypothesis, position only | 75.12° | 18.46° | 15.31 mm |
| Quantized positions | 114.33° | 22.85° | 16.58 mm |
| Single hypothesis, no palm | 99.92° | 16.35° | 11.80 mm |
| 32 hypotheses, constant-pose prior | 96.61° | 9.53° | 8.45 mm |
| 128 hypotheses, constant-pose prior | 111.08° | 9.07° | 7.60 mm |

Across the supplementary stock corpus, using all 12 published shards and weighting by active frames, oracle-previous tracking averaged **2.53°**. The single- and multi-hypothesis runs averaged **120.22°** and **120.74°** full error, with **14.65°** and **10.96°** modulo symmetry. The latter scores show that the trackers often found a geometrically plausible orientation while losing the identity required by the commanded quaternion.

The mild and target cuboid arms had four shards each. Oracle-previous tracking averaged **8.83°** and **9.30°** respectively. Autonomous local estimates averaged **115.37°** and **119.10°** full error. The stock teacher also manipulated the cuboids less reliably zero-shot, with **108/512** terminal successes on the mild cuboid and **60/512** on the target cuboid. The geometry comparison combines changed symmetries with changed motion, contact and retention distributions.

## Relative-orientation control and stopping

The frozen oracle-relative controller reproduced **349/512 terminal successes**, **468/512 strict reaches** and **21 drops**. Fixed bias reduced terminal success to **294/512 at 3°**, **144/512 at 5°**, and **2/256 at 10°**. At 5° bias the controller still strictly reached **411/512**, showing how much more sensitive the endpoint was than transient acquisition.

Holding the actual commanded targets after strict reach gave **62/512** terminal successes. Holding after a full dwell gave **235/512**, hysteresis gave **232/512**, and holding only at low angular speed gave **333/512**. None exceeded the frozen controller on the matched bank. These interventions used true orientation for their triggers.

The separate from-scratch oracle representation arms at 25.03M decisions scored **224/256** for relative quaternion, **213/256** for rotation vector, **206/256** for matrix, **195/256** for 6D, and **197/256** for absolute quaternion plus goal. They received equivalent directional goal information through different parameterizations. Their results are oracle-assisted. The warm oracle-relative continuation had no published independent panel in this snapshot.

| Orientation input to the frozen controller | Terminal out of 512 | Strict out of 512 | Drops |
|---|---:|---:|---:|
| True relative orientation | 349 | 468 | 21 |
| Constant reset orientation | 0 | 4 | 288 |
| Proprioceptive GRU | 0 | 2 | 168 |
| Aggregate touch GRU | 1 | 7 | 94 |
| Medium spatial GRU | 0 | 4 | 166 |
| Single-hypothesis geometry | 1 | 9 | 286 |
| Multi-hypothesis geometry | 0 | 2 | 326 |
| Quantized geometry | 0 | 2 | 301 |
| Geometry without palm | 0 | 5 | 300 |

The estimator-aware PPO gate remained unmet. The best tested estimated-orientation arm reached only nine strict successes. The completed experiments establish an oracle control capability and its sensitivity to tracking error. They leave reliable estimated-state finite-goal execution open.

## Continuous rotation

The CT0 expert used the privileged precision teacher with rolling targets generated from the current true orientation. Students learned through online action distillation. Their permitted observations included hand state, executed actions, commanded joint targets, remaining time, commanded axis and the selected touch input. The rolling target and true accumulated orientation were teacher-side information.

| 20-second continuous ±Y panel | Queries | At least one commanded revolution | Retained cube | Median net signed rotation |
|---|---:|---:|---:|---:|
| Privileged CT0 teacher | — | 249/256 | 243/256 | 2,887° |
| Proprioception only | 50,069,504 | 251/256 | 250/256 | 1,564° |
| Aggregate touch | 50,069,504 | 255/256 | 252/256 | 2,090° |
| Medium spatial touch | 50,069,504 | 255/256 | 254/256 | 2,551° |

Revolutions and retention are separate counts. Even without tactile input, a student learned sustained commanded-axis rotation. Touch accompanied higher median net rotation and slightly better observed retention in these runs. The result establishes continuous finger-gaiting capability in the stock task. Precise stopping, arbitrary-axis transfer and independent-seed replication remain open.

## Conclusions and remaining work

The repaired feedforward DAgger path passed the task's preservation check. Finite-angle tactile performance remained near zero across learned and geometric orientation inputs, even though continuous rotation succeeded. Exact contacts supply useful pose constraints, with oracle-previous performance demonstrating their local value. The full- versus symmetry-aware errors show that carrying absolute orientation identity across the episode remains the key unresolved perception problem. The gated JEPA and estimator-aware PPO branches have no published control results in this snapshot.

[Published panels and model records](../runs/tactile-tracking-followup/results.json) · [Checkpoint tables](../runs/tactile-tracking-followup/progress.md) · [Methods](../scripts/tactile_tracking_followup/README.md) · [Job registry](../runs/tactile-tracking-followup/jobs.json) · [Orientation sensitivity figure](../runs/tactile-tracking-followup/orientation-bias.png)
