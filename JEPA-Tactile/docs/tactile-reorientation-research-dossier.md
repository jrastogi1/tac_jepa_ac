# Tactile-only in-hand reorientation and JEPA generalization

December 1, 2026

The objective is to rotate a grasped object on the simulated Allegro hand to a requested rotation anywhere in SO(3), including exact 180° turns about arbitrary axes, and finish within 5° while retaining the object. The strict deployment interface receives spatial tactile measurements, its own previous command, requested rotation relative to reset, and elapsed time. Simulator object state and hand joint readings are available to trainers and diagnostic controls. The existing results identify two distinct bottlenecks. Sparse and symmetric touch makes orientation identity difficult to maintain, and continued PPO can degrade an already competent motor policy. A general-purpose strict-touch checkpoint remains an open deliverable.

## Benchmark and interpretation

- The stock precision task runs physics at 120 Hz and makes control decisions at 30 Hz. The new physical panels use 600 decisions, a 10 cm excursion limit in addition to stock termination, and full quaternion geodesic error. Terminal success requires reaching the goal at the deadline while retaining the object. Strict reach requires three consecutive in-tolerance decisions. Both outcomes and drops belong in every comparison.
- A requested world-axis rotation specifies the endpoint. The hand can take any physical path. Exact +180° and −180° about the same axis represent the same rotation. Quaternion sign equivalence must carry through training, goal filtering, and evaluation.
- Earlier papers and local experiments use different horizons, angle ranges, reset banks, and retention definitions. The early ±15°/±30° result, pooled mixed-goal success, dense world-Y performance, Haar results, and worst-angle performance describe different capabilities. The historical requirement of 95% at every sampled world-Y angle needs a per-angle qualification panel. Random-axis coverage requires additional finite samples over SO(3). [Historical methods and metrics](tactile-jepa-reorientation-methods-and-results.md) · [Precision benchmark](precision-stock-ppo-results.md) · [Current evaluator](../scripts/relative_touch/evaluate.py)

## Experiment history

| Experiment family | Result and implication |
| --- | --- |
| Early tactile PPO and pose-assisted planning | Tactile PPO reached 71.1% on four validation angles, ±15° and ±30°. Pose-aware MPC-scaffold imitation reached 126/132 on those angles in a separate evaluation. The strongest logged pose-aware learned planner through 180° world Y reached 142/300 with 78 drops when the drop cost was disabled. The default reached 139/300 with 44 drops. The POISE continuation reached 183/1,440 on a different 160-tick dense sweep. |
| Privileged precision PPO and R87 | Archived precision PPO reproduced 513/528 terminal and 524/528 strict at 600 decisions, with 87.5% at its worst sampled angle. On earlier independent panels R87 reached 998/1,152 terminal across dense world Y, 219/256 on arbitrary exact half-turns, and 416/512 on Haar goals with oracle orientation. |
| Distillation and direct RL | Repaired privileged DAgger preserved expert control and learned it from random initialization, reaching 238/256 for the latter at 25.03M queries. The earlier raw-touch and JEPA precision-distillation candidates both had zero autonomous terminal successes on the final held-out bank. A later direct recurrent asymmetric PPO campaign produced zero published terminal successes after about 1.9B decisions. |
| Continuous spinning and stopping | F6 tactile control retained 254/256 and completed at least one commanded-axis revolution on 255/256 in the world-Y continuous task. On a different finite-goal bank, learned passive stopping and fixed-time stopping each succeeded on 2/512, while direct oracle-relative control reached 436/512. Learned handoff plus the same active oracle stabilizer reached 114/128, versus 110/128 for oracle timing. The speed-conditioned teacher passed none of 12 speed and braking tests. |
| Estimated orientation and coupled PPO | Estimated-orientation substitutes in the earlier frozen-controller test gave 0–1 terminal successes per 512 episodes, versus 349/512 with true relative orientation. Subsequent stock and R87 coupling each consumed 524.3M decisions. Both scored 0/512 on the final mixed-goal oracle substitutions and 0/256 on exact half-turns. Estimated-state errors remained large. |
| Geometry, placement, and motor priors | The best completed held-out cuboid observer averaged 95.9° error. The matched no-anchor shape-blind control diverged. Ten- and fifty-site placement screens favored different layouts for global error and short-horizon motion. The eight-dimensional motor prior improved action RMSE from 0.594 for zero code to 0.461, with 0.160 for the action-informed posterior. These were offline results. |
| Other preservation follow-ups | Static, tangential-force, and torsional-load screens retained 64/64 each around a settled grasp. Partial sequence anchoring gave the lowest active-frame orientation error in the smoke, 75.2°, with 0/128 terminal across all three anchor settings. The campaign verified external goal scheduling and estimator-label accounting. The privileged latent alignment comparison tested a frame MLP at smoke scale. |

[Historical methods](tactile-jepa-reorientation-methods-and-results.md) · [Precision distillation](tactile-precision-distillation-results.md) · [Direct PPO](tactile-recurrent-ppo-stop-results.md) · [Tracking follow-up](tactile-tracking-followup-results.md) · [Motion and control](tactile-motion-tracking-and-control-results.md) · [Coupled control](estimator-coupled-allegro-results.md) · [Preservation experiments](preserved-motor-tactile-reorientation-results.md)

## New motor regression audit

All rows use the same 128-reset mixed-goal bank and clean oracle orientation. Slurm job 8680157 evaluated the checkpoint sequence. Job 8680548 evaluated all six nontrivial swaps of the final continuation's embedding, recurrent memory, and motor head into the original network.

| Checkpoint | Terminal | Strict reach | Drops |
| --- | ---: | ---: | ---: |
| Archived R87 | 101 | 124 | 7 |
| Clean continuation update 77 | 90 | 111 | 15 |
| Update 191 | 89 | 117 | 11 |
| Update 306 | 80 | 111 | 18 |
| Update 382 | 95 | 115 | 14 |
| Update 763 | 11 | 32 | 37 |
| Update 1,526 | 0 | 0 | 53 |

| Components taken from update 1,526 | Terminal | Strict reach | Drops |
| --- | ---: | ---: | ---: |
| Embedding | 1 | 14 | 21 |
| Memory | 48 | 58 | 25 |
| Motor head | 10 | 20 | 65 |
| Embedding and memory | 0 | 0 | 35 |
| Embedding and motor head | 0 | 0 | 51 |
| Memory and motor head | 0 | 1 | 54 |

The sharpest measured decline occurs between updates 382 and 763. Exact action and replay-likelihood parity at initialization validates the initial wrapper, while the swap experiment measures incompatibility among learned components at the end. Neither experiment identifies the optimizer update or training choice that initiated the decline. The prior noisy continuation reached 4/512 clean terminal, compared with 0/512 for clean continuation. The arms had unequal budgets and one seed each. [Checkpoint sweep](../runs/relative-touch-so3/motor-audit) · [Weight swaps](../runs/relative-touch-so3/motor-transplants) · [Earlier continuation](preserved-motor-tactile-reorientation-results.md)

## Sensing, orientation identity, and control

The stock cube's geometry admits 24 proper rotational symmetries. A static force or contact patch can constrain a set of poses while leaving face identity ambiguous. Temporal history can resolve some ambiguity when it has a reliable initial reference and enough measurements through the roll. A slip, contact gap, or incorrect face association can move the estimate to the wrong symmetry branch. Full orientation then remains wrong even when the estimated geometry fits the contact. Using symmetry-equivalent success as a secondary diagnostic can expose this failure. The primary goal still tracks full physical orientation.

The original centroid feature used a positive weight threshold. PhysX compression was negative in this contact convention, which suppressed the centroid channels. The corrected centroid improved local motion estimation. On the full motion corpus, retrospective proprioception averaged 6.24° one-step error, aggregate force 5.90°, corrected centroids 5.55°, and spatial force bins 5.58°. The learned-kinematic tracker still averaged 108.0° full-trajectory error, 38.7° cube-equivalent error, and 70.9% identity-loss frames. Contact geometry had full local rank on 71 of 14,254 evaluated frames. R87 terminal success on a separate 256-trial panel fell from 217 at 1° static bias to 185 at 3°, 88 at 5°, and zero at 10°. Two decisions of latency gave 52/256. [Motion results](tactile-motion-tracking-and-control-results.md)

### New reset information audit

The audit replayed 3,000 archived fixed-goal resets. Recorded first-frame force and previous command were zero. It measured the change in true orientation before a link exceeded 2.5 mN and before another valid link had an absolute direction dot product below 0.5 with the strongest force. The latter is an information proxy and does not establish full pose observability.

| First observed signal | Episodes | Median decision | Median rotation from reset | 90th percentile rotation | Already moved over 5° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any link | 2,999 | 2 | 3.6° | 8.9° | 34.4% |
| Two force directions | 2,998 | 8 | 37.3° | 82.8° | 98.8% |

Within repeated identical world-Y commands, predicting the empirical group-mean first expert action yields a minimum observed RMSE of 0.453 in normalized action space on those samples. Two random distinct resets from the same command group have opposite saturated expert targets on 8.7% of joint components. A fixed reset action could still be a better policy for establishing contact. The result quantifies ambiguity in imitating the archived expert's initial action. [Reset measurements](../runs/relative-touch-so3/reset-information.json) · [Audit code](../scripts/relative_touch/reset_information.py)

### New locked oracle reference

Each column contains 96 episodes. Cells show terminal / strict / drops. The same reset seed, goal arrays, and recorded initial-state hash were used for the stock cube and target 45 × 35 × 55 mm cuboid. This oracle-reference policy still uses hand state, tactile input, and true relative orientation.

| Geometry | In-distribution axes | Held-out axes | Exact half-turns | Haar SO(3) |
| --- | ---: | ---: | ---: | ---: |
| Stock | 79 / 94 / 1 | 80 / 95 / 1 | 78 / 91 / 4 | 76 / 93 / 3 |
| Target cuboid | 1 / 17 / 15 | 2 / 14 / 24 | 0 / 7 / 25 | 2 / 8 / 18 |

Stock control has room for tactile improvement. The target object also needs a stronger motor reference. Because both references use oracle orientation, the target result isolates a broad motor and physics transfer problem from the difficulty of onboard orientation estimation. [Stock reference](../runs/relative-touch-so3/evaluation/stock/oracle/complete.json) · [Target reference](../runs/relative-touch-so3/evaluation/target/oracle/complete.json)

## What JEPA has demonstrated

Action-conditioned one-step pretraining improved some local planning diagnostics. In one matched causal ablation, correctly aligned actions yielded 9.3% success versus 4.0% for shuffled actions, with a paired difference of +5.33 points and a 95% interval of −2.00 to +13.89. Matched five-step physical planning scored at most 0.7% in the reported comparison. A local latent predictor can learn action-sensitive structure while leaving the terminal cost or long-horizon control unreliable. The project also found a branch-restoration bug that erased tactile history in some earlier comparisons. Use the erratum when interpreting those branch results. [Causal planning](causal-planning-results.md) · [Temporal JEPA](action-temporal-jepa-results.md) · [Restoration erratum](branch-history-erratum.md)

- At 1% labeled trajectories, frozen action-conditioned JEPA gave 53.97° 30-decision error versus 59.38° for raw tactile. Raw tactile had lower one-decision error from 5% through 100% labels. Pretraining used the unlabeled training split. Fine-tuning reduced one-decision error by 0.03° relative to the trainable projection but did not improve full orientation replay relative to raw tactile. Persistent-history JEPA gave the lowest absolute replay error among these arms, 101.3°. [Motion representation and label-efficiency results](tactile-motion-tracking-and-control-results.md)
- Earlier physical friction shifts gave terminal JEPA a +1.11-point average advantage over masked reconstruction, with a 95% interval of −5.97 to +7.36, and +6.67 points over a random encoder, with an interval of +0.28 to +12.36. Those evaluations used reused validation grasps. A separate physical sensor-shift benchmark gave terminal JEPA 3.0%, masked reconstruction 3.4%, and random features 5.4% averaged over four shifts. [Friction study](contact-jepa-friction-results.md) · [Sensor-shift study](contact-jepa-results.md) · [Online comparison](contact-jepa-online-results.md)
- The research hypothesis is that action-conditioned tactile pretraining provides a better prior for contact transitions and object motion, especially with few labels. Motion probes and prediction losses test mechanisms. Autonomous terminal success on locked physical shifts tests the policy claim. [V-JEPA 2](https://arxiv.org/abs/2506.09985)

## Implemented comparison and execution status

- **Offline fit.** Three downstream seeds and four arms share the frozen R87 motor head, recurrent architecture, sequence sampling, and training budget. The encoder treatments are correctly action-conditioned JEPA, shuffled-action JEPA, masked reconstruction, and scratch. The fit uses archived fixed-goal F6 trajectories and frozen R87 hidden-state and bounded motor targets. Training excludes the polar caps with absolute axis Z above 0.8 and rotations above 175°. Separate physical reset shards provide development and offline test data. The initial Slurm fit attempt, 8680547, stopped at a numeric agreement check before publishing a fit. Its observed max absolute discrepancy on the checked tensor was 0.000263 against a 0.0002 absolute tolerance. Recheck the numerical implementation and rerun with a documented precision test before using any checkpoints. [Fit code](../scripts/relative_touch/fit.py) · [Initial fit log](../logs/relative-touch-fit-8680547_0.log)
- **Online imitation.** The smoke completed two iterations, with 1,024 shared teacher queries, 456 teacher-executed decisions, 568 learner-executed decisions, and 33 resets. It saved acted and masked checkpoints initialized for the smoke. Their final logged losses were 0.4353 and 0.4395. The planned seed-0 pilot uses both students to generate shared physical states and trains both on the same targets. It allocates 512 lanes × 32 decisions × 96 rounds, or 1,572,864 queries. Independent autonomous evaluation is needed after fitting. [Smoke output](../runs/relative-touch-so3/online-smoke/seed-0/complete.json) · [Online code](../scripts/relative_touch/online.py)
- **Locked evaluation.** Each geometry includes matched in-band and polar-cap axes at the same sampled angles, exact random-axis half-turns, and Haar orientations. Oracle references have published. The evaluator can compare each fitted policy with its own touch zeroed and can perturb the oracle input contract to diagnose missing motion feedback and calibration. Pair results by physical reset and report seed-level variation. [Stock bank](../runs/relative-touch-so3/locked-stock.json) · [Target bank](../runs/relative-touch-so3/locked-target.json) · [Oracle ablation matrix](../runs/relative-touch-so3/oracle-ablations.json) · [Evaluation code](../scripts/relative_touch/evaluate.py)

## Proposed experiments and decisions

1. **Establish a repeatable tactile initial condition.** Run a matched stock start versus a short touch-establishing action. Measure pre-contact motion, initial retention and contact diversity, time to first stable grasp, and absolute terminal error. Report both the original reset-relative benchmark and any separately defined contact-relative task. A visually or physically calibrated initial pose would be a distinct deployment assumption. Prefer a high-information contact sequence over longer waiting if waiting repeatedly moves or drops the object.
2. **Train control on learner-visited trajectories.** Run the matched offline fit and the shared DAgger pilot, then score the resulting checkpoints autonomously. A fixed expert protects the archived oracle reference while learner data exposes slips, off-axis motion, recovery, and failures near the goal. Track data by trajectory and log teacher intervention so assisted collection cannot be mistaken for autonomous performance. If the student still cannot approach the goal, prioritize deliberate contact establishment and training examples covering both acquisition and active near-goal stabilization. [DAgger](https://proceedings.mlr.press/v15/ross11a.html)
3. **Represent orientation uncertainty explicitly.** Compare a recurring single pose, a symmetry-aware multimodal tracker, and the direct recurrent student. Measure full and symmetry-equivalent error, identity slips after contact gaps, and reliability by angular speed and contact coverage. Test a tactile-distinguishable object with minimal mechanical changes to estimate the effect of identity cues. Use geometry and contact hypotheses to avoid committing prematurely to a single face. Retain a matched cube benchmark. [Tac2Pose](https://arxiv.org/abs/2204.11701) · [DLR modular tactile manipulation](https://arxiv.org/html/2303.04705)
4. **Build object transfer into the motor reference.** Run a teacher trained across multiple object geometries and friction settings on a fresh target geometry. Its ability to acquire, stabilize, and retain the object is a diagnostic for subsequent tactile transfer experiments. A curriculum of rolling intermediate targets can help acquisition. Fixed-goal trials with active stabilization are still needed at the final requested orientation. AnyRotate demonstrates multi-axis sustained rotation with rich touch and rolling targets. DLR's estimator-coupled policy demonstrates goal-conditioned tactile control on 24 discrete orientations of several shapes. The Allegro experiment uses continuous target sampling and a stricter terminal benchmark. [AnyRotate](https://arxiv.org/abs/2405.07391) · [Estimator-Coupled RL](https://arxiv.org/html/2311.04060)
5. **Isolate the JEPA effect.** Compare matched acted, shuffled, reconstruction, and scratch runs across seeds, including low-label budgets. Keep splits independent by physical reset, keep locked target geometry out of pretraining, and record all pretraining support so goal or axis overlap is visible. Use paired seed and reset intervals for terminal success, with acquisition, drops, orientation error, and contact ablations as supporting measures. Treat axis, friction, sensor, shape, and real-hardware transfer as distinct claims. The stock-only and frozen-motor comparisons can establish a limited effect even while held-out geometry remains difficult.
6. **Qualify the controller across angles and axes.** Report successes and trial counts by angular range, principal and off-axis directions, dense world Y through 180°, exact random half-turns, and Haar sampling. Include retention, full error, and uncertainty at the worst measured conditions. Select checkpoints on development resets and use new locked banks for the final claim.

## Artifact index

- [Main research history and historical reports](tactile-jepa-reorientation-methods-and-results.md)
- [Early experiments and baseline comparisons](reorientation-results.md), [supervised diagnostics](supervised-diagnostic-results.md), [multistep JEPA](multistep-jepa-3000-results.md), [physical multistep evaluation](multistep-physical-results.md), and [progress control and counterfactuals](reorientation-progress-results.md)
- [Force JEPA](force-jepa-results.md), [autoresearch experiments](autoresearch-results.md), [contact hierarchy](contact-aware-hierarchy-execution.md), and [online spatial sensing and distillation](spatial-tactile-online-distillation-results.md)
- [Latest campaign artifacts](../runs/relative-touch-so3), including physical traces, per-episode scores, matrices, and smoke checkpoints
- [Policy inference](../scripts/relative_touch/policy.py), [offline fit](../scripts/relative_touch/fit.py), [online imitation](../scripts/relative_touch/online.py), [evaluation](../scripts/relative_touch/evaluate.py), and [motor audit](../scripts/relative_touch/motor_audit.py)
