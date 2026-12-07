# Tactile precision distillation on the stock Allegro cube

November 26, 2026

The 25,000-update privileged PPO teacher finished within 5° on **491/512 held-out rollouts (95.9%)**. Every behavior-cloning variant scored **0/256** on the autonomous development panel. Five rounds of DAgger for raw tactile and five for frozen tactile JEPA also yielded **0/256 terminal successes in every round**. The chosen raw and JEPA imitation checkpoints each scored **0/512** on the held-out simulator test. The experiment established a working collection and distillation pipeline, and the trained students rarely acquired the target orientation in closed loop. [Run results](../runs/tactile-precision-current-teacher-20261126/progress.json)

## Teacher, simulator and student observations

The teacher was the completed 25,000-update Precision Allegro PPO checkpoint, trained on the stock cube and driven by privileged simulator observations. Collection retained the same hand, cube and absolute joint-target action representation. This study used the existing teacher on the stock cube as a demonstration source. Formal locked per-angle qualification and transfer to the asymmetric cuboid were outside this experiment. [Teacher selection](../runs/tactile-precision-current-teacher-20261126/teacher-selection.json) · [Precision PPO setup](precision-stock-ppo-results.md)

The simulated tactile channel consists of **16 link-level normal-force resultants**, each represented in world XYZ and measured in Newtons. The fixture holds the wrist fixed. The simulation advances at 120 Hz and produces one student observation per four physics steps, or 30 Hz. The channel supplies link-level contact forces. It has no taxel array or shear measurement. The actor also receives joint positions and velocities, previous actions, commanded joint targets, reset orientation calibration, the requested goal, episode mode and remaining time. Simulator cube pose after reset, velocities, reward and outcome labels are stored separately. The proprioception controls omit the force channel. [Sensor implementation](../scripts/tactile_precision_distillation/sensors.py) · [Observation and collection protocol](../scripts/tactile_precision_distillation/README.md)

The sensor smoke recorded 48 teacher trials with 47 terminal successes. It verified nonzero forces, a zero initial pre-action force sample, and alignment between each post-action force sample and the next pre-action sample. The full dataset audit repeated timing, calibration and action checks across all shards. Clipping normalized actions before the affine map reproduced physical joint targets. The supervised target is therefore the clipped normalized teacher command, and the physical tracking version of that loss is expressed in rad². [Sensor and action checks](../runs/tactile-precision-current-teacher-20261126/sensor-and-action-validation.json) · [Full dataset validation](../runs/tactile-precision-current-teacher-20261126/dataset-validation.json)

## Demonstrations and evaluation

| Teacher data | Episodes | Active decisions | Outcome |
|---|---:|---:|---|
| Fixed goal | 1,024 | 608,898 | 989/1,024 terminal successes (96.6%) |
| Successive goals | 512 | 296,947 | 6.14 verified goals per 20-second episode |
| Total | 1,536 | 905,845 | 1,536 distinct initial-state hashes |

Fixed-goal collection sampled signed world-Y and random-axis targets, including exact 180° goals. The successive-goal trajectories use the precision sampler and change targets after sustained verification with the same physical state. Collection retains failed episodes. The reset-hash split assigned **1,212 episodes to training**, **167 to validation** and **157 to offline test**. Separate seed banks supplied the autonomous simulator development and test cases. [Fixed demonstrations](../runs/tactile-precision-current-teacher-20261126/data/demonstrations-fixed/summary.json) · [Successive demonstrations](../runs/tactile-precision-current-teacher-20261126/data/demonstrations-successive/summary.json)

The autonomous dimension of the comparison is a 600-tick, 20-second fixed-goal test with the 10 cm excursion limit and the original stock fall criterion. Strict reach requires three consecutive decisions within 5°. Terminal success requires surviving and ending within 5° at tick 600. Each main development panel has 256 trials and a mix of world-Y and arbitrary-axis goals. The final test uses 512 trials with different reset seeds. Autonomous student evaluations use only student actions. [Evaluator](../scripts/precision_ppo_followup/evaluate.py) · [Teacher test summary](../runs/tactile-precision-current-teacher-20261126/evaluation/teacher-test/summary.json)

## Imitation and tactile representations

Students use a two-layer ELU action head with tanh output. Recurrent arms use an eight-frame causal history and a 128-unit GRU. The encoder arms use a 32-dimensional latent. The main comparison used seed 3801, 12 epochs, AdamW at 0.0003 and batch size 256. Each main fit recorded 3,456 optimizer steps. Normalization statistics come from the training split. Encoder arms include random initialization, masked reconstruction, frozen observation-only JEPA, action-conditioned JEPA and fine-tuned observation-only JEPA. [Training code](../scripts/tactile_precision_distillation/student.py) · [Job manifest](../runs/tactile-precision-current-teacher-20261126/jobs.json)

| Variant | Strict reach / 256 | Terminal / 256 | Drops / 256 |
|---|---:|---:|---:|
| T1 Proprioception | 1 | 0 | 12 |
| T2 Raw tactile and proprioception | 0 | 0 | 5 |
| T3 Recurrent proprioception | 3 | 0 | 22 |
| T4 Recurrent raw tactile and proprioception | 2 | 0 | 34 |
| T5 Random encoder | 1 | 0 | 1 |
| T6 Reconstruction encoder | 0 | 0 | 57 |
| T7 Frozen observation-only JEPA | 1 | 0 | 130 |
| T8 Action-conditioned JEPA | 2 | 0 | 13 |
| T9 Fine-tuned observation-only JEPA | 0 | 0 | 85 |

Held-out command MSE for T4, T7 and T8 was **0.1661, 0.1654 and 0.1652**, respectively. Their corresponding physical joint-target MSE was **0.1350, 0.1345 and 0.1344 rad²**. The similar imitation errors accompanied widely different drop counts and no terminal successes. Across the extra seeds 3803 and 3804, both the selected raw and JEPA imitation variants again recorded zero terminal successes in available shards. The raw seeds each had 512 evaluated episodes. JEPA had 512 for seed 3803 and 384 published for seed 3804. [Model metrics and evaluation counts](../runs/tactile-precision-current-teacher-20261126/progress.json)

JEPA predicts future tactile embeddings at 1, 5, 10 and 20 decisions with an EMA target encoder and a variance penalty. The action-conditioned variant summarizes the executed command sequence over each prediction horizon. On held-out trajectories, T8's pretraining MSE at 20 decisions was **0.855**, compared with **1.122** for latent persistence and **0.998** with shuffled actions. Its effective rank was about **8.0** out of 32. Offline orientation probes on 65,420 test samples produced **16.27°** mean error for the raw linear control, **16.24°** for observation-only JEPA and **16.27°** for action-conditioned JEPA. These comparisons show some action-dependent predictive structure and little separation on the measured orientation probe. [Action-conditioned encoder metrics](../runs/tactile-precision-current-teacher-20261126/models/encoder-8.json) · [Matched representation probes](../runs/tactile-precision-current-teacher-20261126/representation-probes.json)

## DAgger and final evaluation

All imitation arms tied on development terminal success. The selection rule took the first tied arm in each family, **T2** for raw tactile and **T7** for JEPA. Each branch collected **1,024 learner-visited episodes per round**, queried the teacher for commands, added those episodes to its previous data and warm-started the student for six imitation epochs. The planned per-decision teacher-action probabilities were 0.50, 0.35, 0.20, 0.10 and 0. The collector also permitted teacher rescue at 8 cm displacement. Round 5 therefore included **386 raw** and **444 JEPA** interventions even with zero scheduled teacher mixing. [Selection](../runs/tactile-precision-current-teacher-20261126/selection.json) · [DAgger controller](../scripts/tactile_precision_distillation/pipeline.py) · [Raw collection round 5](../runs/tactile-precision-current-teacher-20261126/data/raw-aggregation-5/summary.json) · [JEPA collection round 5](../runs/tactile-precision-current-teacher-20261126/data/jepa-aggregation-5/summary.json)

| Round | Raw strict / 256 | Raw terminal / 256 | Raw drops | JEPA strict / 256 | JEPA terminal / 256 | JEPA drops |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 12 | 1 | 0 | 82 |
| 2 | 0 | 0 | 30 | 0 | 0 | 44 |
| 3 | 2 | 0 | 11 | 0 | 0 | 4 |
| 4 | 0 | 0 | 15 | 1 | 0 | 2 |
| 5 | 0 | 0 | 12 | 2 | 0 | 7 |

Teacher-assisted collection reached **232/1,024** terminal successes in raw round 2 and **306/1,024** in JEPA round 2. Those outcomes belong to the mixed collector. The table uses separate student-only rollouts. In the JEPA branch, drops declined from 82 to 7 between rounds 1 and 5, while target acquisition remained rare. [Round-by-round results](../runs/tactile-precision-current-teacher-20261126/progress.json)

All rounds tied at zero terminal success, so the final selection retained the original imitation checkpoints, T2 and T7. The held-out results below are for those checkpoints. The DAgger variants have autonomous development results above. [Raw selection](../runs/tactile-precision-current-teacher-20261126/raw-final-selection.json) · [JEPA selection](../runs/tactile-precision-current-teacher-20261126/jepa-final-selection.json)

| Policy | Strict reach | Terminal success | Drops |
|---|---:|---:|---:|
| Privileged teacher | 505/512 | **491/512 (95.9%)** | 6/512 |
| Raw tactile and proprioception | 1/512 | **0/512** | 11/512 |
| Frozen tactile JEPA and proprioception | 4/512 | **0/512** | 268/512 |

The asymmetric PPO integration smoke completed three updates and 1,536 decisions. The planned online comparison required more than 10% autonomous terminal success and more than 25% strict reach, so neither branch advanced to the substantive PPO or robustness evaluations. [Asymmetric smoke checkpoint](../runs/tactile-precision-current-teacher-20261126/pilot-asymmetric/complete.json) · [Raw PPO gate](../runs/tactile-precision-current-teacher-20261126/raw-ppo-gate.json) · [JEPA PPO gate](../runs/tactile-precision-current-teacher-20261126/jepa-ppo-gate.json)

## Interpretation

The dominant observed failure was acquisition. Even the lower-drop branches almost never achieved three consecutive decisions in tolerance. The experiment transferred some supervised action structure and tactile predictive information. Neither transferred reliably into closed-loop orientation control at the tested budgets. The results leave open whether a different history, sensor signal, deployment state estimator, teacher action target or learning objective would improve the students. The current data cannot isolate which of those factors caused the acquisition gap. The study concerns simulated link-normal forces with reset calibration on the stock cube. Hardware tactile sensing and geometry generalization remain unevaluated.
