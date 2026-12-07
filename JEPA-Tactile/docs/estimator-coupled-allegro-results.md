# Estimator-coupled reinforcement learning for Allegro reorientation

November 30, 2026

## Summary

The first estimator-coupled reinforcement learning sweep completed its planned budget. Three coupled policies each trained for 524,288,000 decisions, including 393,216,000 after oracle input was disabled. The best autonomous policy, E5 with physical target filtering, finished within 5° in **4 of 512** mixed-goal trials. E9 with tactile centroids reached 5° for three consecutive decisions in **30 of 512** trials, the highest strict-reach count among the coupled arms.

Providing true object state at evaluation improved the coupled policies to **7–12 terminal successes per 512**, and a separately trained privileged policy scored **6/512**. Every coupled policy scored **0/256** on exact random-axis half-turns in both observation modes. The experiment therefore identifies a control bottleneck as well as an estimation bottleneck. The earlier R87 controller scored **423/512** on its fresh mixed oracle-relative panel. That is a historical reference from a different controller and training recipe. [Prior tracking and control study](tactile-motion-tracking-and-control-results.md)

## Task and implementation

The task used the stock Allegro hand and cube in Isaac Lab, with 30 Hz decisions, four physics steps per decision, and 600-decision fixed-goal episodes. Training sampled 40% Haar-relative goals, 20% random axes with uniform angles, 15% world-Y rotations, 15% exact random-axis half-turns, and 10% small goals including exact holds. The first sweep used a 20° training tolerance and three-decision dwell. All held-out success counts in this report use the separate strict 5° benchmark. The successive-goal bank supplied a public target every 150 decisions and preserved the estimated state across target changes.

The feedforward PPO actor used joint positions and velocities, applied targets, tracking errors, previous bounded actions, goal metadata, and object position and relative orientation from either the recursive estimator or the oracle. E9 added corrected force and centroid observations. The critic received the privileged simulator observation. The 512/512/512/512 residual estimator carried object position, a unit quaternion, linear and angular velocity, and a 32-dimensional latent. It initialized orientation at the physical reset and used the nominal hand-centered position. The MLP predicted residuals, with world-frame rotation increments left-composed on SO(3). Only a physical reset recalibrated the belief.

Each production update used 4,096 environments and 32 decisions per rollout. PPO used five epochs and four minibatches, a 0.2 clip, 0.99 discount, 0.95 GAE, 0.001 entropy coefficient, and an initial learning rate of 0.0003 with adaptive KL. After PPO optimized its stored rollout observations, a separate AdamW optimizer unrolled the estimator through 32 decisions on 128 sampled lanes. The loss weighted normalized position, orientation, linear-velocity and angular-velocity errors by 0.25, 1.0, 0.1 and 0.25. Oracle input was sampled per lane for each rollout, with probability decaying linearly from 1 to 0 over the first 1,000 updates. The estimator continued to run in both modes.

The policy stored Gaussian draws before tanh, used the transformed likelihood, and applied the bounded actions as physical joint targets. E5 blended the current and requested targets once per decision using a 0.2-second exponential time constant. Reward included signed orientation progress with positive progress capped at 2° per decision, position and joint penalties, target smoothness, a hold term, a near-goal angular-speed penalty, a verified-goal bonus, and a drop penalty. Tracking-error termination used the previous decision's synchronized error, applied only in estimated-state training, and stepped through 90°, 60°, and 45° thresholds after the first 100 updates. Held-out evaluation disabled that termination. [Implementation and validation](../scripts/ecrl/README.md) · [Training code](../scripts/ecrl/train.py)

## Completed runs and controls

| Run | Treatment | Completed budget | Training wall time |
| --- | --- | ---: | ---: |
| E0 | Matched privileged PPO | 131,072,000 decisions, 1,000 updates | 52 min |
| E1 | Frozen E0 actor with an observer fit on oracle-driven rollouts | 5,013,504 observer-training decisions | — |
| E2 | Frozen E0 actor with the E1 observer adapted on estimated-state rollouts | 5,013,504 additional observer-training decisions | — |
| E3 | Scratch coupled PPO, proprioception and tracking errors | 524,288,000 decisions, 4,000 updates | 3 h 44 min |
| E5 | E3 with 0.2 s physical target filtering | 524,288,000 decisions, 4,000 updates | 3 h 39 min |
| E9 | E3 with corrected tactile centroids | 524,288,000 decisions, 4,000 updates | 3 h 20 min |
| E4 preparation | Feedforward imitation of the archived privileged precision teacher | 5,013,504 expert queries | — |

E4 preparation achieved **0/512 oracle terminal successes**, **2/512 strict reaches**, and **22/512 drops**. The prespecified warm-start gate required 77.6% oracle terminal success, so E4 coupled PPO did not start. This tests the chosen feedforward imitation procedure at 5M queries. Warm-started EcRL performance remains open. [Warm-start gate](../runs/ecrl-so3/E4-blocked.json) · [Slurm job registry](../runs/ecrl-so3/jobs.json)

## Held-out mixed goals

Terminal success requires the cube to be retained through decision 600 and within 5° at that decision. Strict reach requires three consecutive decisions within 5° at any point. A trial can reach strictly and later leave tolerance or drop. Each row below uses 512 trials per observation mode.

| Run | Estimated terminal | Estimated strict | Estimated drops | Oracle terminal | Oracle strict | Oracle drops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 1 | 8 | 30 | 6 | 14 | 5 |
| E1 | 0 | 17 | 99 | 6 | 14 | 5 |
| E2 | 0 | 9 | 48 | 6 | 14 | 5 |
| E3 | 1 | 8 | 277 | 7 | 22 | 240 |
| E5 | **4** | 26 | 233 | 9 | 57 | 225 |
| E9 | 2 | **30** | 249 | **12** | **61** | 200 |

E0, E1 and E2 share the frozen E0 actor in evaluation, so their identical oracle counts represent the same control baseline. For E1 and E2 under estimated state, the mean of the four shard-level orientation-error averages fell from **106.6° to 42.7°** and drops fell from **99 to 48**. Terminal success remained zero for both. Shard averages use active trajectory frames, and episode survival changes the mix of frames. The result supports observer adaptation on its closed-loop distribution within this frozen-actor comparison.

Among retained estimated-state trials, median final **goal** error was **43.6° for E3**, **34.9° for E5**, and **41.8° for E9**. For retained oracle-state trials these were **27.0°**, **18.9°**, and **21.3°**. These medians describe surviving episodes and should be read alongside the drop counts. [E0](../runs/ecrl-so3/E0-evaluation-summary.json) · [E1](../runs/ecrl-so3/E1-evaluation-summary.json) · [E2](../runs/ecrl-so3/E2-evaluation-summary.json) · [E3](../runs/ecrl-so3/E3-evaluation-summary.json) · [E5](../runs/ecrl-so3/E5-evaluation-summary.json) · [E9](../runs/ecrl-so3/E9-evaluation-summary.json)

## Held-out generalization

Entries are terminal successes with **estimated / oracle** state. All reported shards for these banks were published.

| Run | Dense world Y, 288 trials | Exact random-axis 180°, 256 trials | Haar SO(3), 256 trials | Scheduled successive, 256 trials |
| --- | ---: | ---: | ---: | ---: |
| E0 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 0 |
| E1 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 0 |
| E2 | 1 / 2 | 0 / 0 | 0 / 0 | 0 / 0 |
| E3 | 3 / 5 | 0 / 0 | 0 / 1 | 0 / 0 |
| E5 | 2 / 15 | 0 / 0 | 1 / 1 | 0 / 0 |
| E9 | 1 / 16 | 0 / 0 | 0 / 0 | 0 / 0 |

The successive column scores the final target at the episode deadline. All coupled arms also recorded zero strict reaches on exact half-turns. The world-Y results indicate isolated successes on that axis, with little transfer to arbitrary-axis goals. [Evaluation bank configuration](../runs/ecrl-so3/E9-evaluation-matrix.json)

## Behavior during training

The checkpoint development bank used 128 trials per checkpoint, while the final mixed bank used 512. On the development bank, estimated-state terminal success counts at updates 250, 1,000 and 2,000 were **0, 0, 0** for E3 and E5, and **0, 0, 1** for E9. Strict reaches at those checkpoints were **1, 2, 3** for E3, **2, 5, 5** for E5, and **1, 7, 7** for E9. This indicates some acquisition progress during and after oracle decay, with little improvement in endpoint precision.

| Run | Final training rollout mean estimator error | Final training rollout mean rotation per decision | Final rollout tracking terminations |
| --- | ---: | ---: | ---: |
| E3 | 24.2° | 1.51° | 711 |
| E5 | 22.9° | 0.84° | 446 |
| E9 | 23.7° | 1.71° | 689 |

These are on-policy training measurements with tracking-error termination active. The held-out evaluation uses complete surviving trajectories and disables that reset rule. The lower movement per decision under filtering is consistent with smoother behavior, but the study leaves the effects of motion speed, contact preservation, and filtering on observability unresolved. [E3 training log](../runs/ecrl-so3/E3/training.jsonl) · [E5 training log](../runs/ecrl-so3/E5/training.jsonl) · [E9 training log](../runs/ecrl-so3/E9/training.jsonl)

## Interpretation and scope

- **Control and estimation both contributed to failure.** The oracle substitution improved endpoint precision within each coupled actor, and oracle performance still remained below 2.4% on mixed goals. This block did not isolate the effects of the 20° training objective, capped reward, action parameterization, and training budget against the historical R87 recipe. E0 also used a smaller interaction budget than the coupled arms.
- **Filtering and tactile inputs shifted different outcomes.** E5 retained the cube more often and had the best observed autonomous terminal count. E9 had the highest strict-reach count. The terminal counts are small and the production comparison used one training seed per arm, so differences of a few successes are descriptive.
- **Observer adaptation improved tracking metrics under a frozen actor.** E2 reduced the measured orientation error and drops relative to E1, while neither observer-controller combination terminally succeeded. The coupled arms still dropped in 46–54% of estimated-state mixed trials.
- **This sweep establishes no autonomous exact-half-turn or successive-goal competence.** Warm-started EcRL, later precision curriculum stages, deadline conditioning, shape conditioning, and coupled JEPA have no performance result in this sweep.

## Engineering and reproducibility

CPU checks covered quaternion sign and half-turn behavior, recursive gradients, a synthetic rotation fit, actor-input masking, the target filter, and the transformed action likelihood. The initial privileged and scratch smokes hit an initialization-order error before training. Initializing the calibration buffer before reading the object pose at physical reset resolved it. Retries passed, along with a 64-episode autonomous checkpoint-reload smoke and the 32-, 512-, and 4,096-environment scale checks. Production completion markers, training logs, evaluation matrices, and trial-level metrics are stored under the run directory. [Validation and launch commands](../scripts/ecrl/README.md) · [Job registry](../runs/ecrl-so3/jobs.json)
