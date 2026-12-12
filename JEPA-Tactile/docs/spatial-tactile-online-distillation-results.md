# Spatial tactile sensing and online distillation for Allegro cube reorientation

**Results through November 28, 2026.** The 16-dimensional factorized teacher retained strong privileged control at 92.4% terminal success. The best tactile-only result at the published 104.9M-decision latent checkpoint was 1/512 terminal successes. Supplying the true relative goal quaternion raised online DAgger to 358/512, versus 0/512 for ordinary aggregate-force input. This is evidence that directional orientation information matters in this setup. The weak full-privileged online control also shows that observation limits alone cannot explain the failures.

## Starting point and task

The experiment reused the frozen 25,000-update privileged precision PPO teacher on the stock Allegro hand and cube in Isaac Sim. The earlier teacher action-path audit scored 486/512 through the original and clipped paths and 493/512 through the physical-target round trip. The earlier teacher-sized privileged raw-action clone scored 236/256. Prior tactile behavior cloning and small-round DAgger had zero reported terminal successes. The earlier direct recurrent tactile PPO run stopped at 1.915B logged decisions, with zero terminal successes across 640 published checkpoint trials and its last saved checkpoint unevaluated.

The precision task uses 16 absolute joint commands, 120 Hz physics and 30 Hz policy decisions. The main independent evaluations use deterministic student actions on matched fixed-goal reset banks over 600 decisions, or 20 seconds, with stock retention. Goal panels include signed world-Y targets and arbitrary-axis rotations. Terminal success requires retaining the cube and finishing within 5°. Strict reach requires three consecutive decisions within 5° at some point in the trial. The independent metrics differ from the 30-tick reward verification criterion.

## Teacher and learning objective

The original teacher receives 146 privileged features, including true object pose and velocities, hand state, the goal and task progress. Per decision the PPO environment sums:

| Component | Contribution |
|---|---|
| Orientation | `1 / (θ + 0.1)`, with shortest full SO(3) error θ in radians |
| Position | `−10d`, with distance in meters from the nominal in-hand position |
| Action magnitude | `−0.0002 Σ aⱼ²` |
| Hold | +1 inside the current tolerance |
| Near-goal angular speed | `−0.05 max(0, 1 − θ/20°) ‖ω‖²` |
| Verified goal | +250 once per goal after the consecutive dwell requirement |

The final setting was 5° for 30 decisions. PPO used rewards to estimate advantages. The online DAgger trainer used frozen expert labels on student-visited states and optimized supervised losses.

The primary DAgger configuration used seed 5501, 2,048 environments, 64 decisions per rollout, a 256-unit GRU, a 256/256 input embedding, and a 1024/512/256/128 motor head. Each rollout supplied 131,072 expert queries, followed by five supervised epochs with four contiguous sequence minibatches, AdamW at 0.0001 and gradient clipping at 1. The teacher labeled the pre-action observation in each lane, and the student executed its own action. Ordinary actors received hand state, prior clipped actions, commanded targets, reset orientation calibration, the commanded goal and task settings, plus the selected touch channels. Oracle conditions added explicitly labeled privileged fields. The main loss was physical joint-target MSE, with raw-action and auxiliary alternatives in separate arms. An iteration could carry recurrent memory across rollout boundaries, and physical termination reset that lane’s memory.

## Sensor audit and matched offline tracking

The object-filtered PhysX sensor used 16 finger links. The spatial variants assigned contact points to the nearest region on the corresponding collision surface in the link frame. They are idealized simulator measurements. The tested layouts excluded the palm. The 32-lane audit found **3.82 µN** maximum spatial normal-force conservation error and **7.63 µN** maximum discrepancy with the original normal-force matrix. The detailed-sensing and original teacher panels both scored **495/512 terminal**, **509/512 strict**, and **5 drops**.

The full collection completed all 60 shards, yielding **6,000 episodes and 3,557,974 active decisions**. It targeted 3,000 fixed-goal teacher episodes and 1,000 each of successive goals, perturbed exploration and recovery. Sensor comparisons used the same trajectory labels and reset-based data splits. The persistent models shared the same GRU architecture and measured full-quaternion error. The repository also records constant, instantaneous, recursive SO(3), 6D rotation and sequence-length experiments, plus symmetry-aware and time-resolved metrics.

| Persistent estimator input | Validation mean | Test mean |
|---|---:|---:|
| Proprioception only | 45.33° | 45.63° |
| Aggregate normal forces | 45.18° | 47.63° |
| Aggregate + centroid | 47.45° | 49.80° |
| Aggregate + moment | 45.63° | 46.67° |
| Normal + tangential force | 46.26° | 47.74° |
| Sparse spatial, 48 sites | 45.36° | 47.91° |
| Medium spatial, 144 sites | 46.66° | 47.68° |
| High-resolution spatial, 304 sites | 47.74° | 49.80° |
| Combined spatial, location and tangential | 48.04° | 50.72° |
| 10 sites selected from training contacts | 47.87° | 49.96° |
| 50 selected sites | 46.87° | 48.30° |
| 50 geometry-distributed sites | 45.63° | 47.82° |

None of the tested tactile architectures improved mean test error over proprioception alone. The errors remain large relative to the 5° objective. This comparison is specific to the chosen sensing channels, estimators and trajectory distribution.

## Online action DAgger and orientation ablations

| Actor input | Expert decisions | Trials | Terminal | Strict | Drops |
|---|---:|---:|---:|---:|---:|
| Proprioception | 26.2M | 256 | 0 | 3 | 15 |
| Aggregate touch | 52.4M | 512 | 0 | 6 | 1 |
| Aggregate + centroid | 26.2M | 256 | 0 | 2 | 25 |
| Aggregate + moments | 26.2M | 256 | 0 | 5 | 6 |
| Sparse spatial touch | 52.4M | 512 | 0 | 7 | 2 |
| Medium spatial touch | 52.4M | 512 | 0 | 3 | 2 |
| Richer sensing + orientation auxiliary | 26.2M | 256 | 0 | 1 | 3 |
| Aggregate touch + orientation auxiliary | 26.2M | 256 | 0 | 1 | 1 |
| 50 selected sites | 26.2M | 256 | 0 | 2 | 7 |
| 50 geometry-distributed sites | 26.2M | 256 | 0 | 2 | 7 |

| Orientation diagnostic at 52.4M | Terminal out of 512 | Strict out of 512 | Drops |
|---|---:|---:|---:|
| Full privileged state, raw-action loss | 80 | 327 | 174 |
| True current quaternion + aggregate touch | 234 | 404 | 24 |
| True relative goal quaternion + aggregate touch | 358 | 482 | 17 |
| True scalar angular error + aggregate touch | 2 | 12 | 17 |
| Estimated orientation + aggregate touch | 1 | 9 | 6 |

True current and relative orientation supply equivalent directional information when the commanded goal is known. The gap between those two arms suggests that how the input is represented matters. The full-state control also used raw-action loss, so its comparison with the quaternion arms changes both the observation schema and the objective. A relaxed 20° medium-spatial training arm finished with 1/256 terminal successes at 20°, with 38/256 reaching 20° at least once.

In separate recovery rollouts, switching from the aggregate student to the original teacher at tick 25 yielded 249/256 terminal successes. The medium-spatial counterpart yielded 251/256. Switching at tick 120 still yielded 232/256 and 243/256 respectively. These are teacher-assisted diagnostics. They show that many student-visited states remained recoverable.

## Factorized teacher and latent distillation

The factorized teacher was fitted to original privileged demonstrations for 50,000 optimizer updates per latent size. Its common encoder used allowed hand and task inputs, while its privileged encoder compressed the remaining inputs into 8, 16 or 32 latent values. A teacher-sized motor network combined both streams. The 16-dimensional model qualified and provided frozen latent targets and inherited controller weights for downstream students.

| Privileged controller | Terminal out of 512 | Strict out of 512 | Drops |
|---|---:|---:|---:|
| Original PPO | 495 | 509 | 5 |
| 8-dimensional factor | 460 | 497 | 3 |
| 16-dimensional factor | 473 | 499 | 3 |
| 32-dimensional factor | 469 | 496 | 4 |

| Published latent student at 104.9M | Terminal out of 512 | Strict out of 512 | Drops |
|---|---:|---:|---:|
| Aggregate, latent + action, frozen motor | 1 | 4 | 119 |
| Medium spatial, latent + action, frozen motor | 0 | 5 | 73 |
| Aggregate, latent + action, gradually unfrozen motor | 0 | 7 | 4 |
| Aggregate, latent + action, trainable inherited motor | 0 | 5 | 10 |
| Aggregate, latent + action, trainable random motor | 0 | 7 | 8 |
| Aggregate, latent + action + orientation, frozen motor | 0 | 4 | 143 |
| Aggregate, action only with inherited frozen motor | 0 | 1 | 213 |

Motor adaptation improved retention in these published panels. Terminal precision remained effectively absent. The matched frozen-motor comparisons yielded too few successes to establish a spatial-sensing or latent-supervision benefit for control.

## Decision gates and scope of conclusions

- The 147.5M conventional production comparison did not advance. The full-privileged online control reached **15.6% terminal success**, below the run’s predeclared **70% diagnostic gate**. Earlier offline privileged cloning and the newer factorized teacher establish that high privileged performance is attainable. They do not establish that this online architecture and objective reproduce it.
- The conventional acquisition gate for the matched JEPA study was unmet. Engineering smoke tests of the representation path do not constitute a JEPA performance result.
- Independent seed replications, dense per-angle qualification, exact arbitrary-axis half-turn qualification, and geometry robustness remain open. The mixed development panel cannot establish the target of 95% separately at every world-Y angle.
- Some Isaac Sim jobs failed during startup and were retried. The tables report published physical panels and identify their trial denominators.

[Published results and accounting](../runs/spatial-tactile-online-distillation/results.json) · [Checkpoint-by-checkpoint results](../runs/spatial-tactile-online-distillation/progress.md) · [Submitted jobs](../runs/spatial-tactile-online-distillation/jobs.json) · [Methods and reproducibility](../scripts/spatial_tactile/README.md) · [Reward code](../scripts/precision_stock_ppo/task_math.py)
