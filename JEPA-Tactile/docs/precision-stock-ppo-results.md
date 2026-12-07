# Precision stock Allegro PPO experiment and results

November 26, 2026

A single privileged Allegro policy trained from scratch finished **334/352 (94.9%)** fixed-goal trials within 5° at the 20,000-update checkpoint. It finished **16/16** trials at exactly 180° about world Y. The equal-budget comparison at 10,000 updates was **293/352 (83.2%)** for precision PPO and **54/352 (15.3%)** for the original stock policy. On the final 72-angle sweep, precision PPO finished **1,081/1,152 (93.8%)**, with a worst-angle result of **13/16 (81.3%)**. The experiment improved fixed-goal control substantially and fell short of the 95% terminal-success target at every angle. [Final fixed-goal panel](../runs/precision-stock-production-20261124/eval-fixed-20000/evaluation.json) · [Equal-scale stock baseline](../runs/contact-hierarchy-8551104/evaluation.json) · [Dense sweep](../runs/precision-stock-production-20261124/eval-dense-20000/evaluation.json)

## Training setup

The new task, `Isaac-Repose-Cube-Allegro-Precision-Direct-v0`, subclasses the stock Isaac Lab Allegro task and uses its cube, hand, physics, actuators, joint limits, randomized physical reset and 16-dimensional absolute joint-position control. Each normalized action maps affinely to a joint target and the stock application code clips physical commands to joint limits. A zero action maps to joint midpoints. The policy receives the 124 stock privileged observations, 16 normalized current joint commands and six task-state values: episode mode, remaining time, dwell progress, verified flag, tolerance and required dwell. [Environment](../scripts/precision_stock_ppo/environment.py) · [Resolved environment config](../runs/precision-stock-production-20261124/env.yaml)

Training used Isaac Lab 0.54.2 and RSL-RL 3.1.2, with seed 2501 and one RTX A4000. Physics ran at 120 Hz, with four physics steps per 30 Hz policy decision. Episodes lasted up to 300 decisions. Each of 20,000 updates collected 16 decisions in 8,192 environments, for **2,621,440,000 environment decisions** and **10,485,760,000 per-environment physics steps** in total. The run saved its final checkpoint after about 17 hours 58 minutes of logged training. [Completion record](../runs/precision-stock-production-20261124/segment-20000/complete.json) · [Training log](../logs/precision-stock-8567074.log)

The actor and critic each use ELU layers of width 1024, 512, 256 and 128, with separate observation normalization. PPO uses initial Gaussian action standard deviation 1.0, initial learning rate 0.0005 with an adaptive KL schedule, target KL 0.016, clipping 0.2, discount 0.99, GAE lambda 0.95, entropy coefficient 0.005 and maximum gradient norm 1.0. Each update has five epochs and four minibatches per epoch. Training started with randomly initialized parameters. The finite task deadline and drops cut returns and GAE at the episode boundary, while ordinary rollout boundaries bootstrap from the live observation. [Resolved PPO config](../runs/precision-stock-production-20261124/ppo.yaml) · [Trainer](../scripts/precision_stock_ppo/train.py)

## Goal modes, curriculum and reward

At physical reset, each environment independently draws fixed-goal or successive-goal mode with equal probability. A fixed goal stays active through the deadline and pays its verification bonus once. In successive mode, completing the dwell requirement samples a new target while preserving the hand, cube, velocities, joint commands and episode clock. The dwell counter resets when the cube exits tolerance. When the curriculum changes, partial dwell resets and fixed-goal bonus eligibility is preserved. [Task implementation](../scripts/precision_stock_ppo/environment.py)

| Completed updates before a rollout | Tolerance | Consecutive decisions required |
|---:|---:|---:|
| 0–2,499 | 0.2 rad (11.46°) | 3 |
| 2,500–4,999 | 8° | 10 |
| 5,000–7,499 | 5° | 15 |
| 7,500–19,999 | 5° | 30 (1 second) |

The goal mixture is 50% original stock sampling, 25% Haar-uniform SO(3), 15% relative rotations in [150°, 180°] and 10% relative rotations in [0°, 20°]. One-third of large samples are exactly 180°, with principal and oblique axes represented. One-tenth of small fixed goals are exactly 0°. Relative targets are composed in the world frame with the measured current cube quaternion. Successive goals reject candidates inside the active tolerance plus 0.5°, preserving the sampled category on retries. The full angular range is available from the first update. [Sampling and quaternion code](../scripts/precision_stock_ppo/task_math.py)

With shortest full SO(3) error θ in radians, distance d to the stock nominal in-hand position, stock action vector a and angular velocity ω in rad/s, the reward is:

```text
1 / (θ + 0.1) − 10d − 0.0002‖a‖²
+ 1[θ ≤ active tolerance]
− 0.05 max(0, 1 − θ / radians(20)) ‖ω‖²
+ 250[goal first verified on this decision]
```

The reciprocal rotation reward, position and action penalties, and bonus magnitude come from stock PPO. The main changes are the continuous dwell condition for the bonus, per-step holding reward, near-goal angular-velocity penalty and fixed-goal training mode. Native stock PPO resamples after a single step within about 11.5°. The stock fall criterion remains 0.24 m from the nominal in-hand position. [Reward code](../scripts/precision_stock_ppo/task_math.py) · [Stock implementation and baseline](november-24-reorientation-results.md)

## Evaluation protocol

Fixed-goal tests use deterministic policy actions and freeze the target quaternion at reset. Strict reach requires three consecutive decisions within 5° by the reporting tick. Terminal success requires being within 5° at that tick and surviving to it. The comparable panel uses 22 world-Y goals, 16 trials per goal for the major checkpoints, seed 2502 and a deadline at tick 298 (9.93 s). The 72-angle panel uses −175° through +180° in 5° increments, includes 0°, and uses 16 trials per angle with seed 3502. The additional project condition terminates at 10 cm displacement from the initial cube position. All these trials use the stock cube. The 600-tick tests use a remaining-time observation normalized over 600 ticks and measure a distinct, 20-second test condition. [Evaluator](../scripts/precision_stock_ppo/evaluate.py)

The evaluation presents the final 5° and 30-decision task settings to precision checkpoints, including those trained before the last curriculum stage. The three-decision strict-reach measure is common across checkpoints. The native acquisition diagnostic instead presents successive-goal mode, the original stock sampler and one-step verification at 0.2 rad. It measures how quickly the trained policy cycles through new goals under those settings. [Fixed evaluator](../scripts/precision_stock_ppo/evaluate.py) · [Native final evaluation](../runs/precision-stock-production-20261124/eval-native-20000/evaluation.json)

## Fixed-goal scaling

All rows below use 352 trials at the 298-tick cutoff. Rotation acquisition improved first, and terminal retention continued improving through the final checkpoint. The checkpoint at 7,500 updates is the result after the 15-decision dwell stage. Training with the one-second dwell begins immediately after it. [Learning curves](../runs/precision-stock-production-20261124/learning-curves.png) · [Milestone diagnostics](../runs/precision-stock-production-20261124/milestone-monitor.json) · [Per-angle results](../runs/precision-stock-production-20261124/milestone-per-angle.csv)

| Completed updates | Decisions | Strict reach | Terminal success | Exact 180° terminal |
|---:|---:|---:|---:|---:|
| 5,000 | 655,360,000 | 197/352 (56.0%) | 93/352 (26.4%) | 8/16 |
| 7,500 | 983,040,000 | 236/352 (67.0%) | 174/352 (49.4%) | 7/16 |
| 10,000 | 1,310,720,000 | 322/352 (91.5%) | 293/352 (83.2%) | 15/16 |
| 12,500 | 1,638,400,000 | 332/352 (94.3%) | 306/352 (86.9%) | 15/16 |
| 15,000 | 1,966,080,000 | 334/352 (94.9%) | 312/352 (88.6%) | 12/16 |
| 17,500 | 2,293,760,000 | 340/352 (96.6%) | 324/352 (92.0%) | 16/16 |
| 20,000 | 2,621,440,000 | 349/352 (99.1%) | 334/352 (94.9%) | 16/16 |

At equal training scale, the original stock policy achieved **271/352 strict reaches**, **54/352 terminal successes** and **2/16 terminal successes at 180°**. At 20,000 updates, precision PPO’s four lowest-scoring goals were −160°, +30°, +135° and +175°, each at **14/16 (87.5%)**. Eight of the 22 goals met the 95% target, which requires 16/16 at this sample count. [Original stock evaluation](../runs/contact-hierarchy-8551104/evaluation.json) · [Final precision evaluation](../runs/precision-stock-production-20261124/eval-fixed-20000/evaluation.json)

On the fixed panel, conditional terminal success among strict reaches rose from **47.2% to 95.7%** between 5,000 and 20,000 updates. Mean longest continuous dwell rose from **1.41 s to 7.28 s**. Median final error fell from **8.58° to 2.35°** and the final 90th percentile was **4.22°**. Drops before and after first entering tolerance went from **63 and 5** to **1 and 2**, respectively. Mean angular speed at first entry moved from **2.81 to 3.33 rad/s**, so the gain in terminal retention occurred alongside a higher measured entry speed. [Per-episode diagnostics](../runs/precision-stock-production-20261124/milestone-monitor.json)

## Final dense and arbitrary-axis tests

| 20,000-update protocol | Strict reach | Terminal success | Worst angle | Angles at or above 95% |
|---|---:|---:|---:|---:|
| Dense world Y, tick 298, stock criterion | 1,135/1,152 | 1,081/1,152 (93.8%) | 13/16 | 25/72 |
| Dense world Y, tick 600, stock criterion | 1,137/1,152 | 1,094/1,152 (95.0% rounded) | 13/16 | 31/72 |
| Dense world Y, tick 298, 10 cm criterion | 1,139/1,152 | 1,085/1,152 (94.2%) | 12/16 | 31/72 |
| Dense world Y, tick 600, 10 cm criterion | 1,128/1,152 | 1,096/1,152 (95.1%) | 13/16 | 32/72 |
| Random-axis and Haar goals, tick 298 | 186/192 | 179/192 (93.2%) | — | — |
| Random-axis and Haar goals, tick 600 | 191/192 | 187/192 (97.4%) | — | — |

The stock-criterion 298-tick dense panel had four worst-angle ties at **+25°, +40°, +120° and +130°**. It finished **15/16** trials at +180°. At tick 298, arbitrary-axis goals finished **59/64**, exact 180° about random axes **62/64**, and Haar-uniform targets **58/64**. Their respective 600-tick results were **64/64, 60/64 and 63/64**. The independent benchmark runs sample physical trajectories separately, so the horizon and drop-criterion comparisons are aggregate comparisons across runs. [Dense results](../runs/precision-stock-production-20261124/eval-dense-20000/evaluation.json) · [Extended dense results](../runs/precision-stock-production-20261124/eval-dense-20s-20000/evaluation.json) · [Project condition](../runs/precision-stock-production-20261124/eval-dense-project-20000/evaluation.json) · [Extended project condition](../runs/precision-stock-production-20261124/eval-dense-project-20s-20000/evaluation.json) · [SO(3) panel](../runs/precision-stock-production-20261124/eval-so3-20000/evaluation.json) · [Extended SO(3) panel](../runs/precision-stock-production-20261124/eval-so3-20s-20000/evaluation.json)

## Successive goals and training diagnostics

Native throughput fell from **4.16 verified goals per episode at 5,000 updates** to **0.92 at 20,000**. The final native panel had a median of one goal and a maximum of four over 352 episodes. The original stock baseline averaged **14.9 goals per episode** under its native task. Over the last 250 precision training updates, completed fixed-mode episodes had **78.8% terminal accuracy and 4.9% drops**. Successive-mode episodes averaged **1.91 verified goals**, with **12.2% drops** and **34.1%** terminal accuracy against the goal active at the deadline. Successive mode can change the target late in the episode, and the training goal mixture differs from the fixed evaluation panel. The 50/50 reset sampling probability is recorded. The production logs lack actual per-decision mode occupancy. [Native precision evaluation](../runs/precision-stock-production-20261124/eval-native-20000/evaluation.json) · [Native stock evaluation](../runs/contact-hierarchy-8551123/native.json) · [Training diagnostics](../runs/precision-stock-production-20261124/milestone-monitor.json)

Mean per-decision reward components over those final 250 updates were **+4.759** rotation, **−0.454** position, **−1.492** action, **+0.522** hold, **−0.171** angular velocity and **+1.242** verified bonus. The runs used a single training seed per formulation and changed goal sampling, observations, rewards and episode structure together. They establish the performance of the combined formulation. Individual component effects, per-angle qualification and transfer to the asymmetric cuboid remain open. [Training diagnostics](../runs/precision-stock-production-20261124/milestone-monitor.json)

## Reproduction

The [submission manifest](../runs/precision-stock-production-20261124/submission.json) contains the exact Slurm command and job IDs. The [implementation guide](../scripts/precision_stock_ppo/README.md) gives the training, checkpoint resume, and evaluation commands. The launch gates included five unit tests, a 32-environment physical audit, a 256-environment PPO run through all four accelerated curriculum stages, a checkpoint resume and evaluation check, and an 8,192-environment throughput run. The [final checkpoint](../runs/precision-stock-production-20261124/segment-20000/checkpoints/update-20000.pt) contains the trained policy, normalizers and optimizer state.
