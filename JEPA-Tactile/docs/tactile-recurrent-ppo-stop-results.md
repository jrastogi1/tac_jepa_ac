# Direct recurrent tactile PPO for Allegro cube reorientation

R3 training stopped on November 27, 2026, at **14,612 of 20,000 logged updates** and **1,915,224,064 environment decisions** (73.06% of budget). Slurm confirmed cancellation of job 8596380. The latest saved checkpoint is update **14,500**, at **1,900,544,000 decisions**. Across the published independent rollouts, R3 recorded zero terminal successes, with increasingly frequent drops in the later checkpoint panels.

## Experimental setup

R3 trained from scratch with seed 5501 on the stock Allegro hand and cube in Isaac Sim. Training used 8,192 parallel environments, 16 policy decisions per rollout and four physics steps per decision. The planned budget was 2,621,440,000 decisions. The second Slurm segment restored the policy and optimizer at update 10,000 and restarted the simulator and recurrent state.

The actor received 124 features, including hand joint state, previous clipped actions, commanded targets, 16 three-axis link contact-force readings, reset orientation calibration, and goal and task settings. It used two 256-unit ELU embedding layers, a 256-unit GRU and a 256/128-unit Gaussian action head. Actions used the stock absolute joint-position mapping. The separate feedforward critic received 146 privileged features and used 1024/512/256/128-unit hidden layers. R0, R1 and R2 finished their 100M-decision diagnostic budgets with feedforward proprioception, feedforward tactile plus proprioception, and recurrent proprioception, respectively.

Training sampled fixed-goal and successive-goal episodes with equal probability at reset. The reward included rotation, position, action, hold, angular-velocity and verified-goal terms. The tolerance and dwell curriculum began at 0.2 rad and three decisions, switched to 8° and ten decisions at update 2,500, to 5° and 15 decisions at update 5,000, and to 5° and 30 decisions at update 7,500.

## Independent checkpoint results

The published panels used deterministic actions, mixed fixed-goal rotations and a 600-decision horizon at 30 decisions per second. Terminal success required retaining the cube and being within 5° at the endpoint. Strict reach required three consecutive decisions within 5° at any point. Drop detection included both the stock rule and a 10 cm excursion limit.

| Checkpoint | Decisions | Published trials | Terminal success | Strict reach | Drops |
|---|---:|---:|---:|---:|---:|
| 763 | 100,007,936 | 128 of 512 | 0 | 0 | 2 (1.6%) |
| 7,630 | 1,000,079,360 | 256 of 512 | 0 | 4 | 165 (64.5%) |
| 11,445 | 1,500,119,040 | 256 of 256 | 0 | 0 | 212 (82.8%) |

The 1B checkpoint briefly acquired four targets. None of those trials finished within 5°. The 1.5B checkpoint had no strict reaches and dropped the cube in more than four out of five trials. The last saved checkpoint at 1.90B decisions has no published independent panel. This is a single training seed. A JSON serialization bug prevented earlier evaluation jobs from publishing results. The writer was repaired, and the table counts only published shards.

## Related diagnostic results

- The privileged teacher achieved 486/512 terminal successes through the original action path and 486/512 with clipping. The physical-target round trip achieved 493/512.
- With complete privileged observations, the teacher-sized raw-action behavior clone achieved 236/256 terminal successes and 251/256 strict reaches. The bounded teacher-sized clone achieved 104/128 terminal successes in its published shard. The smaller bounded clone achieved 43/128 in its published shard.
- The raw persistent GRU reached 61.59° mean offline orientation error, compared with 102.80° for holding the reset orientation constant. The best observed history-JEPA result was 59.44°, while the random frozen encoder reached 60.69°. These are offline tracking results from the available runs.
- In the estimated-state substitution study, the teacher with oracle inputs succeeded in 247/256 trials. Replacing only orientation with the raw GRU estimate yielded 0/128 terminal successes in the published shard. Replacing only velocities yielded 119/128. The full estimated-state controller panel had no published score at the stop.

The completed evidence shows that a privileged clone can reproduce much of the teacher's behavior, while this direct recurrent tactile PPO configuration failed to produce reliable acquisition or terminal accuracy. The available substitution results identify orientation error as a strong candidate for the estimated-state controller's bottleneck.

[Run configuration](../runs/tactile-control-diagnostics-20261127/direct/R3-production-20000/manifest.json) · [Training log](../runs/tactile-control-diagnostics-20261127/direct/R3-production-20000/training.jsonl) · [Rollout and offline results](../runs/tactile-control-diagnostics-20261127/progress.md) · [Implementation](../scripts/direct_tactile_ppo/train.py)
