# Tactile LeWM for in-hand reorientation

This experiment uses Jai's pinned native TacSL Isaac Gym runtime, the existing fixed-wrist Allegro hand, and the native grasp split of 59 training, 12 validation and 14 test grasps. All new run artifacts live under `runs/lewm-autoresearch-v1`. The four historical world-Y commands remain part of evaluation.

## World model

A single tactile token encodes 16 three-component contact-force vectors at one control tick. The encoder uses signed-log forces standardized with training statistics. A causal, three-block transformer with action-conditioned AdaLN-Zero predicts the next 64-dimensional embedding from up to three frames and their executed actions. Gradients flow through predictions and targets. The loss is next-embedding MSE plus 0.09 times SIGReg with 1,024 random unit projections, 17 quadrature points, and a separate batch statistic at each time position. The tactile MLP, predictor width and data are project adaptations. [Official LeWM implementation](https://github.com/lucas-maes/le-wm)

The first baseline uses 24,000 AdamW updates on the existing 20,000 native training transitions at action scale 0.15. The long baseline starts fresh at action scale 0.30. Its collector generates 819,200 training and 64,000 validation transitions from 50-tick episodes with different command magnitudes and hold times. Pretraining runs for 240,000 updates of 128 windows. Training reads tactile frames and commands. Validation selects the lowest combined objective on a fixed set of 1,024 windows and also reports persistence MSE, action-shuffled MSE and latent standard deviation.

## Controllers

| Controller | Inputs used to choose an action | Training or planning |
| --- | --- | --- |
| Zero command | None | Measures passive drift and accidental success |
| LeWM CEM | Tactile history, previous command, requested rotation | Retrieve a target force embedding from retained training trajectories using requested rotation and initial tactile similarity. Optimize a five-tick command using two CEM rounds with 24 candidates and latent terminal distance. |
| Pose teacher | Simulator object-to-target rotation error, requested goal, previous command, time remaining | PPO. The critic also sees hand joints, velocities and object motion. |
| Pose and joints teacher | Pose teacher inputs plus measured hand joint positions | Same PPO critic, reward, budget and curriculum |
| LeWM students | Measured tactile embedding, predicted tactile embedding from past commands, requested goal, previous command and time remaining | Freeze each validation-selected teacher and the validation-selected LeWM. Train a GRU action head using behavior cloning on teacher rollouts or DAgger on mixed teacher/student rollouts. Both sample bounded replay of complete training episodes. |

The simulator supplies relative-rotation labels to build the CEM goal library offline. Live CEM and students have no object-pose input. Pilot CEM limits proposals to the pilot world model's observed action range. The long baseline covers the full command range. The controller logs the angular mismatch between the requested rotation and the retrieved example. Goal coverage in collected data is an empirical diagnostic of exploration and can underestimate physical reachability.

The two production teachers each receive 500 PPO iterations with 64 environments. Each of four students receives 250 iterations with 64 environments. DAgger decreases teacher intervention from 100% to 5%. Behavior cloning always executes the teacher during collection. Both use the same student initialization seed and supervised optimizer budget. Teacher PPO and student fitting use only training grasps. Selection uses the mean success across validation goal groups with mean angular error as the tie-break.

## Physical evaluation

Every grasp receives 61 relative rotations in the world frame. These cover signed X, Y and Z goals at 15°, 30°, 60°, 90°, 120°, 150° and 180° with antipodal duplicates removed, two oblique axes per angle, and eight Haar-uniform SO(3) draws. Oblique and Haar directions use different fixed seeds on validation and test. The four legacy Y goals can be inspected separately. Training includes continuously sampled axes and angles.

Success requires final quaternion error at most 5° after 50 control steps and no displacement of 10 cm or more at any control step. A command lasts five steps. The validation panel has 732 episodes and the test panel 854. Each stored episode has its grasp, requested rotation, final error, success and drop flag. The final report includes per-command counts, worst-command success and a bootstrap interval over starting grasps. One training seed and a finite goal panel limit generalization claims.

## Runs

| Stage | Slurm job | Output under `runs/lewm-autoresearch-v1/` |
| --- | --- | --- |
| Initial tactile baseline | 8462239 | `base/` |
| Eight-iteration teacher and student pilots, zero control and CEM | 8462278 | `pilot/` |
| Full-range data collection and long LeWM baseline | 8462282 | `full/replay/`, `full/base/` |
| Two full PPO teachers | 8462286 | `full/pose/`, `full/pose-joints/` |
| Four full student distillations | 8462292 | `full/{pose,pose-joints}-{bc,dagger}/` |
| Held-out evaluation | 8462308 | `full/heldout-results.json` on completion |
| Hindsight imitation teacher and conditional DAgger | 8462360 | `full/pose-hindsight/`, `full/hindsight-decision.json` |

The jobs run sequentially, each requesting one GPU. Baseline metrics are logged in `metrics.jsonl`. Each controller records `training.jsonl` and `evaluations.jsonl` next to its checkpoints. The training replay audit writes `full/replay/goal-coverage.json`.

## Pilot findings and follow-up

The validation-selected eight-iteration pose teacher and pose-plus-joints teacher each reached 1/732, in both cases on a legacy Y command. All four selected students, CEM and zero action scored 0/732. CEM dropped 14/732 objects. These short pilots establish an end-to-end control measurement. Production teacher and student budgets are substantially larger.

The full-range replay contains 15,439 retained training episodes. Across 59 training grasps and 61 validation goal vectors, 5.50% of grasp–goal pairs had at least one same-grasp training trajectory ending within 5° of the goal. Coverage was 33.05% on legacy Y commands and 0.21% on the eight Haar-uniform draws. This audit uses training rollouts exclusively and does not estimate a policy success rate.

Based on the pilot, a third pose teacher uses hindsight imitation. Retained training episodes supply achieved rotations of at least 8° and five-tick constant-action labels. The teacher receives 1,500 warm-start updates and a 0.25 imitation-loss weight during PPO. Its DAgger student runs only if the new teacher exceeds both original teachers on the predeclared validation selection metric. The selection code reads validation records only. The held-out outcomes are recorded separately.
