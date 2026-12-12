# MPC-scaffolded reorientation expert

The selected [10 Hz policy checkpoint](../runs/mpc-scaffold-8485587/policy.pt) achieved **81/132 successes (61.4%)** in the training job's final policy-only test and **92/132 (69.7%)** in a fresh simulator replay. Both evaluations used the same 11 held-out grasps, with zero drops. Both missed the run target of 90% success on each goal.

| Command | Training job test | Fresh process test |
|---|---:|---:|
| +15° | 22/33 | 26/33 |
| −15° | 26/33 | 26/33 |
| +30° | 16/33 | 21/33 |
| −30° | 17/33 | 19/33 |
| Mean final error | 12.10° | 10.83° |
| Median final error | 3.16° | 3.20° |

The stand-alone 200-episode validation comparison selected the 10 Hz policy (154 successes, weakest goal 27/50) over the 6 Hz policy (136 successes, weakest goal 24/50). The selected checkpoint was saved at iteration 175 of job 8485587. That job completed all 900 online batches. Test episodes were evaluated after freezing the checkpoint and excluded from selection. Actor SHA-256 is `9eaea96bed72f86e7af9eba6bb10437cf580dc8ec5259014004a9cd43d42f27e`. Both test counts were independently reconstructed from the saved trajectories. [Training-job test](../runs/mpc-scaffold-8485587/evaluation.json) · [Fresh test](../runs/mpc-scaffold-8485859/evaluation.json) · [Matched validation](../runs/mpc-scaffold-8485643/evaluation.json)

## Run the job

From the JEPA-Tactile project root, submit `sbatch scripts/train_mpc_scaffold.sbatch`. The job uses one RTX A5000, the project's Isaac Sim container, the stable-grasp bank, and the existing train/validation/test grasp split. Outputs appear in `runs/mpc-scaffold-<job-id>/`.

Use `sbatch scripts/train_mpc_scaffold.sbatch --expanded` for the longer training job. It samples 4,096 candidate grasps using the project's original physical bootstrap with a fresh seed, adds stable candidates to training, and supplies the actor with local object position and four fingertip-group force resultants. It retains the original evaluation bank. A skip connection carries the previous joint command into the actor mean. The expanded schedule uses 192 hands, 32 candidates per MPC refinement, an 18,000-decision handoff, and up to 1,200 online collection batches.

The task uses the four-goal benchmark configuration with a 0.30-radian synergy scale. The controller commands four absolute joint-position synergies. The default decision interval is five control steps. A three-step interval gives 10 Hz control, with two steps for the final command to preserve the 50-step horizon. The cuboid must finish 50 uninterrupted 30-Hz steps within 5° full quaternion error of a requested +15°, −15°, +30° or −30° world-Y rotation. An excursion of 0.10 m from the initial object center at any control step counts as a drop.

The simulation expert receives the goal orientation error, achieved rotation, initial orientation, object displacement and velocity, finger proprioception, previous command and elapsed time. It requires simulator pose or equivalent tracking. The project’s tactile-only students use a different observation interface.

## Training

A separate Isaac Lab process receives snapshots from the live training hand. A cross-entropy planner searches sequences of up to two five-step commands, with 48 candidates and three refinements by default. Only its first command executes on the live hand. Each new decision starts from a fresh measurement. Neither the planner’s speculative transitions nor reset jumps enter replay.

Initial training-grasp MPC trajectories supply return-weighted pre-tanh behavior cloning and recorded-next-action Soft-SARSA. The actor starts online training with a 0.3 Gaussian standard deviation. Online SAC uses ten critics, two random target critics, entropy temperature tuning and a 30% demonstration replay fraction. Controller selection applies to four-decision chunks independently per hand. The MPC selection probability decays from 0.5 to zero over 6,000 collected decisions. A drop ends that lane’s replay trajectory. These are simulation-scale budgets and a reward for this project's terminal pose criterion. [Küçüktabak et al.](https://arxiv.org/html/2609.14878v2) [Authors’ implementation details](https://real-world-rl-with-mpc.github.io/)

## Executed 10 Hz follow-up

The 10 Hz run initialized the actor from iteration 475 of the expanded job. It collected five new batches of MPC episodes at the new rate, repeated weighted cloning and Soft-SARSA pretraining, and warmed up the online actor learning rate over 12,000 gradient updates. It sampled the two large-angle commands twice as often in training and jittered half the commanded magnitudes by a uniform offset between −6° and +9°. Evaluation always uses the four exact benchmark commands.

To reproduce with the saved training-only bank and validation-selected initialization, submit from the project root.

```bash
sbatch scripts/train_mpc_scaffold.sbatch --rich --hold 3 --vary-goals \
  --extra-grasps runs/mpc-scaffold-grasps-8485189/stable-grasps.pt \
  --initialize runs/mpc-scaffold-8485189/ten-hz-initialization.pt \
  --envs 192 --planner-width 32 --population 32 --demo-batches 5 \
  --bc 500 --sarsa 4000 --warmup 12000 --anneal 30000 \
  --online-batches 900 --updates 160 --eval-interval 25
```

## Checkpoints and evaluation

`pretrained.pt` captures the cloned actor. Online validation selects `policy.pt` by worst-goal success rate, breaking ties with pooled success and then lower final error. `latest.pt` records the last evaluated online checkpoint. The trainer uses 90% success on each validation goal as its early-stop target after guidance reaches zero. It always reports the measured test performance of the selected online actor, including failures.

The final evaluation uses 11 held-out grasp IDs, four goals and three physical repeats per grasp/goal pair. `evaluation.json` includes every episode and the evaluated checkpoint’s SHA-256. Repeats within one grasp are correlated. The objective, joint synergies and pose-tracking interface differ from the authors’ hardware experiment.

To replay a checkpoint independently, run the following from the project root with the checkpoint path from the training run.

```bash
sbatch scripts/train_mpc_scaffold.sbatch --evaluate runs/mpc-scaffold-8485587/policy.pt
```

To use the actor in a running `ReorientationEnv`, load it with `load_expert` from `jepa_tactile.reorientation.mpc_scaffold`. Instantiate the environment with the returned physics configuration. Save the initial local object state immediately after reset, construct the world-Y target with `goal_quaternion` from `tactile_ppo` (goal vector in units of 30°), and initialize the previous four-dimensional command to zero. At each step in `range(0, 50, actor.hold)`, pass `observation(env, initial, target, previous, step, rich=actor.rich)` to the actor under `torch.no_grad()`. Hold the returned command across the next `min(actor.hold, 50-step)` calls to `env.step`. Standalone evaluations also save `rollouts.npz` with the goal, initial state, all 50 measured states, and the issued commands.

Verify a saved physical replay with `.venv/bin/python scripts/audit_mpc_scaffold.py <evaluation-directory> <checkpoint>`. The audit reconstructs each goal from the reset quaternion, checks every step for displacement drops, independently scores final quaternion error, and matches each reported outcome to the checkpoint hash.

## Joint-level controller with online MPC

The broader-search controller in job 8487774 passed **132/132** benchmark trials, with **33/33** at each of +15°, −15°, +30°, and −30°. An independent quaternion audit found zero drops, a mean final orientation error of 0.42°, and a maximum of 2.89°. The benchmark uses three trials per reset grasp and angle across the original 11 test grasp IDs. Those grasps were excluded from actor training. The benchmark was reused during controller development to diagnose misses in earlier configurations. [Per-trial results](../runs/mpc-scaffold-8487774/evaluation.json) · [Physical trajectories](../runs/mpc-scaffold-8487774/rollouts.npz) · [Run settings](../runs/mpc-scaffold-8487774/settings.json)

| Configuration | Slurm job | Successes | Drops | Mean final error |
|---|---:|---:|---:|---:|
| Broader search, A5000 | 8487774 | 132/132 | 0 | 0.42° |
| 80 candidates, 2080 Ti | 8487685 | 132/132 | 0 | 0.54° |
| 80 candidates, fresh 2080 Ti process, same seed | 8487788 | 132/132 | 0 | 0.54° |
| 80 candidates, A4000, different seed | 8487689 | 131/132 | 0 | 0.59° |
| 80 candidates, A5000, original seed | 8487773 | 131/132 | 0 | 0.71° |

The controller uses the 10 Hz actor checkpoint as an action proposal and refines it with MPC during execution at 15 Hz. It retains the four position synergies and adds 12 orthogonal directions, so it can independently vary all 16 joints within their position limits. It searches a longer opening maneuver, carries forward the previous plan, fits local joint-to-object rotation responses for precision corrections, and reranks finalists across physics replicas with a settling check. A separate simulator predicts commands from the observed state. The scored hand receives joint target commands for its entire 50-step trajectory.

Run the benchmark from the project root. This reproduces the broader-search settings used on the A5000.

```bash
sbatch --gres=gpu:rtxa5000:1 --time=00:45:00 scripts/train_mpc_scaffold.sbatch \
  --planner-only --eval-split test --rich --hold 2 \
  --joint-residual-scale .70 --synergy-scale .48 \
  --robust-planner --adaptive-planner --local-fit --settling-steps 8 \
  --opening-horizon 10 --correlated-commands \
  --initialize runs/mpc-scaffold-8485587/policy.pt \
  --envs 80 --planner-width 12 --population 128 --planner-iterations 6 \
  --planner-horizon 5 --repeats 3 --seed 2317
```

To audit a replay and its proposal checkpoint, run the following.

```bash
.venv/bin/python scripts/audit_mpc_scaffold.py runs/mpc-scaffold-8487774 \
  --proposal runs/mpc-scaffold-8485587/policy.pt
```

## Y-axis sweep through 180°

The sweep used the frozen broader-search controller and the same simulator resets, 50-step episode, 5° final quaternion error cutoff, and displacement drop rule. Each angle had 33 trials across 11 grasp IDs. Both signs specify a final pose. The 180° pose was evaluated once per trial because either sign specifies the same orientation. The actor-only column uses the expanded joint-level SAC checkpoint from job 8487623.

| Y-axis target | MPC successes | MPC drops | MPC median final error | Actor-only successes |
|---|---:|---:|---:|---:|
| +45° | 32/33 | 0 | 0.74° | 22/33 |
| -45° | 33/33 | 0 | 0.36° | 18/33 |
| +60° | 31/33 | 0 | 0.54° | 12/33 |
| -60° | 33/33 | 0 | 0.54° | 7/33 |
| +90° | 33/33 | 0 | 0.59° | 0/33 |
| -90° | 33/33 | 0 | 0.48° | 0/33 |
| +120° | 27/33 | 0 | 1.80° | 0/33 |
| -120° | 33/33 | 0 | 0.35° | 0/33 |
| +150° | 21/33 | 2 | 3.25° | 0/33 |
| -150° | 29/33 | 0 | 1.05° | 0/33 |
| 180° | 15/33 | 9 | 5.23° | 0/33 |

Jobs 8489224, 8489226, and 8489225 evaluated the MPC controller on A5000 GPUs. Reproduce any group by appending the matching signed values to the documented command with `--eval-angles`. The actor-only run also evaluated the original four targets, passing 33/33 on each ±15° angle and 30/33 on each ±30° angle.

[±45° and ±60°](../runs/mpc-scaffold-8489224/evaluation.json) · [±90° and ±120°](../runs/mpc-scaffold-8489226/evaluation.json) · [±150° and 180°](../runs/mpc-scaffold-8489225/evaluation.json) · [Actor-only sweep](../runs/mpc-scaffold-8489227/evaluation.json)
