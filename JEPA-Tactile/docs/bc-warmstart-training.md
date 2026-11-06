# Behavior-cloning warm start and privileged-critic PPO

The BC actor learns from the 1312 training transitions in `data/pregrasp-can-bc-v1/train.npz`. The 1312 validation transitions come from a different anchor family and receive no gradient updates. Validation imitation loss selects the BC checkpoint, so closed-loop validation is not an untouched test set.

`ResidualJointPolicy` preserves the current force/proprioception input contract (1173 values) and absolute normalized action interface. It adds a proprioceptive identity baseline: `raw_mean = atanh(normalized_actual_joint_positions) + MLP(fixed_scaled_observations)`. This lets BC learn local corrections rather than memorizing absolute arm positions. Bounds and input scales are checkpoint buffers. The actor never receives object geometry/state; the independent critic additionally receives the existing 21 simulator-state values.

`runs/bc-pregrasp-v1/bc.pt` is the BC warm start. Training selected epoch 1020 from a run stopped at epoch 1420 (validation patience 400). Validation imitation loss fell from 0.0269066 to 0.00255286. The critic is still randomly initialized at this stage; BC trains only the actor.

Closed-loop evaluation restores eight pregrasp snapshots per split and runs deterministic actor actions for up to 60 control steps. Lift success requires five successive checks with >=4 cm object displacement, opposing finger forces, and <3.5 cm palm-relative drift. Full task success remains the unchanged environment evaluator. The first evaluation attempt was interrupted after 5/6 episodes by an out-of-range index in Isaac Lab's friction diagnostic unpacking. Reruns disable only that unused diagnostic; policy inputs, aggregated normal contacts, reward and mechanical physics are unchanged. Failed partial reports are preserved. Completed reruns in `runs/bc-pregrasp-v1/evaluation-safe-{train,validation}/results.json` achieved 2/8 lift successes on each split (25%), and 0/8 full task successes on each. These small evaluations do not establish reliable lifting.

PPO fine-tuning is configured for 10000 total steps with a six-hour maximum GPU allocation. It uses only training-family resets, 128-transition rollouts, two critic-only updates, initial actor learning rate 1e-5, critic learning rate 3e-4, PPO clipping 0.1, approximate-KL stopping at 0.03, and BC retention. A first pilot exposed an oversized first actor update with the narrow exploration distribution. At step 640 the actor and exploration parameters were restored from BC while preserving the critic; rejected actor updates are marked in the report. Resumption starts at actor learning rate 1e-7. Each proposed optimizer step now checks approximate KL on the full rollout and rolls back both parameters and optimizer state, halves actor learning rate, and retries if KL exceeds 0.03. CPU validation deliberately induces an excessive update and verifies the accepted policy remains within the bound. Actor and critic gradients are clipped separately. Initial exploration is small to protect precise pregrasps.

The curriculum begins at the exact saved pregrasp. After >=70% lift success over the last 20 training episodes at a difficulty, reset retreat expands through 1, 2.5, 5, 10 and 20 cm, then the original home initialization. Invalid harder resets fall back to the exact pregrasp and are excluded from advancement evidence. A 10000-step pilot may not reach all levels. Held-out evaluation data never enters the optimizer or curriculum gate.

The privileged transport teacher attempts close, a 14 cm palm lift, shelf clearance, carry and lowering to the original goal. It writes demonstrations only when the unchanged full task-success condition is reached. Only training-family sources are permitted. The PPO trainer discovers those successful trajectories between rollouts and adds them to its imitation-retention data; unsuccessful attempts remain diagnostics and never become BC labels. No attachments, external forces or object pose writes occur after reset. Initial Cartesian routes produced no accepted transport trajectories because wrist IK switched branches. Route v4 instead tries a continuous minimum-jerk joint-space carry, bounded to approximately 0.1 radians per control step, while maintaining the original physical success filter. Its accepted trajectories, if any, publish atomically into `data/bc-transport-v2/accepted` for the running trainer to discover.

Relevant commands:

```bash
.venv/bin/python scripts/train_bc_policy.py --output runs/NEW-BC-RUN
sbatch scripts/evaluate_bc_policy.sbatch
sbatch scripts/collect_transport_demonstrations.sbatch
sbatch scripts/finetune_bc_ppo.sbatch
```

The supplied Slurm scripts use named output paths for this experiment; choose new paths for another run. PPO checkpoints use `policy_class=ResidualJointPolicy` and must be loaded through `learning.bc_policy.load_policy`, not the original baseline's plain Policy constructor.

Current submissions (2026-11-03): Slurm `8138898` resumes PPO from `runs/bc-warmstart-ppo-v1/recovered-bc.pt`; Slurm `8138899` attempts two transport trajectories in `data/bc-transport-v4`. PPO targets 10000 total transitions, including the first 640 preserved transitions, followed by eight deterministic validation episodes. The six-hour allocation is a ceiling, not a runtime estimate. Neither a submitted job nor the BC loss demonstrates task completion; inspect the episode and evaluation results.
