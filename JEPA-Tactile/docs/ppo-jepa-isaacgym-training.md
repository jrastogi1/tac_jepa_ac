# Native PPO+JEPA retraining

> Historical setup: the first native port used 20 mm hand contact offsets and 1 mm rest offsets. The source USD authors 2 mm and zero. These were corrected during the [complete native reproduction](gym-equivalent-reproduction.md). Results on this page describe the earlier port; use its recorded commit for exact reproduction. Current scripts use the corrected physics.

Full training job **8361818** was submitted on November 11, 2026, gated on successful GPU preflight job **8361804**. The scheduler launches the full job automatically after that check passes. The preflight passed: one iteration over eight environments completed 400 online transitions, finite PPO/critic/JEPA losses, validation and checkpoint saving, and verified changed actor weights. This does not establish full-run completion.

The existing `autoresearch_train_tactile_ppo.py` training loop was adapted to `GymReorientationEnv` in `scripts/train_gym_reorientation_ppo.py`; its former Isaac Sim startup cannot run under Jai's pinned native runtime. The native trainer preserves the recurrent actor, privileged training critic, reward, generalized advantage estimation, PPO clipping, four optimization epochs, EMA teacher, and residual JEPA objective. Explicit transfers connect the CPU normal-contact reports to GPU learning. The existing strict runtime launcher checks package versions and submodule sources.

The full run uses 128 environments, 1,000 iterations of 50 control steps (6.4 million online transitions), seed 1, action scale 0.3, five-step held actions, initial log standard deviation -1.8, and JEPA weight 0.1. The first 25 iterations use signed 15-degree goals, followed by signed 15/30-degree goals. Validation runs every 25 iterations. The best native validation checkpoint is evaluated on held-out test grasps after training, without selecting on test success.

The actor's recurrent policy/output layers, critic, predictor, and optimizer start fresh. The encoder and its normalization are initialized from the existing pretrained encoder and updated during native PPO+JEPA training. This is a complete fresh online PPO run, **not a rerun of encoder pretraining or data collection**. It reuses the saved initial-grasp bank and train/validation/test split. It omits the old simulator's imitation warm-start and anchor, so old tactile demonstrations do not constrain the new policy. These choices differ from the former anchored policy's training history and must be included in comparisons.

Copied input files and their source hashes are recorded in `runs/gym-ppo-training/inputs/sources.json`. The pretrained encoder hash is `46d00ed8e218a93e6bd02ba6f6fc12195f26816d33b1fca72b6c4d603d0799e6`. No prior PPO policy checkpoint is loaded.

## Outputs and monitoring

For the submitted full job:

- Log: `logs/gym-ppo-jepa-full-8361818.log`.
- Output: `runs/gym-ppo-training/fresh-jepa-seed-1-8361818/`.
- Progress: `history.json`, `latest.pt`, and validation traces, saved every 25 iterations.
- Selection: `best.pt`, chosen solely by native validation success.
- Completion: `completion.json`, written only after all 1,000 iterations; includes a check that actor weights changed.
- Final evaluation: `evaluation/results.json`, `manifest.json`, and `trajectories.npz`.

The manifest records runtime versions, original trainer provenance, input hashes, asset-port details, and reset coordinate checks. The task-port limitations in [the frozen-policy evaluation](ppo-jepa-isaacgym-evaluation.md) still apply. A six-hour Slurm time limit is a resource limit, not a runtime estimate.

```bash
squeue -j 8361804,8361818
tail -f logs/gym-ppo-jepa-full-8361818.log
```

To submit another full run from `JEPA-Tactile` after preparing the same inputs and generated Allegro asset:

```bash
sbatch scripts/train_gym_reorientation_ppo.sbatch
```

Each submission creates an output path containing its unique Slurm job ID. It refuses to overwrite an existing run. Native checkpoints support explicit continuation through `--resume` with a new output directory; old Isaac Lab checkpoints cannot be passed as native continuations.
