# Six-hour parallel privileged-critic PPO

This is one fresh grasp policy trained with the staged reward, current tactile/proprioceptive actor inputs, and the existing privileged critic. Two simulator processes collect independent experience on two assigned GPUs in coordinated one-GPU Slurm array tasks (nodes may differ). Rank zero performs the small PPO update on the pooled rollout and broadcasts parameters through Gloo communication over the cluster network. This is synchronous distributed experience collection with a shared learner; it does not duplicate optimization on both GPUs.

Two GPUs fit the available account allowance while an unrelated one-GPU job remains untouched. The launcher supports up to three workers if future allocations permit. Each worker is restricted to its assigned CUDA device before importing Isaac or Torch. Each Slurm task receives four CPUs and 24 GiB; Kit uses two CPU threads and Torch uses one. The default queue permits only one GPU per job, so one multi-GPU allocation is not used.

Training starts from random weights (seed 42), with disjoint reset sequences and action-sampling RNGs per worker. Each cycle pools 128 transitions per worker, uses the existing four PPO passes, 64-sample minibatches and existing optimizer/hyperparameters. Independent worker rollout boundaries cut GAE recurrence while bootstrapping their final observation; physical terminations do not bootstrap. Partial final rollouts are supported, including unequal lengths.

The Slurm allocation lasts six hours. A separate eight-step-per-worker simulator/communication smoke test precedes the fresh full run. The full run uses the remainder of the allocation, reserving 90 seconds for the final update/checkpoint and shutdown. Its step count is not fixed: `steps` counts total environment transitions across all workers. No evaluation or rendering consumes the training budget.

Artifacts under `runs/ppo-grasp-privileged-staged-parallel-6h-JOBID/`:

- `policy.pt`: atomically replaced after each update, including optimizer, total steps and environment config; compatible with existing evaluation tools. This is not an exact simulator/RNG resume checkpoint.
- `config.json`: reward/environment, source hashes, worker and optimizer settings.
- `status.json`: latest update, throughput and total steps; completion status at time limit.
- `updates.jsonl`: updates and per-term reward totals.
- `episodes.jsonl`: completed training episodes with worker IDs and seeds.
- `worker-0.log`, `worker-1.log`: per-worker simulator output.
- `results.json`: final training report, not held-out evaluation performance.

The parent directory has `smoke/` and `train/` subdirectories; all full-run artifacts listed above live under `train/`. `smoke/` contains only the preliminary validation run. Each rank publishes its time limit, and the common deadline uses the earliest limit. CPU validation: `.venv/bin/python scripts/validate_parallel_ppo.py`.
