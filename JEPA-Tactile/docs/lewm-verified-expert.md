# LeWM MPC with replay-verified scripted demonstrations

The collection campaign targets 3,000 successful trajectories on the native in-hand rotation task. The script draws signed principal-axis and arbitrary-axis goals from 8° through 180°. Privileged search evaluates 24 candidate commands at each decision using angular error, retention, displacement and endpoint stability. During search, the collector periodically rebuilds the executed prefix from the initial grasp to account for simulator solver caches. The selected command sequences are replayed from the original training grasp with an uninterrupted sequence of physics steps. A trajectory enters the dataset only if that replay ends within 5° of the requested target and never crosses the 10 cm drop radius.

Training shards contain synchronized RGB, 16 three-axis tactile forces, commands, retention labels, poses, grasp IDs, requested rotations and replay errors. The final manifest records counts by angle band. Verified trajectories come from the training grasp split. Their coverage reflects which scripted commands succeed in replay. The collector publishes each shard and its manifest atomically.

Slurm job 8466527 starts vision-plus-tactile LeWM MPC retraining from the same pretraining checkpoint as the original matched campaign. It updates the model on incoming verified shards, then runs the eight-stage, 80,000-update schedule after all 3,000 trajectories have been loaded. The previous exploration-only data provide coverage of ordinary actions and drops. Verified trajectories provide the expert training samples and the CEM proposal library. The existing 24-decision task and validation and held-out panels apply. After the final stage the selected checkpoint is evaluated on 952 held-out episodes.

| Job | Output under `runs/lewm-verified-expert-v1/` |
| --- | --- |
| 8466556, 8466557, 8466527.2 and finishing workers below | `replay/worker-0/`, `replay/worker-1/`, `replay/worker-2/` |
| 8466560 | `replay/manifest.json` |
| 8466527 | `train/experts.jsonl`, `train/expert-training.jsonl`, checkpoints and evaluation results |

The first allocation, 8466523, published 23 verified trajectories. It was stopped after the continuation was queued. Job 8466535 keeps the published shards and uses prefix replay during search.

Allocation 8466534 stopped on an uninitialized prefix-drop flag. Allocation 8466535 resumes the same verified manifest with the fix.

The corrected single collector published 27 additional trajectories, bringing the starting set to 50. The three workers are assigned 984, 983 and 983 new trajectories with independent seeds. The CPU publisher appends only atomically published worker shards and enforces the combined 3,000 count. The third worker began collecting on spare capacity in the LeWM allocation as Slurm step `8466527.2`. The step handed off its final shard with 263 verified trajectories and saved its RNG state. The remaining 720 of that worker’s quota were divided among `part-a` (240, job 8468247), `part-b` (220, job 8468248), and `part-c` (260, step 8466527.4). The first two reuse slots released by workers 1 and 0. The third shares the existing LeWM allocation. Step 8466560.0 holds the original worker’s cross-node lock and appends the three streams to its manifest. The top-level publisher keeps the original 3,000-trajectory target. The pending single-worker replacement 8466558 was superseded before starting.

Job 8466567 can resume manifest publication if job 8466560 reaches its time limit. If the original retraining allocation ends before writing the final evaluation, job 8466569 starts the full-data schedule from the most recent saved model and optimizer in `train-recovery/`.
