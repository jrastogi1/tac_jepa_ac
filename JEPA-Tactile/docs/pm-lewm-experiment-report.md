# PM-LeWM experimental report

## Outcome

PM-LeWM tested whether full-vision training could bootstrap a dexterous manipulation policy that would eventually operate with touch and proprioception. The experiment completed **25,000 offline world-model updates** and **5,242,880 full-vision PPO transitions**. It stopped at the full-vision qualification gate after block 5. The controller retained the cube in **320 of 320 development episodes**, but ended within the 5° goal tolerance in **0 of 320 episodes**. Progressive masking, blind adaptation, and locked final evaluation therefore did not run.

The world model did learn action-dependent latent dynamics. On historical held-out data, its one-step latent prediction MSE was **0.00307** with recorded actions, compared with **0.00861** with shuffled actions and **0.01026** for latent persistence. Its accumulated rotation estimates were still too imprecise for the intended task, with **39.02° mean error** and **7.29%** of estimates within 5°. The results establish that the representation captured some motion information. They leave the sensory-transfer hypothesis unresolved. [Qualification record](/fs/nexus-scratch/shane10j/progressive-masking-lewm/qualification.json) · [Held-out diagnostics](/fs/nexus-scratch/shane10j/progressive-masking-lewm/pretraining/test-diagnostics.json)

## Task and data

The campaign reused the stock Allegro in-hand cube environment and the verified Stage 1 data. The cube collider was 72 mm on a side. Simulation ran at 120 Hz with a 30 Hz control rate, 16 actuator commands, a 600-decision episode horizon, a 10 cm excursion limit, and a 5° terminal tolerance. Development goals included mixed arbitrary-axis rotations, exact half-turns about random axes, Haar-distributed rotations, holds, and small rotations. Rotation error was measured across SO(3), including for exact half-turns.

| Stage 1 partition | Episodes | Use |
|---|---:|---|
| Training | 1,640 | World-model updates, training-only normalization, actor initialization |
| Validation | 200 | A fixed 32-episode subset for checkpoint selection and the full split for final diagnostics |
| Historical held-out | 208 | Descriptive representation and dynamics diagnostics |
| Total | 2,048 | 1,212,386 recorded decisions |

Observations were synchronized before action selection. The input at decision *t* included the command executed at *t−1*. The dynamics predictor used the command at *t* to predict the latent at *t+1*. The dataset was collected with the qualified B2-native update-20,250 PPO checkpoint and included holding, small rotations, broad rotations, half-turns, and scripted exploration. Scripted trajectories were excluded from behavior-cloning labels. The development and locked manipulation banks used separate registered seeds. The locked bank specified 500 resets per world-Y angle in 5° increments from −175° through 180°. [Dataset manifest](/fs/nexus-scratch/shane10j/progressive-masking-lewm/dataset.json) · [Environment manifest](/fs/nexus-scratch/shane10j/progressive-masking-lewm/environment.json) · [Development bank](/fs/nexus-scratch/shane10j/progressive-masking-lewm/development-bank.json) · [Locked bank](/fs/nexus-scratch/shane10j/progressive-masking-lewm/locked-bank.json)

## Implementation

- **Encoder.** A shared CNN encoded the two synchronized 128 × 128 RGB views. An MLP encoded the 576-element F6 tactile vector, and another encoded 16 joint positions, 16 joint velocities, and 16 preceding commands. The encoder fused these with camera availability and mask features. It concatenated each fused observation with the original reset reference, then used a 256-unit GRU and a 128-dimensional latent projection. Recurrent state and the reset reference carried across chunk and rollout boundaries. Masks replaced excluded raw pixels before convolution, and whole-view dropout used learned missing-view embeddings. Blind episodes started with blind reset references and skipped the CNN.
- **World model.** A residual MLP predicted the next latent from eight causal latent–action pairs. The objective combined next-latent MSE, SIGReg with weight 0.2, and supervised physical-state losses. Six heads predicted reset-relative rotation, incremental rotation, palm-relative geometry and position, and world-frame angular and linear velocities. Cube symmetry was applied only to palm-relative geometric orientation. Reset-relative orientation was explicitly identity at reset. Offline gradients flowed through both context and target embeddings. The planned post-gate objective used a frozen full-information target with separate recurrent state.
- **Control and replay.** The native RSL-RL PPO actor and critic consumed the online latent, measured hand state, preceding command, requested six-dimensional rotation, and remaining time. Simulator object state was used by the environment, supervision, and diagnostics. It was excluded from the actor and critic inputs. The actor received 5,000 behavior-cloning updates before its first PPO block. Each PPO block followed 1,000 world-model adaptation updates. The encoder then stayed fixed through PPO and evaluation. Replay persisted complete episodes from eight of the 64 simulator lanes and retained compressed RGB for full-vision adaptation. The five manifests contain 1,208 episodes and 647,324 recorded decisions.
- **Execution.** Training started on one A4000, then resumed at offline update 13,900 on two A4000s on the same node. The GPUs shared encoder episode lanes and PPO optimization minibatches. Both computed validation features while Isaac physics stayed on the primary GPU. Visual convolutions used BF16 and channels-last tensors. Numerical and PPO likelihood checks used full-precision matrix products. Simulator rollouts used 64 environments and 128 decisions per update, giving 128 PPO updates per block and 1,048,576 transitions per block. [Implementation and launcher](../scripts/progressive_masking_lewm/README.md) · [Resolved configuration](/fs/nexus-scratch/shane10j/progressive-masking-lewm/resolved.json) · [Execution topology](/fs/nexus-scratch/shane10j/progressive-masking-lewm/execution-topology.json)

## Pilots and offline results

The 100-update small-data pilot reduced sampled training loss from 41.79 to 0.121. The 1,000-update full multimodal pilot finished with sampled training loss 12.08. The simulator pilots reproduced stored PPO likelihoods, recorded learner replay, and verified that world-model and policy updates left the other component unchanged. A temporary masked pilot exercised the frozen-target path. Its results were used for integration checks. [Numerical checks](/fs/nexus-scratch/shane10j/progressive-masking-lewm/numerical.json) · [Simulator pilot checks](/fs/nexus-scratch/shane10j/progressive-masking-lewm/pilot/online/complete.json)

Production pretraining used 16 episode lanes by 64 decisions, AdamW, a 500-update warmup, and cosine decay from 3e−4 to 3e−5. A fixed 32-episode validation subset was evaluated every 1,000 updates. Its mean accumulated rotation error reached 92.12° at update 1,000, 64.67° at 12,000, and 41.02° at 20,000. Update **24,000** was selected at **35.41°**. The final 25,000-update checkpoint scored **36.57°** on the same subset. The selected checkpoint was then evaluated on both full splits. [Training losses](/fs/nexus-scratch/shane10j/progressive-masking-lewm/figures/offline-losses.png) · [Validation history](/fs/nexus-scratch/shane10j/progressive-masking-lewm/figures/offline-rotation.png)

| Selected checkpoint metric | Full validation | Historical held-out |
|---|---:|---:|
| Accumulated rotation mean | 40.90° | 39.02° |
| Accumulated rotation median | 29.75° | 29.06° |
| Accumulated rotation p90 / p95 | 91.62° / 115.78° | 84.12° / 104.17° |
| Within 5° / 10° / 20° | 10.24% / 23.88% / 37.38% | 7.29% / 22.07% / 39.15% |
| Identity persistence mean rotation error | 71.78° | 70.21° |
| Incremental rotation mean | 0.86° | 0.83° |
| Symmetry-aware geometric orientation mean | 20.89° | 20.35° |
| Palm-relative position RMSE | 3.86 mm | 3.89 mm |
| Angular velocity RMSE | 1.00 rad/s | 0.96 rad/s |
| Linear velocity RMSE | 0.037 m/s | 0.036 m/s |

The incremental mean is dominated by low-motion decisions. On held-out increments below 0.25°, zero-motion persistence averaged 0.025° error and PM-LeWM averaged 0.215°. For increments above 10°, the mean errors were 14.14° and 9.68°, respectively. The held-out latent effective rank was 10.83 out of 128. Open-loop latent MSE rose from 0.00330 at one step to 0.02970 at 32 steps. Decoded accumulated rotation error was already 38.49° at one step and reached 40.05° at 32. This suggests that much of the endpoint error was present in the encoded state before long-horizon rollout. The action-shuffle result measures dependence on actions under the logged data distribution. Matched-state counterfactual dynamics and planner performance were not measured. [Full validation diagnostics](/fs/nexus-scratch/shane10j/progressive-masking-lewm/pretraining/validation-diagnostics.json) · [Historical held-out diagnostics](/fs/nexus-scratch/shane10j/progressive-masking-lewm/pretraining/test-diagnostics.json)

## Manipulation and qualification

Each row uses the same 320-episode development bank, with 64 episodes per goal group. Terminal success required ending the 600-step episode within 5°. The evaluation also recorded strict reach as at least three consecutive decisions within tolerance, retention, final error, and the simulator's 30-decision verification signal.

| Block | Full-vision terminal success | Full-vision strict reach | Full-vision retention | Full-vision median final error | Blind diagnostic terminal success | Blind diagnostic retention |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.00% | 3.13% | 71.88% | 98.11° | 0.31% | 74.38% |
| 2 | 0.31% | 4.38% | 97.50% | 111.98° | 0.00% | 76.88% |
| 3 | 0.00% | 3.75% | 97.19% | 111.78° | 0.00% | 86.56% |
| 4 | 0.00% | 2.50% | 99.69% | 97.13° | 0.00% | 94.06% |
| 5 | 0.00% | 2.19% | 100.00% | 103.72° | 0.00% | 96.56% |

The one full-vision success, in block 2, was a hold. Mixed, half-turn, and Haar groups had zero terminal successes across all five blocks. At block 5 their median terminal errors were 119.6°, 164.8°, and 118.2°, respectively. The final full-vision policy recorded seven strict reaches, zero 30-decision verified reaches, and zero drops. Its Wilson 95% interval for terminal success was 0–1.19%, and its retention interval was 98.81–100%. Blind rows are evaluation-only interventions on the full-vision-trained checkpoints. [Block 5 development evaluation](/fs/nexus-scratch/shane10j/progressive-masking-lewm/block-05/development.json) · [Development success curves](/fs/nexus-scratch/shane10j/progressive-masking-lewm/figures/development-success.png)

| Qualification criterion | Block 5 evidence | Result |
|---|---|---|
| Mixed terminal success ≥80% | 0 of 64 | Fail |
| Exact half-turn terminal success ≥70% | 0 of 64 | Fail |
| Haar terminal success ≥70% | 0 of 64 | Fail |
| Retention ≥90% | 320 of 320 | Pass |
| Useful orientation relative to identity | 33.46° vs 48.97° mean error on sampled learner replay | Pass |
| Action dependence relative to persistence and shuffle | One-step MSE 0.00988 vs 0.03807 persistence and 0.02305 shuffled | Pass |
| Numerical and information-boundary checks | Passed | Pass |

The gate also recorded failures on all five original Stage 1 orientation checks, including the median ≤3°, at least 80% within 5°, and p90 ≤10° criteria. Learner replay had substantial pose-estimation error even under full vision. The recovery in retention and persistently large goal errors show that the controller learned to keep the cube in hand while precise reorientation remained unresolved. This run cannot isolate how much of the control failure came from perception, the behavior-cloning initialization, PPO exploration or optimization, or their interaction. [Qualification record](/fs/nexus-scratch/shane10j/progressive-masking-lewm/qualification.json) · [Block 5 learner-state diagnostics](/fs/nexus-scratch/shane10j/progressive-masking-lewm/block-05/state-dynamics.json)

## Remaining questions and artifact status

Production blocks 6–17 were planned for progressive masking and 18–25 for fully blind adaptation. The full-vision gate prevented both stages. There is no qualified frozen target, selected blind controller, locked per-angle result, or blind deployment export from this run. The masked integration pilot established that the code paths ran. The blind development interventions measured transfer from full-vision checkpoints before adaptation. Neither supplies evidence about whether progressive masking improves control, whether a trained blind actor depends on tactile inputs, or whether it acquires information through deliberate actions. The original 95% per-angle target remains unevaluated.

Slurm job `8725684` completed the five scientific blocks. Its exit was caused by the report generator treating the aggregate `validation-diagnostics.json` file as a numbered validation checkpoint after the qualification and stop records were written. I corrected the plot input filter and regenerated the summary from saved artifacts without restarting training. The logs also record the earlier startup corrections for TF32-sensitive checks and explicit CUDA device selection after simulator startup. [Job log](/fs/nexus-scratch/shane10j/progressive-masking-lewm/slurm-8725684.log) · [Generated run summary](/fs/nexus-scratch/shane10j/progressive-masking-lewm/report.md) · [Run figures and numerical series](/fs/nexus-scratch/shane10j/progressive-masking-lewm/figures) · [Job registry](../runs/progressive-masking-lewm/jobs.tsv)

## Research references

- LeWorldModel provides the action-conditioned latent prediction and SIGReg principles. [Maes et al.](https://arxiv.org/abs/2603.19312)
- Sensory scaffolding and Guided Observability motivate training with richer sensing before withdrawal. [Hu et al.](https://arxiv.org/abs/2405.14853) · [Weigand et al.](https://arxiv.org/abs/2104.10986)
- Masked multimodal manipulation motivates the visual masking diagnostics. PM-LeWM combines these ideas with supervised state estimation and native PPO for this task. [Sferrazza et al.](https://arxiv.org/abs/2311.00924)
