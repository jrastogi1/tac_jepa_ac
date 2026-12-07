# Active Tactile Distillation Stage 1

Both multimodal teachers completed 25,000 optimizer updates on simulated Allegro hand cube reorientation. T0 used direct physical supervision. T1 used the same physical supervision plus RGB and tactile reconstruction. Both selected their 24,000-update checkpoint on validation. On the same 208 held-out episodes, mean accumulated rotation error was **32.46° for T0** and **33.02° for T1**, against **70.21°** for the identity baseline. Neither met the qualification criteria for Stage 2 distillation.

![Final validation curves and held-out median rotation error by decision](../runs/active-tactile-distillation/stage1/stage1-final-results.png)

The open markers identify the validation-selected checkpoints. The right panel uses equally spaced decision labels to show the measured horizons, including each trajectory’s own final recorded decision.

## Simulation and dataset

- The collector ran the stock Allegro hand and textured stock cube in the Isaac Sim 5.1.0 container. Physics ran at 120 Hz and decisions at 30 Hz for up to 600 decisions per episode. The environment manifest records a 72 mm measured collider side and a mass of 0.216 kg. The collector verified a single isotropic collider before enabling the cube's 24 proper rotational symmetries.
- The behavior policy was the B2-native checkpoint at update 20,250. Broad episodes used a mixed goal bank with exact half-turns inserted. The small-rotation regimes used 5–15°, 15–30°, and 30–45° goals. Hold and exploration episodes used a zero-angle goal. In exploration, after decision 45 the collector applied scripted raised-cosine finger perturbations around a latched command, with an adjacent-finger counter-motion and a recovery interval.
- At each decision, the collector aligned two 128 × 128 RGB views with the 576-dimensional F6 tactile vector, 16 joint positions, 16 joint velocities, and the previous 16-dimensional normalized actuator command. It sampled the modalities and physical labels before applying the current command. The two views came from the synchronized USD mesh raster path using the stock cube texture. The camera poses and renderer provenance are in the environment manifest.
- Episode shards are compressed NPZs with lossless uint8 temporal-delta RGB. Alongside the model inputs, the collector saved actions, target and object rotations, simulator pose and velocity labels, and reset, validity, termination, and drop flags. Quaternions are scalar-first. For object world orientation q(t), the accumulated label is q(t) × inverse(q(0)) and the incremental label is q(t) × inverse(q(t−1)). Geometric orientation and position are relative to the palm. Both velocity labels are in world coordinates.
- The 128-episode pilot used seed 610001. Main collection used seed 820001 and three Slurm array workers. The main dataset contains 2,048 episodes and 1,212,386 decisions. The checks verify shard hashes, timing and reset flags, the command lag, finite data, and both quaternion conventions. Split assignment keeps all episodes from one reset seed together and balances collection regimes and half-turns. Input and output normalization statistics come from the training split.

| Regime | Total | Train | Validation | Held-out |
|---|---:|---:|---:|---:|
| Broad | 1,024 | 819 | 101 | 104 |
| Exploration | 512 | 409 | 53 | 50 |
| Hold | 128 | 104 | 11 | 13 |
| 5–15° | 128 | 102 | 13 | 13 |
| 15–30° | 128 | 104 | 8 | 16 |
| 30–45° | 128 | 102 | 14 | 12 |
| **Total** | **2,048** | **1,640** | **200** | **208** |

[Collector](../scripts/active_tactile_stage1/collect.py) · [Dataset checks](../scripts/active_tactile_stage1/data.py) · [Environment manifest](../runs/active-tactile-distillation/stage1/dataset/environment.json) · [Dataset validation](../runs/active-tactile-distillation/stage1/dataset/validation.json)

## Model and training objective

Each RGB view passes through the same four stride-2 CNN blocks with 32, 64, 128 and 128 channels. Each block uses GroupNorm and SiLU. Adaptive 4 × 4 average pooling and a linear projection produce 128 features per view. The tactile MLP has widths 576 → 256 → 128 → 128 and ends in LayerNorm. The joint and previous-command MLP has widths 48 → 128 → 64. The two view embeddings, tactile embedding and proprioceptive embedding concatenate to 448 channels, then project through a linear, LayerNorm and SiLU block to 256. A single 256-wide causal GRU carries history forward. A linear projection produces the shared 128-dimensional latent.

Both teachers use independent 128-wide MLP physical heads. Rotation heads emit six numbers, which are converted to orthonormal rotation matrices by normalizing the first vector, orthogonalizing the second and taking a cross product. The losses are squared chordal matrix distances for rotation and mean squared error against standardized targets for position and velocity. Only geometric orientation minimizes over the 24 cube symmetries. Padding is masked and incremental loss excludes the reset frame. Evaluation converts chordal distance to an angle in degrees.

| Loss | Weight | Teachers |
|---|---:|---|
| Accumulated rotation | 5 | T0, T1 |
| Incremental rotation | 2 | T0, T1 |
| Palm-relative geometric orientation | 1 | T0, T1 |
| Palm-relative position | 1 | T0, T1 |
| World angular velocity | 1 | T0, T1 |
| World linear velocity | 0.5 | T0, T1 |
| RGB reconstruction | 1 | T1 |
| F6 reconstruction | 1 | T1 |

T1 decodes the current latent to both RGB views through a linear seed reshaped to 64 × 8 × 8, four nearest-neighbor upsampling and convolution stages, and a six-channel sigmoid output. RGB reconstruction uses pixel MSE. Its tactile decoder has widths 128 → 256 → 256 → 576. The tactile loss averages contact and quiet taxel MSE with equal weight, using the contact channel to form both masks. Simulator object state provides the supervision. The forward pass receives only RGB, F6, joint position, joint velocity, and previous command. The experiment trains causal teachers with physical supervision and optional reconstruction.

[Architecture and losses](../scripts/active_tactile_stage1/model.py)

## Optimization, checkpointing and GPU handoffs

- The production jobs used seed 78212, 16 global episode lanes, truncated backpropagation through chunks of up to 64 decisions, and 25,000 updates per teacher. The GRU hidden state is carried forward and detached at chunk boundaries. When an episode ends, its lane draws another training episode with replacement and resets its hidden state. The smoke fit ran 750 updates on 16 pilot training episodes and evaluated the first four of those episodes. Its best mean accumulated error was 1.24° from 81.89° at update 1. That check verified fit and checkpoint restore on a small subset.
- The optimizer was AdamW with weight decay 0.0001 and gradient-norm clipping at 1.0. The learning rate warmed to 0.0003 over the first 500 updates, then used cosine decay to 0.00003. Training logged every 25 updates and saved the resumable state every 100. That state contains model and optimizer weights, lane identities and offsets, GRU state, RNG state and best validation score. Validation used complete recurrent histories at update 1 and each 1,000 updates. Mean accumulated rotation error over all validation frames selected the best checkpoint.
- Both original jobs used one RTX A4000. The optimized trainer uses BF16 for the RGB encoder during training, channels-last layout for the visual convolutions, cuDNN for the training GRU, fused AdamW, background episode prefetch and batched transfer of logging scalars. The physical and reconstruction losses and validation run in FP32. T1's image decoder also uses channels-last layout. When loading older checkpoints into fused AdamW, the code converts the momentum tensors to the matching parameter layout.
- T0 changed from job 8713803 to two-GPU job 8716678, resuming from update 11,400. PyTorch DataParallel splits the 16 lanes evenly for encoding. The primary GPU gathers their latents and hidden states and evaluates a single global physical loss. Gradients from the replicas are reduced before one optimizer step.
- T1 changed from job 8713805 to optimized one-GPU job 8716701 at update 9,600, then to three-GPU job 8717540 at update 21,500. On three GPUs the lane shards are 6, 6 and 4. Each replica runs the encoder and all heads, including reconstruction. It returns loss numerators and valid counts. The primary GPU sums them before division, preserving the weighting of masks and the separate contact and quiet denominators across unequal shards. The hidden states return in lane order and the single optimizer still sees a global batch of 16.
- Replacement jobs benchmarked copied checkpoints before the original jobs were stopped. The resumed run used the latest saved state, replaying any updates after that save. The held-out jobs each requested one RTX A4000 and ran in parallel after both teachers finished. They wrote their score files around 1:51 a.m. ET on Dec 4 and finished the probes around 1:59 a.m. ET.

| Matched-checkpoint benchmark | Before | After | Throughput |
|---|---:|---:|---:|
| T0, original 1 GPU to optimized 2 GPUs | 0.528 s/update | 0.243 s/update | 2.17× |
| T1, original to optimized 1 GPU | 0.648 s/update | 0.376 s/update | 1.72× |
| T1, optimized 1 GPU to optimized 3 GPUs | 0.417 s/update | 0.286 s/update | 1.46× |

These are short training benchmarks that exclude validation. The two one-GPU T1 measurements came from different checkpoints and allocations. The T0 result combines the software changes and the added GPU. The three-GPU T1 run retains transfer, gradient-reduction and optimizer costs and has uneven shards.

[Training loop](../scripts/active_tactile_stage1/train.py) · [Slurm workflow](../scripts/active_tactile_stage1/workflow.py) · [Job IDs](../runs/active-tactile-distillation/stage1/jobs.json) · [Benchmark logs](../runs/active-tactile-distillation/stage1/handoff/)

## Validation and held-out results

| Validation metric | T0 | T1 |
|---|---:|---:|
| Mean accumulated error at update 1 | 72.24° | 72.24° |
| Best mean accumulated error, update 24,000 | **32.09°** | **32.58°** |
| Final mean accumulated error, update 25,000 | 33.85° | 32.86° |

The validation identity baseline was 71.78°. Held-out testing used the validation-selected checkpoint for each model and all 208 held-out episodes, with 123,257 recorded decisions. Rotation summaries weight individual valid decisions. The final-horizon statistics use one final decision per episode.

| Held-out metric | T0 | T1 |
|---|---:|---:|
| Mean accumulated rotation error | 32.46° | 33.02° |
| Median accumulated rotation error | 23.97° | 26.12° |
| 90th-percentile accumulated error | 69.84° | 69.51° |
| Within 5° | 8.35% | 7.97% |
| Final median accumulated error | 26.98° | 30.46° |
| Exploratory median accumulated error | 9.87° | 9.59° |
| Broad median accumulated error | 45.77° | 47.50° |
| Half-turn median accumulated error | 49.40° | 46.74° |
| Mean incremental rotation error | 0.795° | 0.784° |
| Median symmetry-aware geometric error | 15.20° | 14.01° |
| Position RMSE | 0.297 cm | 0.275 cm |
| Angular velocity RMSE | 0.937 rad/s | 0.934 rad/s |
| Linear velocity RMSE | 0.0348 m/s | 0.0338 m/s |

The held-out baselines were 70.21° mean accumulated error for identity rotation, 0.829° mean incremental error for zero increment, and 1.613 cm position RMSE for the training mean. T1's RGB reconstruction had MSE 0.01608 and PSNR 17.94 dB. Its tactile RMSE was 0.972 in normalized units, with contact and quiet RMSEs of 2.819 and 0.781.

The distillation gate required accumulated median ≤3°, at least 80% within 5°, accumulated p90 ≤10°, exploratory median ≤5°, and final median ≤5°. Both models missed all five numerical thresholds. T0 had lower mean, median and final median accumulated error. T1 had slightly lower geometric error and position RMSE. The broad and half-turn results show where large errors persisted. The comparison covers one seed and one simulated stock-cube setup, with different GPU schedules during the two fits. The small differences between models do not establish a general effect of reconstruction.

[Held-out T0](../runs/active-tactile-distillation/stage1/T0/evaluation/heldout.json) · [Held-out T1](../runs/active-tactile-distillation/stage1/T1/evaluation/heldout.json) · [Evaluation implementation](../scripts/active_tactile_stage1/evaluate.py)

## Frozen representation probes and exports

The evaluator froze each selected encoder and extracted latents from complete train and test histories. It fit four independent readouts jointly for 5,000 AdamW updates with 1,024 sampled training frames per update, a learning rate of 0.0003, weight decay 0.0001 and norm clipping at 1.0. The probes were a linear accumulated rotation readout, a one-hidden-layer accumulated rotation MLP, an incremental rotation MLP and a position MLP. The hidden layers were 128-wide. The same held-out split was used to score the probes.

| Probe metric | T0 | T1 |
|---|---:|---:|
| Accumulated linear probe mean | 42.41° | 43.10° |
| Accumulated MLP probe mean | 32.85° | 34.49° |
| Incremental MLP probe mean | 0.835° | 0.833° |
| Position MLP probe RMSE | 0.279 cm | 0.243 cm |

For both encoders, the nonlinear accumulated-rotation readout recovered substantially more accurate predictions than the linear probe. Each evaluation directory contains the held-out score JSON, independent probe weights and scores, portable encoder weights and input order, physical heads, training-latent statistics, and sampled trajectory diagnostics in the score JSON. T1 also includes reconstructed RGB examples. The final workflow report records no recommended checkpoint for distillation.

[T0 evaluation artifacts](../runs/active-tactile-distillation/stage1/T0/evaluation/) · [T1 evaluation artifacts](../runs/active-tactile-distillation/stage1/T1/evaluation/) · [Workflow report](../runs/active-tactile-distillation/stage1/report.md)
