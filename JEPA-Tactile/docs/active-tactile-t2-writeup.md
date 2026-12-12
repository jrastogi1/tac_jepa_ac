# T2 predictive multimodal teacher

T2 tested whether predicting masked sensory features in latent space improves a causal multimodal teacher for Allegro cube reorientation. Its matched baseline, **T0-R**, used the same reset-conditioned encoder and physical heads. T2 added masked feature prediction and retained the clean-input physical objective. Both completed 25,000 updates. On 208 held-out episodes, T2 had **57.70°** mean accumulated rotation error versus **51.21°** for T0-R. T2 was considerably less sensitive to missing camera input, but neither model qualified for tactile distillation.

![Validation and held-out rotation curves for T0, T1, T0-R and T2](../runs/active-tactile-distillation/stage1-t2/rotation-curves.png)

## Data and comparison

The campaign reused the verified Stage 1 simulation dataset without recollection. It has 2,048 episodes and 1,212,386 decisions, grouped by reset seed into 1,640 training, 200 validation and 208 test episodes. It covers broad and small-angle reorientation, holding, scripted exploration and exact half-turns. The input order is two synchronized 128 × 128 RGB views, 576 F6 tactile values, 16 measured joint positions, 16 measured joint velocities and 16 previously executed joint-target commands. The encoder uses the original training-only normalization. Goals and privileged object state are outside its input contract. Simulator pose and velocity are supervision targets.

The verifier checked shard hashes and split membership, synchronized RGB and state ticks, the previous-command column against the preceding executed action, reset and validity flags and quaternion targets. T0-R and T2 shared the randomized initialization of their online encoder and physical heads. Their episode sampler used the same seed and a separate random stream supplied T2’s masks. Historical T0 used physical supervision. Historical T1 added RGB and tactile reconstruction. The T0-R comparison also changes how the reset reference and reset-frame supervision are handled, so it is not a pure test of reference conditioning alone.

[Dataset verification](../runs/active-tactile-distillation/stage1-t2/dataset-manifest.json) · [Numerical tests](../runs/active-tactile-distillation/stage1-t2/numerical-tests.json)

## Encoder and reset conditioning

Both new teachers use the same four-stage shared visual CNN, with stride-2 convolutions, GroupNorm and SiLU and widths 32 → 64 → 128 → 128. Adaptive pooling produces a 4 × 4 grid of 128-dimensional features per camera. Flattening and projection give a 128-dimensional global embedding per camera. The tactile branch is 576 → 256 → 128 → 128 with final LayerNorm. The measured hand and command branch is 48 → 128 → 64. The fused 448-dimensional input projects to 256 with LayerNorm and SiLU.

Each lane stores its original sensory observation. The fused first-observation vector is concatenated with each current fused vector and projected 512 → 256 using LayerNorm and SiLU. A causal single-layer GRU carries a 256-dimensional hidden state and projects to the shared 128-dimensional latent. The training loop recomputes the reference from the first observation so gradients reach the same modality encoders. Inference computes and caches it once per episode.

The six physical heads each use a 128-wide hidden layer. Accumulated, incremental and palm-relative geometric orientations are represented by continuous 6D outputs converted to rotation matrices. Accumulated rotation is relative to the episode’s first world orientation and incremental rotation is relative to the previous observation. The accumulated output is exactly identity at reset. The accumulated and incremental losses exclude the reset decision. Rotation training uses squared chordal error. Only geometric orientation minimizes over the cube’s 24 proper rotations. Position is palm-relative, and angular and linear velocities are in world coordinates. The vector losses use normalized MSE.

| Physical objective | Weight |
|---|---:|
| Accumulated rotation | 5 |
| Incremental rotation | 2 |
| Geometric orientation | 1 |
| Position | 1 |
| Angular velocity | 1 |
| Linear velocity | 0.5 |

[Encoder and objectives](../scripts/active_tactile_stage1/reference_model.py) · [Stage 1 rotation utilities](../scripts/active_tactile_stage1/model.py)

## T2 masked prediction

T2 maintains three independent recurrent histories over each chunk. The clean online branch trains the physical heads. The same online weights encode a masked sensory history. A stop-gradient EMA copy encodes the clean history and produces the targets. The EMA has its own recurrent history and reset-reference encoder. Its cosine coefficient rises from 0.996 to 0.9995 and is applied after the optimizer step. The EMA covers the encoder only.

Masks are drawn by chunk. They replace missing RGB with the normalized channel mean and missing tactile with zero in normalized coordinates, before modality encoding. The first observation remains visible and is excluded from predictive losses. Proprioception and the previous command remain visible.

| Mask family | Probability | Implementation |
|---|---:|---|
| Spatial | 40% | A contiguous 2 × 3 region on the 4 × 4 grid of one or both cameras |
| Temporal | 30% | Separated spans sampled from 2, 4 and 8 decisions, with approximately 25% coverage, masking both cameras and sometimes selected tactile links |
| Cross-modal | 30% | Approximately 30% temporal coverage, masking one camera and four of the 16 F6 link groups |

The shared predictor reads the masked latent and current mask descriptor. The dense visual predictor reads the latent plus learned camera, grid-position and visibility embeddings and predicts 32 EMA tokens. The tactile predictor reads the latent and link mask and predicts the EMA tactile embedding. Each predicts a 128-dimensional vector through two 256-wide hidden layers. The losses use L1 after parameter-free per-vector LayerNorm. Counts are tracked separately for masked shared state, masked visual tokens, visible visual tokens and tactile-masked decisions.

| Predictive component | Weight within the JEPA objective |
|---|---:|
| Shared latent on masked decisions | 1.0 |
| Masked visual tokens | 0.5 |
| Visible visual tokens | 0.125 |
| Tactile embedding on tactile-masked decisions | 0.5 |

The predictive weight ramps linearly to 1.0 over the first 1,000 optimizer updates. T2 predicts same-time representations causally. Its use of EMA targets and both masked and visible visual prediction is inspired by V-JEPA 2.1. Its recurrent architecture and physical objectives are specific to this experiment. [Mask examples](../runs/active-tactile-distillation/stage1-t2/mask-examples/) · [V-JEPA 2.1 paper](https://arxiv.org/abs/2603.14482)

## Training and execution

Training used seed 78212, 16 episode lanes and contiguous chunks of up to 64 decisions. Each lane carries its own detached hidden states from one chunk to the next. Lane replacement resets those states and attaches the new episode’s first sensory observation. AdamW uses weight decay 0.0001, norm clipping at 1.0, a 500-update warmup to 0.0003, and cosine decay to 0.00003. Visual convolutions use BF16 and channels-last layout during fast training. Rotation losses and normalized predictive reductions use FP32. Validation evaluates the clean online teacher on complete causal episodes at update 1 and each 1,000 updates. The mean accumulated rotation error selects the checkpoint. Latest, best and final checkpoints are written separately, with resumable state saved at least every 100 updates.

Both 250-update small-data fits passed. On their 1,000-update pilots, T0-R and T2 reached 71.51° and 71.49° mean validation error, respectively. The T2 pilot took a median 0.380 seconds per update and peaked at about 7.4 GB of allocated CUDA memory on each RTX A4000.

T0-R used one GPU. T2’s two-GPU path uses synchronous DataParallel with eight lanes per device. Each replica computes its own branch histories and loss numerators and counts. The primary process sums the numerators and counts across devices before division and applies a single optimizer and EMA update. The job ledger records the original two-GPU job through checkpoint 3,200, 100 updates on one GPU using two sequential eight-lane microbatches, and the two-GPU continuation from checkpoint 3,300 through update 25,000. The one-GPU path preserved global loss denominators and the effective batch. The separate scratch run was canceled and its checkpoints were excluded. T2 completed on Dec 4, 2026 at about 6:28 a.m. ET.

[Trainer](../scripts/active_tactile_stage1/reference_train.py) · [Pilot report](../runs/active-tactile-distillation/stage1-t2/pilot-report.json) · [T2 training log](../runs/active-tactile-distillation/stage1-t2/T2/production/training.jsonl) · [Job ledger](../runs/active-tactile-distillation/stage1-t2/jobs.json)

## Clean held-out results

Both teachers selected update 25,000. Best validation mean accumulated error was **46.94°** for T0-R and **51.63°** for T2. The table uses the original 208 test episodes, with identity output at the reset decision for all four models. These historical episodes informed the design, so they provide a descriptive comparison with one training seed.

| Model | Mean accumulated error | Median | P90 | Within 5° | Final median |
|---|---:|---:|---:|---:|---:|
| T0 | 32.45° | 23.97° | 69.84° | 8.5% | 26.98° |
| T1 | 33.01° | 26.12° | 69.51° | 8.0% | 30.46° |
| T0-R | 51.21° | 31.52° | 126.89° | 8.3% | 37.06° |
| T2 | 57.70° | 31.03° | 149.12° | 8.2% | 34.00° |

Relative to T0-R, T2 improved 94 episodes and regressed on 114 by episode mean accumulated error. The paired mean difference was **+6.40°**, with a 95% reset-group bootstrap interval of **+2.76° to +10.12°**. T2 had slightly lower median errors at decisions 8 and 16 and at the final decision, alongside substantially worse tail errors. Broad-regime median error was **97.22°** for T2 and **80.97°** for T0-R. Exploration medians were **11.44°** and **9.18°**. T2’s position RMSE was **0.516 cm** versus **0.462 cm**. Its incremental mean was **0.875°** versus **0.840°** for T0-R and **0.829°** for the zero-motion baseline. T2’s mean error from integrating the increments was **73.04°**, compared with **67.45°** for T0-R.

[Held-out T2 metrics and trajectories](../runs/active-tactile-distillation/stage1-t2/T2/evaluation/heldout.json) · [Paired analysis](../runs/active-tactile-distillation/stage1-t2/paired-analysis.json)

## Missing observations and frozen features

The two new teachers used identical causal evaluation masks. Each entry is mean accumulated error, with its change from that model’s clean score in parentheses.

| Condition | T0-R | T2 |
|---|---:|---:|
| Spatial mask | 74.06° (+22.85°) | 60.28° (+2.58°) |
| Single camera removed | 94.36° (+43.15°) | 61.04° (+3.34°) |
| Short visual dropout | 91.44° (+40.23°) | 57.77° (+0.07°) |
| Tactile dropout | 51.20° (−0.01°) | 58.01° (+0.32°) |
| Temporal visual and tactile dropout | 91.74° (+40.53°) | 57.58° (−0.12°) |

The strongest improvement was robustness to missing visual input. Partial tactile dropout left both models near their respective clean scores. The high clean error of T2 matters when interpreting its small degradation.

The selected encoders were frozen for 5,000-update probes using 1,024 training frames per update. The accumulated-rotation linear and MLP probes scored **55.63° and 51.76°** for T2, compared with **54.30° and 49.91°** for T0-R. The geometric probe scored **20.62°** versus **21.15°**. In the T2 predictive diagnostics, matched versus shuffled normalized L1 was **0.301 versus 0.806** for shared state, **0.510 versus 0.618** for visual tokens, and **0.531 versus 0.872** for tactile features. The EMA target effective ranks were **9.4**, **2.5**, and **4.7**, respectively. The diagnostics show sensitivity to matched context and low-dimensional features, especially for dense visual targets. Their predictive accuracy does not establish strong physical-state readouts.

![Physical and predictive training losses](../runs/active-tactile-distillation/stage1-t2/training-losses.png)

## Qualification and artifacts

The distillation gate required accumulated median ≤3°, at least 80% within 5°, accumulated p90 ≤10°, exploratory median ≤5° and final median ≤5°. Both new teachers missed all five thresholds. The campaign recommended no teacher for distillation. T2’s benefit was tolerance of missing camera information in this run. Clean rotation tracking, the error tail and accumulated motion from incremental predictions remained the limiting results.

Full checkpoints carry EMA, optimizer and recurrent training state. Portable inference uses the selected clean online encoder and physical heads, with the first sensory observation as its cached reference. The evaluation directories contain frozen probes, masked-input metrics, full and early horizon summaries, motion-bin analyses and representative trajectories.

[Final automated report](../runs/active-tactile-distillation/stage1-t2/report.md) · [T2 evaluation artifacts](../runs/active-tactile-distillation/stage1-t2/T2/evaluation/) · [Launch and inference guide](active-tactile-stage1-t2.md)
