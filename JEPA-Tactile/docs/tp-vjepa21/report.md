# TP-VJEPA 2.1 experiment report

The frozen representation fell short of at least one comparative motion or tactile criterion.
At 5,000 updates the EMA encoder’s attentive probe had 22.16° median blind cube geometry error and 9.10° median strict 8-decision error on active expert windows. The corresponding initialized errors were 26.03° and 9.08°. Identity and causal persistence produced 9.09° and 5.69° active-motion error.

## Implementation

The experiment adapts the public V-JEPA 2.1 dense prediction path. It uses a pre-normalized Transformer, three-axis rotary Q/K attention, detached full-clip EMA features shared across two masks, independent masked and visible predictor projections, L1 loss at blocks 2, 4, 6 and 8, and an inverse-square-root distance weight on visible-token error. The predictor fuses the four levels through a 768→192→128 GELU MLP. [Paper](https://arxiv.org/html/2603.14482v3) · [Upstream commit](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)

The adaptations are local sensory tubelets, anatomical rotary coordinates and shortest-path weighting, anatomical full-span masks, two sensory modality embeddings, scaled model and optimizer schedules, and no video register or class tokens. Predictor IDs retain the visible-then-masked input order throughout permutation-equivariant attention. Tactile is shared across equivalent link projections with 72 inputs per two-decision tubelet. The four proprioceptive projections share 16-input weights. Each clip has 16 tubelets and 320 positions. The runtime articulation file records all 144 contact-site centers in link coordinates and the simulator joint names. See the implementation README for full channel and distance definitions.

| Parameter group | Count |
| --- | ---: |
| tactile | 14,016 |
| proprio | 3,264 |
| encoder | 3,578,112 |
| predictor | 1,164,352 |
| trainable | 4,742,464 |
| total | 8,320,576 |

## Data and provenance

The qualified teacher checkpoint is `runs/four-workstreams-v2/B/training/B2-native/checkpoints/update-20250.pt` with SHA-256 `7c34e7085a774bff92328e8074d0672d5ff6d7ca7e207a83930cd4854f44aff9`. The mixed, exact half-turn, Haar and hold qualification panels are in the manifest. The primary bank uses all eligible Stage 1 episodes and nine original GAWM shards with verified native expert commands. Physical labels and previous commands reside in the evaluation store. The sensory loader reads a 608-channel array, cached train-only normalization and episode offsets.

| Split | Episodes | Decisions | Exact half-turns | Failed | Drops | Contact transitions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3,023 | 1,799,798 | 677 | 152 | 28 | 107,695 |
| validation | 403 | 240,083 | 34 | 25 | 3 | 16,453 |
| test | 414 | 245,751 | 36 | 31 | 5 | 14,874 |
| exploratory | 512 | 298,009 | 0 | 309 | 18 | 7,226 |

The exploratory cohort is evaluation-only. Frozen comparisons use 256 balanced fit episodes, 96 independent validation episodes, 128 locked expert episodes and the Stage 1 exploratory test group. The archived source, reset group, goal angle and axis, dropout status and sensory fingerprints are available in the episode index. The reset audit found zero shared seeds or physical reset fingerprints across primary partitions. Stage 1 records its final sensor decision before the last command, whereas GAWM records terminal state after that command. [Dataset manifest](dataset.json) · [Episode index](evaluation-labels/episodes.json) · [Reset and frame checks](reset-frame-audit.json)

## Training and numerical checks

The 100-update GPU smoke passed with exact restored model and optimizer state. Subsequent BF16 replay changed weights by at most 1.4e-06. Training used BF16 on NVIDIA RTX A4000, AdamW with global batch 64, two masks per clip, 500 updates of LR warmup followed by a constant LR, and EMA momentum 0.99925. The visible loss weight ramps from update 1,850 to 3,700 and then stays at 0.5. The primary run sampled 10,240,000 timesteps across overlapping clips.

| Family | Init masked L1 | Step 5,000 masked L1 | Final context L1 | Final weighted context L1 | Mean mask coverage | Tactile mask coverage | Proprio mask coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 0.8170 | 0.4949 | 0.2882 | 0.2636 | 80.0% | 84.6% | 62.0% |
| large | 0.8171 | 0.4819 | 0.2669 | 0.1556 | 72.5% | 71.9% | 75.0% |

- Small masks covered 14/20 on 19.9%, 15/20 on 19.8%, 16/20 on 20.2%, 17/20 on 19.8%, 18/20 on 20.3% of sampled clips.
- Large masks covered 14/20 on 49.8%, 15/20 on 50.2% of sampled clips.

Median production throughput was 131.7 clips/s and peak allocated CUDA memory was 0.36 GiB. The final EMA-to-online relative parameter gap was 0.1992. The median sampled GPU utilization was 38%.

![Training and validation curves](figures/training.png)

Per-layer, per-modality, per-family losses, observed mask coverage, gradients, schedules and validation intervals are retained in [the training logs](training/).

## Frozen causal readouts

The primary encoders receive 32 trailing decisions at each evaluated tick. Near reset the windows are left-padded, entirely missing tubelets are omitted from attention, and an incomplete two-decision tubelet includes only the real decision and a zero normalized pad. The geometry metric minimizes geodesic error over all 24 proper cube symmetries. Position errors are palm relative. Velocities are world frame. Contact presence and transitions derive from recorded F6 occupancy. Drop labels come from the simulator termination signal. Strict motion uses the unquotiented rotation group. A 32-decision separation requires at least 33 observations.

S0 and J1 use fully masked RGB and E3 is a supervised estimator. All three use their native previous-command input and reset-to-current recurrence. This matched-bank comparison therefore also compares information and history available to each representation. Raw readouts use direct fixed temporal summaries or attention over all normalized sensory observations.

The table averages each test metric over fitted seeds. The probe JSON files retain each seed, parameter count, training and validation learning curve, early-stopped update and individual scores.

| Representation | Probe | Geometry (°) | Position RMSE (mm) | 1 decision (°) | 2 decisions (°) | 4 decisions (°) | 8 decisions (°) | 16 decisions (°) | Angular RMSE (rad/s) | Linear RMSE (m/s) | Reset-relative (°) | Absolute face (°) | Finger contact F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Transformer | linear | 29.472 | 15.799 | 0.852 | 1.024 | 1.313 | 1.938 | 1.945 | 2.100 | 0.091 | 82.839 | 133.637 | 0.963 |
| Random Transformer | mlp | 26.004 | 16.665 | 0.483 | 0.605 | 0.812 | 0.994 | 1.246 | 2.102 | 0.093 | 83.884 | 131.583 | 0.958 |
| Random Transformer | attention | 26.027 | 17.469 | 0.455 | 0.563 | 0.783 | 0.984 | 1.499 | 2.105 | 0.093 | 99.258 | 131.262 | 0.949 |
| EMA 2,000 | linear | 25.347 | 14.601 | 1.014 | 1.296 | 1.432 | 1.776 | 2.110 | 2.117 | 0.094 | 79.239 | 132.818 | 0.954 |
| EMA 2,000 | mlp | 20.816 | 14.292 | 0.426 | 0.552 | 0.702 | 0.912 | 1.356 | 2.100 | 0.094 | 87.174 | 133.621 | 0.954 |
| EMA 2,000 | attention | 21.889 | 15.703 | 0.474 | 0.510 | 0.715 | 0.889 | 1.349 | 2.109 | 0.095 | 89.977 | 130.362 | 0.947 |
| EMA 5,000 | linear | 26.810 | 14.697 | 1.036 | 1.107 | 1.467 | 1.917 | 2.056 | 2.121 | 0.095 | 78.440 | 132.647 | 0.958 |
| EMA 5,000 | mlp | 20.710 | 15.372 | 0.408 | 0.518 | 0.699 | 0.901 | 1.187 | 2.102 | 0.094 | 96.106 | 133.643 | 0.956 |
| EMA 5,000 | attention | 22.159 | 16.345 | 0.483 | 0.541 | 0.678 | 0.980 | 1.414 | 2.111 | 0.095 | 93.337 | 132.272 | 0.950 |
| Online 5,000 (dev) | linear | 27.436 | 15.089 | 1.136 | 1.165 | 1.540 | 1.756 | 2.256 | 2.301 | 0.102 | 80.418 | 135.858 | 0.958 |
| Online 5,000 (dev) | mlp | 21.029 | 14.623 | 0.390 | 0.528 | 0.744 | 0.997 | 1.305 | 2.279 | 0.100 | 85.897 | 133.456 | 0.947 |
| Online 5,000 (dev) | attention | 26.093 | 16.294 | 0.498 | 0.562 | 0.653 | 1.098 | 1.664 | 2.277 | 0.102 | 82.838 | 131.585 | 0.952 |
| Raw sensory | linear | 29.288 | 16.595 | 3.039 | 3.631 | 4.367 | 5.258 | 6.861 | 2.787 | 0.117 | 117.584 | 136.143 | 0.862 |
| Raw sensory | mlp | 23.564 | 17.743 | 1.000 | 1.313 | 1.789 | 2.401 | 3.326 | 2.132 | 0.096 | 96.292 | 136.048 | 0.948 |
| Raw sensory | attention | 20.666 | 16.689 | 0.617 | 0.791 | 1.087 | 1.442 | 2.328 | 2.110 | 0.095 | 89.666 | 137.771 | 0.943 |
| S0 masked vision | linear | 17.284 | 21.589 | 0.828 | 0.953 | 1.260 | 1.192 | 1.364 | 2.119 | 0.096 | 74.078 | 130.598 | 0.940 |
| S0 masked vision | mlp | 19.331 | 22.206 | 0.452 | 0.765 | 0.788 | 0.935 | 1.006 | 2.118 | 0.096 | 74.874 | 131.206 | 0.934 |
| S0 masked vision | attention | 21.157 | 22.970 | 0.444 | 0.537 | 0.662 | 0.836 | 1.239 | 2.120 | 0.095 | 72.301 | 133.228 | 0.928 |
| J1 masked vision | linear | 18.536 | 9.769 | 1.103 | 1.443 | 1.842 | 2.259 | 2.335 | 2.114 | 0.095 | 74.155 | 134.980 | 0.951 |
| J1 masked vision | mlp | 12.269 | 10.356 | 0.549 | 0.701 | 0.897 | 1.340 | 1.853 | 2.111 | 0.095 | 82.991 | 136.890 | 0.954 |
| J1 masked vision | attention | 13.817 | 13.153 | 0.445 | 0.605 | 0.746 | 0.968 | 1.666 | 2.113 | 0.095 | 81.931 | 136.006 | 0.952 |
| E3 supervised | linear | 14.832 | 11.666 | 1.062 | 1.395 | 2.103 | 2.896 | 3.698 | 1.985 | 0.084 | 36.013 | 133.703 | 0.959 |
| E3 supervised | mlp | 15.737 | 12.306 | 0.463 | 0.565 | 0.775 | 1.144 | 1.464 | 2.002 | 0.087 | 38.051 | 137.220 | 0.954 |
| E3 supervised | attention | 20.691 | 15.100 | 0.472 | 0.602 | 0.930 | 1.040 | 1.510 | 2.053 | 0.093 | 38.914 | 136.022 | 0.947 |

![Frozen probe learning across checkpoints](figures/frozen-probes.png)

### Motion, reset tracking and generalization

| Expert or exploratory cohort | Geometry (°) | 8-decision motion (°) | Identity (°) | Persistence (°) |
| --- | ---: | ---: | ---: | ---: |
| all | 22.159 | 0.980 | 0.029 | 0.030 |
| active motion | 29.265 | 9.096 | 9.087 | 5.693 |
| contact transition | 33.382 | 16.830 | 16.965 | 8.165 |
| recent contact loss | 32.345 | 15.056 | 15.303 | 7.404 |
| recent drop | 40.619 | 56.685 | 56.257 | 11.844 |
| stage1 | 21.972 | 1.031 | 0.034 | 0.035 |
| gawm | 22.728 | 0.884 | 0.023 | 0.026 |
| goal angle/hold | 16.232 | 0.761 | 0.072 | 0.068 |
| goal angle/small | 20.177 | 0.999 | 0.046 | 0.037 |
| goal angle/medium | 23.314 | 0.870 | 0.017 | 0.020 |
| goal angle/large | 25.514 | 1.174 | 0.027 | 0.032 |
| goal angle/half turn | 22.173 | 1.101 | 0.033 | 0.028 |
| goal axis/x | 22.544 | 0.904 | 0.024 | 0.026 |
| goal axis/y | 22.170 | 1.027 | 0.032 | 0.032 |
| goal axis/z | 24.182 | 1.038 | 0.026 | 0.029 |
| motion/static | — | 0.760 | 0.008 | 0.009 |
| motion/small | — | 1.192 | 0.847 | 0.575 |
| motion/moderate | — | 6.135 | 6.064 | 4.200 |
| motion/large | — | 38.007 | 42.415 | 13.859 |
| exploratory | 18.652 | 0.875 | 0.053 | 0.034 |

| Reset-relative readout | Reset inside window | Reset outside window |
| --- | ---: | ---: |
| attention | 21.251° | 101.721° |
| reset_pair | 23.522° | 101.406° |
| recurrent | 16.861° | 69.957° |

Local motion bins are fixed from training magnitudes. The full results include predicted and true motion magnitude, axis cosine similarity, integrated incremental rotation over contiguous sampled runs, contact and drop classification, and strict colored-face orientation as an observability diagnostic. A trailing window loses direct access to the reset observation once it slides out. The paired and recurrent downstream readouts explicitly retain reset information. The recurrent readout receives causal clip representations at an 8-decision cadence plus contiguous motion diagnostic runs.

### Online and EMA encoders

| Development representation | Geometry (°) | Active 8-decision motion (°) | Position RMSE (mm) |
| --- | ---: | ---: | ---: |
| Online 5,000 | 26.093 | 8.960 | 16.294 |
| EMA 5,000 | 22.535 | 9.079 | 15.764 |

### Temporal and modality diagnostics

![Temporal discrimination and representation rank](figures/representation.png)

| Development intervention | Geometry (°) | Active 8-decision motion (°) |
| --- | ---: | ---: |
| ablation control | 20.590 | 9.720 |
| tactile only | 26.396 | 8.863 |
| proprio only | 25.756 | 9.836 |
| shuffled touch | 26.353 | 9.699 |
| shuffled proprio | 29.088 | 10.465 |
| index removed | 23.639 | 9.696 |
| reversed | 20.706 | 9.949 |
| shuffled time | 20.579 | 9.664 |

All intervention rows use the same fitted attentive readout and development episodes. The time-span, temporal-suffix, whole-modality, wrong-position, wrong-episode, and fixed-distance shuffle diagnostics are in the checkpoint JSON files. Spectra include all four feature levels, tactile and proprioceptive partitions, online and EMA features, and both predictor outputs.

## Interpretation and limitations

The attentive geometry probe reached 21.89° at update 2,000 and 22.16° at update 5,000. Palm-relative position RMSE followed the same pattern, moving from 17.47 mm at initialization to 15.70 mm at update 2,000 and 16.35 mm at update 5,000. The later checkpoint learned to predict EMA targets more accurately. The frozen probes show that this additional learning did not improve either geometry or position on this panel. The 2,000-update result is a retrospective comparison across prespecified checkpoints. Development scores governed the cooldown decision.

The key motion result comes from the active windows. At update 5,000, the attentive probe’s median strict eight-decision error was 9.10°, compared with 9.09° for an identity rotation and 5.69° for persistence. Persistence assumes access to the previous true rotation over the same duration. It serves as a physical reference for the strength of short-term motion continuity. These results provide limited support for using the encoder as a blind rotation tracker, even though the latent shuffle tests show temporal discrimination.

Shuffling touch raised geometry error from 20.59° to 26.35° on the development intervention panel. Shuffling proprioception raised it to 29.09°. The same fitted probe and windows were used in all three conditions. The interventions show that both streams contribute to geometry, with perturbations evaluated on a single attentive probe seed. Their magnitudes also reflect the probe’s response to an input distribution shift.

The three probe seeds measure readout fitting variability for a single pretrained encoder. The results do not estimate variability across independent pretraining runs. F6 is a simulated, object-filtered contact signal, and the held-out distributions come from this fixed-wrist stock-cube simulator. The experimental record supports modest improvements over the initialized Transformer and captures weaknesses in strict short-window motion that matter for arbitrary reset-relative control.

## Conclusions

1. Geometry improved against initialization (26.03° to 22.16°). The raw attentive baseline measured 20.67°.
2. Active local motion measured 9.10° against 9.08° at initialization, 9.09° for identity and 5.69° for the previous matched-duration motion.
3. The held-out temporal and physical metrics measure the failure modes previously seen in J0. The experiment changes data access and architecture together, so it cannot isolate the causal effect of dense prediction.
4. Tactile removal and shuffling produced 25.76° and 26.35° geometry error on the intervention panel with a 20.59° control.
5. The matched initialization comparison is based on the same three readout types, episode selections and fitting budgets.
6. Fully masked J1 and E3 measured 13.82° and 20.69° on the matched expert geometry panel.
7. The comparative criteria did not establish a case for a downstream PPO feasibility study.

The cooldown was skipped because the fixed development gate did not pass.
[Cooldown decision and measured criteria](cooldown-decision.json)

[Machine-readable summary](results.json) · [Probe results and learning curves](probes/) · [Execution logs](logs/) · [Checkpoints and schedules](training/)

[Implementation and reproduction instructions](../../scripts/tp_vjepa21/README.md)
