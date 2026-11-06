# Pipeline source ledger

Official repository: [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2),
pinned to **204698b45b3712590f06245fbfba32d3be539812**. The checkout at
`external/vjepa2` is unmodified. `configs/pipeline-provenance.json` records SHA-256
hashes and verifies the imported source at startup. `scripts/setup_pipeline.py`
recreates/verifies it; `third_party/VJEPA2-LICENSE` preserves the MIT notice.

The action-conditioned transformer core is directly reused. The official release
does not provide tactile fusion, Allegro joint-space control, these task costs,
or this simulator/replay integration, so those components necessarily use local
code. This is a tactile adaptation of V-JEPA 2-AC, not a claim that its visual
robot policy or pretrained dynamics weights were transferred unchanged.

## Everything obtained from official V-JEPA 2-AC code

| Component | Exact source at pinned commit | How it is used |
| --- | --- | --- |
| AC predictor class and factory | [src/models/ac_predictor.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/ac_predictor.py), `VisionTransformerPredictorAC`, `vit_ac_predictor` | Direct runtime import through `learning/upstream.py`; no copied replacement transformer |
| Latent input projection, action/state encoders, output normalization/projection | Same predictor class | Unmodified class internals; constructor sets `action_embed_dim=22` for this robot; extrinsics disabled |
| Action/state token interleaving and frame-causal execution | Same predictor class | Direct execution on one fused state token per time step |
| AC transformer blocks, attention, temporal/spatial RoPE, MLP, residual paths, dropout | [src/models/utils/modules.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/utils/modules.py), `ACBlock`, `ACRoPEAttention`, `Attention`, `MLP`, `DropPath` | Transitive imports used by the official predictor; original RoPE behavior retained |
| Frame-causal attention mask | Same modules file, `build_action_block_causal_attention_mask` | Called by the original predictor; tests reject future-action leakage |
| Truncated-normal initialization and layer-depth rescaling | [src/utils/tensors.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/utils/tensors.py), `trunc_normal_`; predictor initialization methods | Executed by upstream model construction; predictor weights start from scratch |
| Warmup/cosine learning-rate schedule | [src/utils/schedulers.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/utils/schedulers.py), `WarmupCosineSchedule` | Direct import in both staged training functions |
| Teacher-forced and autoregressive prediction, normalized latent L1 losses | [app/vjepa_droid/train.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_droid/train.py), nested `forward_target`, `forward_predictions`, `loss_fn` | Adapted in `learning/world_model.py` and `training.py`; next-state alignment, stopped-gradient targets, normalization, TF + AR losses retained |
| Frozen-target action-conditioned training pattern | Same training file | Fusion/tactile representation is frozen after its separate pretraining stage; no moving latent target during predictor training |
| CEM sampling, elite selection and momentum mean/std update pattern | [notebooks/utils/mpc_utils.py](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/notebooks/utils/mpc_utils.py), `cem` | Adapted in `learning/planning.py`; original helper's Cartesian/gripper specialization prevents calling it unchanged for 22 joints |
| Original predictor-scale settings | [configs/train/vitg16/droid-256px-8f.yaml](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/configs/train/vitg16/droid-256px-8f.yaml) | Optional `pipeline-ac-trunk-scale.json` uses the 24-layer, 1024-wide, 16-head trunk; retains local tactile input/actions; not performance-tested |

No other official training entrypoint is invoked. In particular, the DROID video
loader, camera extrinsics, 7-D end-effector/gripper pose update, image goal loss,
distributed launcher, video encoder and V-JEPA 2.1 code are not used. The local
optimizer is PyTorch AdamW; the upstream optimizer builder is not reused.

**No V-JEPA 2/2-AC pretrained weights were downloaded or loaded.** The visual
backbone and 7-D robot interface do not match this tactile representation and
22-joint interface. Directly reusing source architecture does not imply weight
or zero-shot robot transfer.

## Adaptations to official components

| Local change | Reason and implementation |
| --- | --- |
| 22-D action and robot-state tokens | The released helper uses 7-D Cartesian pose/gripper commands. The official predictor constructor already supports a configurable dimension; we use measured normalized joint positions for its state token. |
| One state token per frame | The proposal fuses taxels/proprioception to a general latent. `img_size=1`, `patch_size=1`, `tubelet_size=1` lets the unmodified predictor process that token without assigning an invented 2-D image grid to the 368 taxels. |
| Smaller defaults | `pipeline-proposal.json` uses 128-D fused states and a 192-wide, four-layer predictor for development. The smoke config is smaller again. These sizes, batch sizes, horizons and optimizer settings are local choices, not released hyperparameters. |
| Predicted proprioceptive feedback | Future robot states are unknown while planning. A local head predicts them from predicted latents; their joint positions condition subsequent rollout steps. Future ground-truth simulator state is never substituted during planning. |
| Auxiliary observable losses | The local head learns scaled proprioception, pooled tactile signatures and contact labels from recorded actor data. It supplies task-cost quantities without object poses or hinge-angle labels. |
| Joint-space CEM | Samples bounded absolute joint targets with per-step slew limits; warm-starts the next MPC solve; removes gripper-specific rounding/fixed Cartesian axes; appends a standardized wrist probe and return. |
| Local task costs | The original CEM uses a visual goal-frame distance. We use predicted tactile stability/contact and observable robot motion. These are research proxies, not the original image objective or DexTouch privileged reward. |
| Online orchestration | A local loop alternates CEM planning, simulation, replay insertion and predictor optimization. CEM's distribution is optimized anew; it is not a neural planner trained by backpropagation. |

## Components from other sources or newly implemented

| Component | Origin and what was done |
| --- | --- |
| Frozen Xela encoder | Existing pinned [Tactile-JEPA source](https://github.com/E-Kovtun/tactile/tree/ffb4db04080d98ff6b61dad04ba0bc0a49f8bd28), checkpoint [Tactile-JEPA/tactile-jepa-xela](https://huggingface.co/Tactile-JEPA/tactile-jepa-xela/tree/1d68f0f5eee367888fa3c97a39546ad101a9b847). Strict state loading, checkpoint normalization, frozen eval mode and 368×192 output tokens; file checksums verified. This is not a V-JEPA 2 model. |
| Force/magnetic domain guard | Existing local `adapter.py`, integrated in `learning/representation.py`. Primary mode requires measured magnetic inputs or a supplied per-taxel affine calibration; forces are never silently treated as magnetic readings. |
| Force-native development fallback | NEW MLP maps each taxel's ten XYZ force samples through signed-log scaling to 192 features; randomly initialized and trained with fusion InfoNCE. It loads no pretrained Xela weights and is not the proposal's primary encoder. |
| Fusion transformer and learned taxel positions | NEW `Representation`: 368 tactile tokens, a 69-value proprioception token, learned positions and CLS pooling, using PyTorch TransformerEncoder. The proposal mentions 22 joint values; the extra joint velocities, palm state and relative fingertips are an explicit observable extension. |
| Proprioception and force scaling | NEW fixed joint-angle scaling by pi and joint-velocity scaling by 2; other observable channels retain their units. Force-native input uses sign(x) log(1+abs(x)/2). These are local development settings, not the released magnetic normalization. |
| InfoNCE loss and positive pairs | NEW symmetric two-view InfoNCE. Positives are weakly perturbed/masked views of the same history/proprioception state; negatives come from distinct episode/reset groups. This instantiates an underspecified proposal choice; it does not assert that two different grasps of one object are equivalent. |
| Replay/schema/splits | NEW `replay.py`: causal T+1 states/T actions, episode-boundary validation, finite values, domain tags, whole-reset-group split, FIFO replay and online replacement of partial episodes. |
| Task objectives and contact phases | NEW observable acquisition/manipulation phases, wrist-probe stability, expected non-contact exploration steps, and task-specific robot-motion proxies. Grasp transport uses the given goal prior; door joint waypoints are hand-authored assumptions; valve cost targets a clockwise palm orientation change after contact. |
| Collect/train/online/evaluate scripts | NEW CLI, simulator wrappers, episode reports, success/exploration metrics, timing and ablations. Simulator `info` is read only for evaluation outcomes. |
| Physics, tactile layout and task assets | Existing Isaac Sim/Lab/TacSL integration and the project's three DexTouch-style reconstructions. These are not from V-JEPA 2; see the task guides for original source/assumption details. |

The provenance JSON is machine-readable; this document explains semantic changes
that checksums cannot capture. Model/checkpoint metadata records the upstream
commit, configuration, stage and training-step count.
