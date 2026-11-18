# Valve-rotation pipeline (tactile-only JEPA-AC) — design & interface spec

This document is the single source of truth for the valve task implementation.
It maps the CMSC848X proposal (JEPA tactile encoder -> general latent `z` ->
V-JEPA-2-AC-style predictor -> CEM planner, tactile + proprio only) onto the
existing `manifeel-isaacgymenvs` + Tactile-JEPA code base and the UMIACS Nexus
cluster. Every module below has a fixed interface; implementers must not change
names/shapes without updating this file.

## 0. Repos, paths, conventions

* Git checkout: `$TACJEPA_REPO` = `/nfshomes/glcai/tac_jepa_ac` (submodules
  `manifeel-isaacgymenvs`, `tactile`, `manifeel`, `diffusion_policy`).
* Heavy state: `$TACJEPA_WORK` = `/fs/gamma-scratch/glcai/tac_jepa_ac`
  (`env/` python3.8 venv, `IsaacGym_Preview_TacSL_Package/`, `cache/`,
  `data/`, `runs/`, `videos/`, `logs/`). Home quota is full: never write large
  files under `/nfshomes`.
* `source scripts/nexus/env.sh` sets everything (modules, venv, caches,
  `PYTHONPATH` = `manifeel-isaacgymenvs` + `tactile`, Vulkan ICD). Then
  `source scripts/nexus/stage_isaacgym.sh`: Isaac Gym's carb plugin loader
  segfaults when the package is on NFS, so the binary is rsynced to node-local
  disk (`/scratch0/$USER`) and prepended to `PYTHONPATH` (sbatch jobs do this
  through `common.sbatch.inc`).
* Slurm QoS per-job limits on `gamma`: `default` cpu=4/gpu=1/32G (3 d), `medium`
  cpu=8/gpu=2/64G (2 d), `high` cpu=16/gpu=4/128G (1 d), `huge-long` cpu=32/gpu=8 (10 d).
  Use `--qos=medium --cpus-per-task=8 --mem=48G --gres=gpu:1` for all jobs.
* GPU access from the login node: `bash scripts/nexus/run_gpu.sh --time 00:30:00 --name <tag> -- python <script> ...`
  submits a 1-GPU gamma job, waits, and prints the log (exit code propagated).
* Python 3.8, torch 2.4.1 (cu121), numpy 1.23.3, Isaac Gym Preview 4 (TacSL).
  `import isaacgym` must precede `import torch` in every entry point.
* New code lives in the submodule package
  `manifeel-isaacgymenvs/isaacgymenvs/tasks/allegro_kuka/predictor_pipeline/`
  (import as `from isaacgymenvs.tasks.allegro_kuka.predictor_pipeline import ...`),
  plus the env/task files listed in section 2. Entry points are runnable as
  `python -m isaacgymenvs.tasks.allegro_kuka.predictor_pipeline.<module>` from
  the `manifeel-isaacgymenvs` directory (Hydra config path `./cfg` is relative
  to `isaacgymenvs/__init__.py`, so `isaacgymenvs.make()` works from anywhere).
* All scripts take `--work_dir` (default `os.environ.get("TACJEPA_WORK", ...)`)
  and derive data/run/video paths from it. All scripts are headless-safe.
* Control rate: 60 Hz (`dt=1/60`, `controlFrequencyInv=1`). Episode length
  `episodeLength=300` (5 s) for the valve task.
* Seeds: `--seed` everywhere; default 42.
* Logging: print to stdout + `tensorboardX` (`SummaryWriter`) under the run dir;
  write `metrics.json` at the end of every training/eval script.

## 1. Pipeline stages (mapping to the proposal)

| Stage | Proposal section | Script | Output |
|---|---|---|---|
| S0 env | III (valve rotating) | `allegro_kuka_xela_valve.py` | `AllegroKukaXelaValve` task |
| S1 data | III.B (random/scripted actions -> replay buffer) | `predictor_pipeline/collect_valve_data.py` | `$TACJEPA_WORK/data/valve/shard_*.npz` |
| S2 latent | III.A (JEPA taxel latents + pos-emb + proprio -> transformer -> `z`, InfoNCE) | `predictor_pipeline/train_latent.py` | `runs/latent/<exp>/latent.pt` |
| S2b cache | - | `predictor_pipeline/precompute_latents.py` | `runs/latent/<exp>/latents/shard_*_z.npz` |
| S3 predictor | III.B (L1 teacher forcing + multi-step rollout) | `predictor_pipeline/train_predictor.py` | `runs/predictor/<exp>/predictor.pt` |
| S4 planner | III.C (CEM, valve objective) | `predictor_pipeline/cem.py` | online policy |
| S5 online | III.C (planner jointly optimised with predictor) | `predictor_pipeline/online_finetune.py` | `runs/predictor/<exp>/predictor_online.pt` |
| S6 eval | IV | `predictor_pipeline/eval_valve.py` | `runs/eval/*.json` + table |
| S7 video | - | `predictor_pipeline/record_demo.py` | `videos/<name>/*.mp4` |
| Baseline | IV (DexTouch-style RL) | `isaacgymenvs/train.py task=AllegroKukaXelaValve` | `runs/AllegroKukaXelaValvePPO*/nn/*.pth` |

Tactile-only constraint: the planner objective and all learned models use only
(a) the 368x3 XELA taxel stream and (b) proprioception (23 DOF positions +
23 DOF velocities). Valve angle / object pose are *privileged* and may only be
used for (i) the RL baseline reward, (ii) evaluation metrics, (iii) logging.

## 2. S0 — `AllegroKukaXelaValve` environment

Files (owner: env agent):
* `isaacgymenvs/tasks/allegro_kuka/gen_valve_urdf.py` — writes
  `assets/urdf/objects/valve_cross.urdf` (deterministic; commit the URDF too).
* `isaacgymenvs/tasks/allegro_kuka/allegro_kuka_xela_valve.py` — the task.
* `isaacgymenvs/cfg/task/AllegroKukaXelaValve.yaml` (copy of
  `AllegroKukaXela.yaml`, `name: AllegroKukaXelaValve`,
  `episodeLength: 300`, `forceScale: 0.0`, `maxConsecutiveSuccesses: 0`, plus
  the `valve*` keys below; `env.asset.assetFileNameValve: urdf/objects/valve_cross.urdf`).
* `isaacgymenvs/cfg/train/AllegroKukaXelaValvePPO.yaml` (copy of
  `AllegroKukaXelaPPO.yaml`, `config.name: ${resolve_default:AllegroKukaXelaValvePPO,${....experiment}}`,
  `minibatch_size: 16384`, `horizon_length: 16`, `max_epochs: 5000`).
* Registration in `isaacgymenvs/tasks/__init__.py`:
  `"AllegroKukaXelaValve": AllegroKukaXelaValve` (plain class, no resolver).
* `manifeel-isaacgymenvs/smoke_test_valve.py` — GPU acceptance test (section 2.6).

### 2.1 Geometry facts (computed by FK from `kuka_allegro_xela.urdf`, default arm pose)

Default KUKA joint pose `[-1.571, 1.571, 0, 1.376, 0, 1.485, 2.358]`, robot base at
world `(0, 0.8, 0)`, table box centre `(0, 0, 0.38)` size `0.475 x 0.4 x 0.3`
(top at z=0.53). World frame: z up; the robot looks along -y.

* `iiwa7_link_7` origin `(0.000, 0.242, 0.724)`; its z axis (the **wrist-roll
  axis** = `iiwa7_joint_7`) points `(0, -0.994, -0.109)`: nearly horizontal,
  along -y, slightly down. That axis crosses the plane y=-0.20 at
  `(0.000, -0.200, 0.675)` and y=-0.17 at `(0.000, -0.170, 0.678)`.
* Palm centre (`palm_center_pos`) `(0.014, 0.085, 0.692)`; palm normal (local
  `palm_link` +z) points **down** `(0, 0.11, -0.99)`; fingers point along -y.
* Extended fingertips (zero finger joints): index `(0.069, -0.101, 0.684)`,
  middle `(0.012, -0.104, 0.683)`, ring `(-0.046, -0.101, 0.683)`; thumb tip
  at `(0.195, 0.135, 0.728)` (sticks out +x) and at opposition
  `thumb_joint_0=1.57` it swings under the palm to `(0.024, 0.138, 0.565)`.
* Finger flexion (joints 1..3, positive) curls the fingertip **down (-z) and
  back (+y)** under the palm; e.g. index `(0, 0.8, 0.8, 0.8)` rad -> tip
  `(0.056, 0.055, 0.598)`.
* Joint-7 range `[-3.05, 3.05]`, default `2.358` -> **negative** wrist-roll
  deltas have 5.4 rad of travel: the valve target direction is negative joint-7.
* Allegro finger effort limit is only 0.35 N·m, so the valve must be light and
  low-damped (see 2.2) or the fingers get back-driven.

Consequently the valve is a **hand-wheel with a horizontal axis along world y**,
placed right in front of the fingertips so that the wrist-roll axis passes
through the wheel centre. Rolling the wrist with fingers inserted between the
spokes turns the wheel.

### 2.2 Valve asset (`gen_valve_urdf.py` -> `valve_cross.urdf`)

Root link `valve_base` (fixed base; its origin IS the hub centre so that
`object_pos` = hub centre): a vertical post (box 0.05x0.05, from z=-H_post to
z=-0.03 in the link frame, H_post = hub height above the ground, default 0.675)
plus a short axle cylinder along -y behind the wheel. Visual-only post is fine
but keep a collision box so the hand cannot pass through it.
Joint `valve_joint`: `type="continuous"`, `axis="0 1 0"`, parent `valve_base`,
child `valve_wheel`, origin `0 0 0`. Damping/friction come from the task cfg
(`valveJointDamping: 0.1`, `valveJointFriction: 0.02`), set in code via
`set_actor_dof_properties` (stiffness 0, `DOF_MODE_NONE`).
`valve_wheel`: hub cylinder (radius `hubRadius=0.02`, length 0.035 along y) +
`numSpokes=4` box spokes (length `spokeLength=0.05` from the hub centre
outward in the x-z plane, thickness `spokeThickness=0.012`, square
cross-section) + optional thin rim (`withRim: false` default). Mass 0.25 kg,
realistic inertia (compute from the boxes), friction 1.0.
The generator takes these as CLI args and the defaults must match the cfg.

Nominal placement (task cfg `valvePos: [0.0, -0.20, 0.675]`), per-env uniform
noise `valvePosNoise: [0.03, 0.02, 0.03]` drawn once at env creation with the
task seed (fixed-base actors cannot be moved through the root-state tensor;
2048 envs give enough diversity). Initial wheel angle: uniform `[0, 2π)` on
every reset (`valveInitAngleRandom: true`).

### 2.3 Task class

`class AllegroKukaXelaValve(AllegroKukaXela)` — reuse everything tactile from
`AllegroKukaXela`; override:

* `_main_object_assets_and_scales` -> single asset `valve_cross.urdf`
  (absolute path), scale `[1,1,1]`; `_box_asset_files_and_scales` must not be
  called (no cube generation).
* `_load_main_object_asset` -> `fix_base_link=True`, `disable_gravity=True`,
  `collapse_fixed_joints=False`, `default_dof_drive_mode=DOF_MODE_NONE`,
  `use_physx_armature=True`.
* `_object_keypoint_offsets` -> 4 points at the spoke tips in the wheel frame
  (`[±r,0,0],[0,0,±r]` scaled so that the base-class scaling
  `* object_scale * object_base_size * keypoint_scale / 2` gives `r`); only used
  for the (privileged) base-state observation block.
* `_load_additional_assets` -> `(0, 0)`; `_create_additional_objects` -> no-op;
  `_reset_target` -> no-op; `_extra_object_indices` -> `[]`;
  `_extra_curriculum` -> no-op; `_true_objective` -> cumulative valve rotation.
* `_create_envs`: copy `AllegroKukaXela._create_envs` with: per-env valve pose
  (nominal + noise, orientation identity), valve DOF properties set from cfg
  (`stiffness=0`, `damping`, `friction`, `velocity` limit large,
  `driveMode=DOF_MODE_NONE`), `self.valve_actor_indices` (sim-domain),
  `self.valve_wheel_body_ids` (env-domain rigid body index of `valve_wheel`),
  `self.object_init_state` per env (pose at creation), goal states not used.
  `object_rb_handles`/`object_rb_masses` keep working (2 bodies).
* `reset_object_pose(env_ids)` -> do **not** move the root; only zero the valve
  DOF velocity and set a random angle (see `reset_idx`).
* `reset_idx(env_ids)`: call the base implementation, then write the valve DOF
  state (`angle ~ U(0,2π)`, vel 0) into `self.dof_state.view(num_envs,-1,2)[env_ids, 23]`
  and call `set_dof_state_tensor_indexed` with the valve actor indices too
  (the base call only covers the hand actor — do both). Reset the per-env
  counters below.
* Per-env tensors (all `float` unless noted), updated in `compute_observations`
  (after `super().compute_observations()`):
  * `valve_angle` `(N,)` current joint angle (rad, unwrapped by integration of
    angular velocity * dt so it is continuous across the ±π boundary);
  * `valve_angvel` `(N,)`;
  * `valve_rotation` `(N,)` cumulative signed rotation since reset in the
    **target direction** (`valveTargetDirection: -1.0` means negative joint-7 /
    negative wheel angle counts as positive progress; verify the sign in the
    smoke test and fix the cfg default so that the scripted policy produces
    positive `valve_rotation`);
  * `contact_mag` `(N,)` = `taxels.abs().sum(dim=(1,2))`;
  * `in_contact` `(N,)` bool = `contact_mag > contactThreshold` (cfg, default 0.5);
  * `first_contact_step` `(N,)` long, `-1` until the first step with `in_contact`;
  * `success_step` `(N,)` long, `-1` until `valve_rotation >= valveSuccessAngle`
    (cfg, default `0.7854` = 45°);
  * `succeeded` `(N,)` bool.
* `compute_kuka_reward` (privileged shaping for the RL baseline + logging):
  `r = valveRotRewScale * Δvalve_rotation (per step, clipped to ±0.2)
     + distanceDeltaRewScale * fingertip_delta_rew (reuse `_distance_delta_rewards` with `lifted_object=False`)
     + contactRewScale * in_contact
     + kuka/allegro action penalties (base)
     + valveSuccessBonus * (just succeeded this step)`,
  cfg defaults `valveRotRewScale: 50.0`, `contactRewScale: 0.5`,
  `valveSuccessBonus: 250.0`. `successes` += 1 when `valve_rotation` crosses
  each successive multiple of `valveSuccessAngle` (so `prev_episode_successes`
  / `extras["successes"]` stay meaningful). Fill `self.rewards_episode` keys
  (`raw_rot_rew`, `rot_rew`, `contact_rew`, `fingertip_delta_rew`,
  `kuka_actions_penalty`, `allegro_actions_penalty`, `bonus_rew`) and
  `extras["episode_cumulative"]`, `extras["valve_rotation_mean"]`,
  `extras["success_rate"]` (fraction of envs reset this step that had
  succeeded), `extras["first_contact_step_mean"]`.
* `_compute_resets`: base rule set (fall check is harmless) — keep.
* Observation layout unchanged: `obs = [base_full_state(117) | taxels(1104)]`,
  `num_observations = 1221`, `num_actions = 23`. Expose
  `self.proprio_dim = 46` and `get_proprio(obs) = obs[:, :46]`,
  `get_taxels(obs) = obs[:, 117:117+1104].view(N, 368, 3)` as static helpers
  (module-level functions `split_obs(obs, base_full_state_size)`).
* Jacobian helper: `get_palm_jacobian() -> Tensor (N, 6, 7)` (acquire lazily:
  `gym.acquire_jacobian_tensor(sim, "allegro")`, wrapped shape
  `(N, num_bodies-1, 6, num_dofs)`; row = `allegro_palm_handle - 1`
  (fixed-base convention), columns `0:7`), refreshing with
  `gym.refresh_jacobian_tensors(sim)` each call. Also expose
  `palm_center_pos (N,3)`, `_palm_rot (N,4)` (already in the base) and
  `wheel_center_pos (N,3)` = `object_pos`.
* Camera support: if `cfg.env.enableCameraSensors` is true the base `VecTask`
  keeps `graphics_device_id`; nothing else to do in the env (cameras are created
  by `record_demo.py`).

### 2.4 Scripted policy — `predictor_pipeline/scripted.py`

```python
class ScriptedValvePolicy:
    def __init__(self, env, mode="collect", seed=0, cfg: Optional[dict]=None)
    def reset(self, env_ids: Tensor) -> None          # re-sample per-env params
    def act(self, obs: Tensor) -> Tensor              # (N,23) in [-1,1]
    phase: Tensor (N,) long   # 0 reach, 1 insert, 2 grasp, 3 rotate, 4 perturb/regrasp
```
* Differential IK on the KUKA (7 DOF) using `env.get_palm_jacobian()`:
  `dpose = [p_target - palm_center_pos, orientation_error(q_target, palm_rot)]`,
  `u = J^T (J J^T + λ² I)^-1 dpose` (λ = 0.05), arm action =
  `clip(k * u / (env.hand_dof_speed_scale * env.dt), -1, 1)` with `k=1.0`.
  Orientation target = the default-pose palm orientation (keep the hand level,
  fingers along -y) except during ROTATE.
* Phase logic (per env, time-based with per-env random durations in collect mode):
  0 REACH: pre-grasp target = wheel_center + `pregraspOffset` (default
  `(0, +0.12, +0.035)` i.e. 12 cm in front of the wheel plane, slightly above
  the axis) + per-env noise (`±0.02`), fingers open
  (`open_cfg`); -> 1 when `|err| < 0.015` or after 90 steps.
  1 INSERT: target = wheel_center + `graspOffset` (default `(0, +0.045, +0.03)`),
  fingers still open; -> 2 when `|err| < 0.012` or after 60 steps.
  2 GRASP: hold the arm target, hand targets -> `grasp_cfg` ramped over 20
  steps; -> 3 after 30 steps.
  3 ROTATE: arm action = zeros except joint 7 = `rollCmd` (default `-0.35`
  in eval mode; in collect mode `sign ~ {+1,-1}` with p(-1)=0.75 and magnitude
  `U(0.15, 0.6)`), hand targets = `grasp_cfg` (+ small noise in collect mode);
  lasts until the episode ends in eval mode; in collect mode -> 4 after
  `U(40, 120)` steps.
  4 PERTURB (collect only): random Gaussian action noise (`σ_arm=0.15`,
  `σ_hand=0.25`) added to the ROTATE action for `U(20, 60)` steps, then
  optionally re-open fingers (p=0.3, 20 steps) and go back to 2.
  Collect mode also adds persistent per-episode noise to all phase targets
  (grasp offset `±0.02` m, hand config `±0.15`) and with p=0.15 per episode
  uses a fully random policy (uniform actions) for the whole episode so the
  replay buffer covers free-space / no-contact dynamics.
* Hand configs in normalised action space (finger joint order
  index[0..3], middle[0..3], ring[0..3], thumb[0..3]); initial guesses — the
  env agent tunes them in `smoke_test_valve.py`:
  `open_cfg = [0,-0.8,-0.8,-0.8]*3 + [1.0,-0.6,-0.6,-0.6]`,
  `grasp_cfg = [0,0.55,0.65,0.65]*3 + [1.0,0.3,0.6,0.6]`.
* `mode="eval"` is deterministic given the seed (used as the scripted baseline).

### 2.5 PPO baseline

`python isaacgymenvs/train.py task=AllegroKukaXelaValve train=AllegroKukaXelaValvePPO
headless=True num_envs=4096 max_iterations=3000 experiment=valve_ppo` must run
(rl_games). Observations for the policy are the standard
`[base_state | taxels]` (no valve angle in obs: tactile+proprio policy, privileged
reward only, DexTouch-style).

### 2.6 Acceptance test — `smoke_test_valve.py` (GPU)

`python smoke_test_valve.py --num_envs 16 --steps 300` must:
1. build the env (`isaacgymenvs.make(task="AllegroKukaXelaValve", ...)`), print
   obs/state/action sizes (1221 / 1221 / 23) and the valve DOF count (1);
2. verify per-env valve positions differ and reset re-randomises the angle;
3. run `ScriptedValvePolicy(mode="eval")` for 300 steps and assert
   `in_contact` becomes true in ≥ 90 % of envs and `valve_rotation ≥ 0.785`
   (45°) in ≥ 70 % of envs; print mean rotation, mean first-contact step;
4. verify `get_palm_jacobian()` shape `(N,6,7)` and that one IK step reduces
   the pose error;
5. run 60 steps of uniform-random actions and check nothing NaNs and the valve
   does not spin by itself (|Δangle| < 0.05 rad when no contact).
Print `SMOKE TEST PASSED`.

## 3. S1 — data collection (`predictor_pipeline/collect_valve_data.py`)

Valve-specific collector in its own module. The original cube/reorientation
collector `predictor_pipeline/collect_data.py` (`(z_t, a_t, z_{t+1}, done)`
shards for `AllegroKukaXela`) is left untouched and independent; the valve
collector requires a valve env (`valve_angle`, `valve_rotation`, `contact_mag`,
`get_palm_jacobian`) and keeps the `HybridDataCollector` class name.

CLI: `--task AllegroKukaXelaValve --num_envs 2048 --total_steps 1200
--shard_steps 100 --out_dir $TACJEPA_WORK/data/valve --seed 42 --device cuda:0
--policy scripted|random|mixed` (default `mixed` = scripted collect mode which
already includes 15 % random episodes); always headless.

Per control step `t` the collector records the observation *before* the
action (`obs_t`), the action `a_t`, and `done_t` returned by `env.step(a_t)`.
Shard `shard_{k:05d}.npz` (time-major, `T = shard_steps`, `N = num_envs`):

| key | dtype | shape | meaning |
|---|---|---|---|
| `taxels` | float16 | `[T, N, 368, 3]` | taxel block of `obs_t` |
| `taxels_prev` | float16 | `[9, N, 368, 3]` | the 9 frames preceding the shard (zeros for the first shard) |
| `proprio` | float32 | `[T, N, 46]` | `obs_t[:, :46]` (unscaled dof pos in [-1,1], dof vel) |
| `state` | float16 | `[T, N, 117]` | full base state (privileged, analysis only) |
| `actions` | float32 | `[T, N, 23]` | `a_t` |
| `done` | bool | `[T, N]` | episode ended with this transition (obs at t+1 is a fresh episode) |
| `episode_start` | bool | `[T, N]` | `obs_t` is the first frame of an episode |
| `z_tac` | float16 | `[T, N, 192]` | pooled Tactile-JEPA latent of the 10-frame window ending at `t` |
| `contact_mag` | float32 | `[T, N]` | `env.contact_mag` at `t` |
| `valve_angle`, `valve_rotation` | float32 | `[T, N]` | privileged, analysis/eval only |
| `phase` | int8 | `[T, N]` | scripted phase (−1 for random) |

Windows: the window for step `t` is the last 10 taxel frames of the *current
episode* (frames before `episode_start` are replaced by the first frame of the
episode, matching the live planner). The collector maintains the window on the
GPU exactly like that (`taxel_window[reset_ids] = fresh_frame.repeat(10)` on
the step **after** `done`, i.e. when `episode_start` is true).
`meta.json` in `out_dir`: `num_envs, shard_steps, num_shards, control_hz=60,
window_frames=10, taxel_shape=[368,3], proprio_dim=46, action_dim=23,
latent_tac_dim=192, task, seed, task_cfg (dict), total_transitions`.
Target run: 2048 envs × 1200 steps = 2.46 M transitions (~9 GB in float16).
The collector prints throughput and per-shard contact/rotation statistics
(fraction in contact, mean rotation) so data quality is visible in the log.

Tactile-JEPA encoder: `tactile_jepa_adapter.TactileJEPAEncoder` (frozen,
`encode(window)["pooled"]` and `["patch"]`). The adapter's `DEFAULT_TACTILE_REPO`
is now resolved from the repo layout (`<repo>/tactile`) with the env var
`TACTILE_REPO` as override; weights come from HF (`HF_HOME` on scratch,
`HF_HUB_OFFLINE=1` on compute nodes after a one-time login-node download).

## 4. Dataset access — `predictor_pipeline/data.py`

```python
class ShardIndex:            # scans out_dir, loads meta.json, memory-maps shards lazily
    shards: List[str]; T, N; episode bounds per (shard, env)
class StepPairDataset(torch.utils.data.Dataset):
    # item: dict(win_t [10,368,3] f32, win_tp1 [10,368,3], proprio_t [46], proprio_tp1 [46],
    #            action_t [23], z_tac_t [192], contact_t [], valid_pair bool)
    # only (t, t+1) pairs inside one episode (not done_t)
class SequenceDataset(torch.utils.data.Dataset):
    # item: dict(windows [L,10,368,3], proprio [L,46], actions [L,23], z_tac [L,192],
    #            contact [L], valid [L]) — contiguous within one episode and one shard
class LatentSequenceDataset:  # same as SequenceDataset but reads precomputed z [L,256]
def make_window(taxels_hist, t, episode_start_idx) -> [10,368,3]   # shared helper
def proprio_stats(index) -> (mean[46], std[46]); contact_stats(index) -> (mean, std)
```
Use numpy memmap (`np.load(..., mmap_mode="r")` does not work for npz — load
whole shards into RAM lazily with an LRU of 2 shards; shards are ~760 MB).
Workers: `num_workers=4`, pin memory.

## 5. Models — `predictor_pipeline/models.py` (pure torch, unit-testable on CPU)

Dimensions: `TOK=192` (JEPA token dim), `D_LAT=256` (general latent `z`),
`PROPRIO=46`, `ACT=23`, `N_TAXEL=368`.

```python
class LatentEncoder(nn.Module):
    # inputs: tokens [B,368,192] (frozen JEPA per-taxel), proprio [B,46] (normalised)
    # taxel tokens -> Linear(192,D) + learned pos-emb [368,D]; proprio -> MLP(46,D) + learned type-emb;
    # CLS token; pre-norm transformer depth=3, heads=4, dim D=256, mlp 4x, dropout 0.1;
    # z = LayerNorm(CLS) -> Linear(D, D_LAT)  (unnormalised; cosine similarities are computed on normalised copies)
    def forward(self, tokens, proprio) -> z [B,256]
class Readouts(nn.Module):       # heads on z (non-privileged targets)
    proprio_head: z -> 46 ; tac_head: z -> 192 (pooled JEPA latent) ; contact_head: z -> 1 (log1p(contact_mag), normalised)
class ActionConditionedProjector(nn.Module):   # CPC/InfoNCE head: g(z_t, a_t) -> 256
class LatentPredictor(nn.Module):
    # block-causal transformer over interleaved tokens [z_0, a_0, z_1, a_1, ...]
    # z_emb: Linear(256,D); a_emb: Linear(23,D); learned positional emb (max_ctx=32 steps -> 64 tokens)
    # depth=4, heads=4, D=256; output at every a_t token -> Linear(D,256) = ẑ_{t+1} (residual: ẑ_{t+1} = z_t + delta)
    def forward(self, z_seq [B,L,256], a_seq [B,L,23]) -> zhat_next [B,L,256]     # teacher forcing
    def rollout(self, z_ctx [B,C,256], a_ctx [B,C-1,23] or None, a_future [B,K,23]) -> [B,K,256]  # autoregressive, keeps last max_ctx steps
class JepaTokenizer:             # thin wrapper around TactileJEPAEncoder: windows [B,10,368,3] -> tokens [B,368,192], pooled [B,192]; fp16 autocast; no grad
def load_latent_model(ckpt_path, device) -> (LatentEncoder, Readouts, stats dict)
def load_predictor(ckpt_path, device) -> LatentPredictor
```
Checkpoint format (`torch.save(dict)`): `{"model": state_dict, "readouts": state_dict,
"projector": state_dict, "config": {...dims...}, "stats": {"proprio_mean","proprio_std","contact_mean","contact_std"}, "step": int}`
for the latent; `{"model": state_dict, "config": {...}, "latent_ckpt": path, "step": int}` for the predictor.

## 6. S2 — latent training (`train_latent.py`)

* Batch of `StepPairDataset` items, B=512. Tokens via `JepaTokenizer` (no grad).
* Loss = `InfoNCE` (symmetric, temperature 0.1, in-batch negatives):
  anchors `g(z_t, a_t)`, positives `z_{t+1}` (both L2-normalised);
  + `λ_p * MSE(proprio_head(z_t), proprio_t)` (λ_p = 1.0)
  + `λ_tac * MSE(tac_head(z_t), pooled_jepa_t)` (λ_tac = 1.0, targets standardised)
  + `λ_c * MSE(contact_head(z_t), contact_norm_t)` (λ_c = 1.0).
  (The optional `--hard_negatives` fallback was never needed — val InfoNCE accuracy
  ≥ 0.9997 without it — and was removed in 14.12.)
* AdamW lr 3e-4, wd 0.05, warmup 500, cosine to 1e-5, 15 000 steps, bf16/fp16
  autocast, grad clip 1.0. Validation every 1000 steps on the held-out shards
  (last 5 %): InfoNCE top-1 accuracy, readout R².
* Outputs: `runs/latent/<exp>/latent.pt`, `metrics.json`, tensorboard.

## 7. S2b/S3 — precompute + predictor (`precompute_latents.py`, `train_predictor.py`)

* `precompute_latents.py --latent_ckpt ... --data_dir ... --out_dir runs/latent/<exp>/latents`
  writes per shard `shard_{k:05d}_z.npz` with `z` float16 `[T,N,256]`,
  `proprio`, `actions`, `done`, `episode_start`, `contact_mag`, `valve_rotation`.
* `train_predictor.py --latent_dir ... --exp <name>`: `LatentSequenceDataset`
  with L=16 (C=4 context + K=12), B=256. Loss = `L1(ẑ_{t+1}, z_{t+1})` teacher
  forcing over all t + `λ_roll * L1(rollout from first 4 steps, z_{5..16})`
  (λ_roll = 1.0, rollout K=12). 20 000 steps, AdamW 3e-4, cosine, grad clip 1.
  Log the copy-last baseline (`L1(z_t, z_{t+1})`) and the k-step rollout error
  curve; the trained model must beat copy-last at every horizon.
* Output `runs/predictor/<exp>/predictor.pt`, `metrics.json`.

## 8. S4 — CEM planner (`cem.py`)

```python
@dataclass
class ValveObjectiveCfg: lam_rot=1.0, lam_stab=0.5, lam_explore=0.02, lam_contact=0.3, lam_action=0.01,
                         contact_thresh=0.5 (in contact_mag units), probe_steps=3, probe_roll=-0.5, target_dir=-1.0,
                         gate_rot=True,                             # 14.4
                         lam_hold=0.5, lam_loss=1.0, hold_soft=True, # 14.10 (Phase 3)
                         rot_source="auto", gate_valve_rot=False    # 14.11
@dataclass
class CEMCfg: horizon=12 (was 8, 14.10), n_samples=256, n_elites=25, n_iters=3, momentum=0.5,
              sigma_init = [0.3]*6 + [0.6] + [0.4]*16, sigma_min=0.05, context=4
class CEMValvePlanner:
    def __init__(self, latent_ckpt, predictor_ckpt, num_envs, device, obj_cfg, cem_cfg, seed)
    def reset(self, env_ids)                      # clear windows/history/plan for those envs
    def act(self, obs: Tensor) -> Tensor          # (N,23); updates taxel window + history
    def observe(self, obs, action)                # (internal) push (z_t, a_t) into context
    stats: dict  # last objective terms (means) for logging/overlays
```
Per `act`: window -> JEPA tokens -> `LatentEncoder` -> `z_t`; CEM over action
sequences `a_{t:t+H}` (Gaussian, clipped to [-1,1], mean warm-started from the
previous plan shifted by one step); every candidate is rolled out with
`LatentPredictor.rollout` from the live context; then the **standardised wrist
movement probe** (`probe_steps` actions with joint-7 = `probe_roll`, other
arm dims 0, hand dims = last planned hand action) is rolled out from the
candidate's final latent. Objective per candidate:

```
q̂_k = proprio_head(ẑ_k) ; ĉ_k = contact_head(ẑ_k) ; τ̂_k = tac_head(ẑ_k)      (k = 0..H, probe: H+1..H+P)
rot      = target_dir * (joint7(q̂_H) - joint7(q̂_0))               # wrist rotation, rad (joint7 unscaled -> rad with limits)
stab     = cos_sim(τ̂_H, τ̂_{H+P})                                  # tactile signature kept under the probe
explore  = number of k in 1..H with ĉ_k < contact_thresh before the first contact  (0 if already in contact)
contact  = Σ_{k ≥ first contact} (1 - cos_sim(τ̂_before, τ̂_k))     # τ̂_before = τ̂ at contact establishment (live if already in contact)
action   = mean ||a_k||²
J = lam_rot*rot + lam_stab*stab - lam_explore*explore - lam_contact*contact - lam_action*action
```
Elites = top `n_elites`; refit mean/std with momentum; after `n_iters` execute
`mean[0]`. All batched over envs × samples on the GPU.
`stats` must include the mean of each term for the executed plan.
Determinism: `torch.Generator` seeded per planner.

## 9. S5 — online fine-tuning (`online_finetune.py`)

Rounds `R=3`: run `CEMValvePlanner` in the env (`num_envs=256`, 300 steps)
writing shards to `data/valve_online/round_{r}` (same format as section 3),
then continue predictor training for 4 000 steps on online + offline latents
(precompute the new shards with the frozen latent encoder first), save
`predictor_online.pt`; log eval metrics per round (section 10) on 64 envs.

## 10. S6 — evaluation (`eval_valve.py`)

CLI: `--policy cem|scripted|random|ppo --num_envs 64 --max_steps 300 --seed 0
--latent_ckpt --predictor_ckpt --ppo_checkpoint --name <tag>`; runs exactly one
episode per env (ignore auto-resets after the first episode ends; stop at
`max_steps`). Metrics (JSON + markdown table printed):
`success_rate` (`valve_rotation ≥ 0.7854` within the episode), `mean_rotation_rad`,
`mean_rotation_deg`, `mean_first_contact_step` (over envs that touched),
`contact_rate`, `mean_steps_to_success` (over successes), `mean_exploration_steps`
(= `first_contact_step` over successes; this is the proposal's "number of
exploration steps"), `objective_terms` (cem only). Writes
`runs/eval/<name>.json` and appends a row to `runs/eval/summary.md`.
`--policy ppo` loads an rl_games checkpoint with `rl_games` player utilities
(`PpoPlayerContinuous`) — implement if time permits; otherwise print a clear
"not implemented" and exit 2.
Ablation flag `--zero_taxels` (CEM only): feeds zero taxel windows to the
encoder to measure how much the planner relies on touch.

## 11. S7 — demo videos (`record_demo.py`)

CLI: `--policy cem|scripted|random --num_envs 4 --steps 300 --fps 30
--out_dir $TACJEPA_WORK/videos/<name> --width 640 --height 480`.
Create the env with `cfg.task.env.enableCameraSensors=True` (the composed Hydra
config is in struct mode: wrap the assignment in `with open_dict(cfg):`), `headless=True`,
`graphics_device_id=0`, `virtual_screen_capture=False`, `force_render=False`.
One `gym.create_camera_sensor` per env (640×480, fov 60) at
`wheel_center + (0.55, 0.45, 0.35)` looking at `wheel_center + (0, 0.05, 0)`;
every 2 control steps: `gym.render_all_camera_sensors(sim)`,
`gym.get_camera_image(sim, env, cam, gymapi.IMAGE_COLOR)` -> RGBA (H,W*4).
Overlay (cv2): step, time, valve rotation (deg) + success flag, contact
magnitude, wrist angle, policy name, CEM objective terms; a right-hand panel
with the 368 taxel magnitudes as bars (patch separators) and a small 10-frame
history strip. Write H.264 mp4 via `imageio-ffmpeg` (`imageio.get_writer(...,
codec="libx264", pixelformat="yuv420p")`, fallback cv2 `mp4v`): one file per
env plus `tiled.mp4` (2×2 grid). Also save `summary.json` with per-env
rotation/success. Must work with no X display.

## 12. Slurm / orchestration (`scripts/nexus/`)

* `common.sbatch.inc` sourced by every job: `source $TACJEPA_REPO/scripts/nexus/env.sh`,
  `export HF_HUB_OFFLINE=1`, `cd $TACJEPA_REPO/manifeel-isaacgymenvs`, print
  `nvidia-smi`, `hostname`.
* Jobs (`#SBATCH --account=gamma --partition=gamma --qos=medium --gres=gpu:1
  --cpus-per-task=8 --mem=48G`, `--output=$TACJEPA_WORK/logs/%x-%j.out`):
  `smoke.sbatch` (30 min), `collect.sbatch` (6 h), `train_latent.sbatch` (4 h),
  `train_predictor.sbatch` (4 h, runs precompute first), `online.sbatch` (6 h),
  `eval.sbatch` (2 h: cem, scripted, random, cem --zero_taxels), `videos.sbatch`
  (1 h), `ppo_baseline.sbatch` (12 h).
* `run_pipeline.sh`: submits the chain with `--dependency=afterok:<prev>` and
  prints the job ids; `status.sh` tails the latest logs.

## 13. Ownership / parallel work plan

| Agent | Files | Depends on |
|---|---|---|
| A env | gen_valve_urdf.py, valve_cross.urdf, allegro_kuka_xela_valve.py, AllegroKukaXelaValve.yaml, AllegroKukaXelaValvePPO.yaml, tasks/__init__.py, predictor_pipeline/scripted.py, smoke_test_valve.py | GPU via Slurm |
| B data | predictor_pipeline/collect_valve_data.py, predictor_pipeline/data.py (+ CPU unit test with a synthetic shard) | spec only |
| C models | predictor_pipeline/models.py, train_latent.py, precompute_latents.py, train_predictor.py (+ CPU unit tests) | spec only |
| D plan | predictor_pipeline/cem.py, eval_valve.py, record_demo.py, online_finetune.py (+ CPU unit test of the CEM with a random predictor) | spec only |
| E ops | scripts/nexus/*.sbatch, run_pipeline.sh, status.sh, docs/VALVE_PIPELINE.md (how to run) | spec only |

Shared edits already done by the integrator: `tactile_jepa_adapter.py` path
fix. Nobody else touches `allegro_kuka_xela.py`, `allegro_kuka_base.py`, or
`vec_task.py`.

## 14. Integration notes — deliberate deviations from the sections above

Recorded by the integrator after the five modules were merged and validated
(CPU unit tests on the login node; GPU: `smoke_test_valve.py` acceptance,
`scripts/nexus/mini_pipeline.sh` end-to-end incl. one online round, jobs
8114596 / 8114937 / 8114938). Where this section and an earlier section
disagree, the code follows this section.

### 14.1 Env / scripted policy (section 2)

* Entry points: `python -m isaacgymenvs.tasks.allegro_kuka.predictor_pipeline.<module>`
  works (section 0) because `isaacgymenvs/tasks/__init__.py` now imports
  `isaacgym` before the task modules. The sbatch scripts call the same modules
  by file path (`python isaacgymenvs/tasks/allegro_kuka/predictor_pipeline/<module>.py`);
  both forms are equivalent.
* Task cfg (`AllegroKukaXelaValve.yaml`): `valvePos: [0.0, -0.22, 0.675]`
  (2 cm further out than 2.2 so the post clears the table), `spokeLength: 0.09`
  (not 0.05: the extended fingertips sit 4.6–6.9 cm from the roll axis),
  `hubLength 0.035`, `spokeThickness 0.012`, `valveMass 0.25`; the support
  post stands `axleLength = 0.10` m *behind* the wheel plane, connected by an
  axle (a post directly under the hub blocks the finger orbit).
  `valveTargetDirection: +1.0` (section 2.3 said −1.0): verified in the smoke
  test, negative joint-7 commands rotate the hand about −y and produce
  **positive** wheel angles, so +1 makes the scripted policy's
  `valve_rotation` positive. `valveJointDriveMode: none` (DOF_MODE_NONE; PhysX
  still applies the DOF damping — spin-down check in the smoke test).
  `taxelForceScale: 0.1` (base task 0.02; 5 N -> 0.46 after tanh),
  `resetDofPosRandomIntervalArm: 0.05`, `kukaStiffness/kukaDamping: 400/40`
  (base 40/5; needed for crisp differential-IK tracking), `handOverrideInertia: True`.
* Hand actor collision filter is `1` (base task −1 = "no mask"): the XELA patch
  boxes otherwise self-collide with neighbouring phalanges (thousands of N at
  rest). The hand asset is loaded with `override_inertia=True` because the
  Allegro finger links 1–3 in `kuka_allegro_xela.urdf` have invalid inertia
  tensors. Both also affect the untouched base `AllegroKukaXela` env (open issue).
* Extra env attributes beyond 2.3: `dof_names`, `hand_body_names`,
  `valve_handles`, `valve_positions(_np)`, `valve_dof_index == 23`,
  `valve_actor_indices`, `valve_wheel_body_ids`, `valve_urdf_path`,
  `valve_params`, `contact_threshold`, `valve_target_direction`; extras
  `contact_rate`, `first_contact_step_mean` (−1 if none), `success_rate` over
  the envs reset this step. `first_contact_step` / `success_step` are
  `progress_buf` values (1 = first observation of an episode). `valve_angle`
  is unwrapped by accumulating wrapped per-step deltas.
* Scripted policy (2.4): offsets are palm-centre targets relative to the hub,
  `pregrasp_offset (0.014, 0.21, −0.014)`, `grasp_offset (0.014, 0.11, −0.014)`;
  hand configs `OPEN = [0,−0.8,−0.8,−0.8 | 0,0.9,0.9,0.9 | 0,−0.8,−0.8,−0.8 | 1,0.5,0.5,0.5]`,
  `GRASP = [0,−0.6,−0.1,0.3 | 0,0.9,0.9,0.9 | 0,−0.6,−0.1,0.3 | 1,0.5,0.5,0.5]`
  (index/ring are the pegs between the spokes, middle stays curled, thumb
  parked), mapped to the env DOF order by name. IK: same damped-least-squares
  formula with the link-7 Jacobian shifted to the palm centre, the step scaled
  to |u|max <= 0.05 rad, and the arm action computed relative to
  `env.prev_targets` (`(q_arm + u − prev_targets) / (dofSpeedScale·dt)`), not
  from `u` alone. Extra API: `ik_arm_action`, `phase_counts()`, `params`,
  `pos_err/rot_err`, `last_actions`. Train cfg: `minibatch_size =
  min(16384, numEnvs·16)` (power-of-two env counts), `train_dir =
  ${TACJEPA_WORK}/runs`. `isaacgymenvs/utils/wandb_utils.py` was added
  (upstream observer, lazily imports wandb) because `train.py` imports it.

* Valve joint damping/friction sweep (job 8115892, 16 envs × 300 steps,
  scripted eval policy): damping 0.1/0.3/0.6/1.0 N·m·s/rad gave mean max
  rotation 280/222/159/117 deg, success 1.0/1.0/0.94/0.75 and in-contact
  fraction during ROTATE 0.34/0.30/0.45/0.39; joint friction 0.02 vs 0.10 made
  no difference at all; `contactThreshold` 0.2 raised the ROTATE in-contact
  fraction only to 0.40. The spec values (0.1 / 0.02 / 0.5) are kept. The low
  tactile coverage during rotation (index finger and palm are the only
  sensorised contacts; ring pushes with its dorsal side) is therefore a
  grasp-geometry property, not a physics-parameter one.

### 14.2 Data (sections 3–4)

* `done_t` means "the env was reset at the beginning of `step(a_t)`" (=
  `reset_buf` returned by step t−1), so `obs_{t+1}` is a fresh first frame and
  `episode_start_{t+1} = done_t`; the action on a `done_t` row is never a
  valid transition. The first recorded frame of every env has
  `episode_start = True` (a warm-up zero-action step performs the initial
  reset; `VecTask.reset()` in this fork does not step).
* Signatures: `ShardIndex(data_dir, shards=None, cache_size=2, latent=False)`,
  `index.split(val_frac) -> (train_index, val_index)`, `index.subset(ids)`,
  `StepPairDataset(index, include_invalid=False)`, `SequenceDataset(index, seq_len, stride)`,
  `LatentSequenceDataset(latent_dir_or_index, seq_len, stride)`,
  `ShardGroupedSampler(dataset, shuffle, seed)` (+ `set_epoch`). Items carry
  `valve_rotation_t`/`phase_t` (pairs) and `valve_rotation`/`phase`
  (sequences) in addition to section 4. `StepPairDataset` skips the last row of
  a shard (successor in the next shard). `valid[L−1]` of sequences is always False.
* Extra meta keys: `shard_lengths` (last shard may be shorter), `state_dim`,
  `policy`, `contact_threshold`, `encoder`, `encode_fp16`,
  `encoder_input_scale` (CLI default 100 — the spec's 1.0 leaves the sim
  latents constant to fp16 resolution, see 14.3), `created`, `complete` (shards written before
  14.12 also carry `has_valve`).
  Shards are uncompressed npz written atomically; the collector refuses a
  non-empty `out_dir` without `--overwrite`.
* `phase` values: scripted −1..4, CEM planner 5 (explore) / 6 (in contact),
  random / PPO −1.

### 14.3 Models / training (sections 5–7)

* Extra module `train_common.py` (seeding, warmup+cosine LR, autocast bundle,
  logging, loaders). Checkpoint `stats` is a superset of the spec:
  `proprio_mean/std [46]`, `contact_mean/std` (stats of `log1p(contact_mag)`),
  plus `tac_mean/std [192]` (standardisation of the pooled JEPA latent).
  `load_latent_model` returns stats as float32 tensors on `device`.
* Predictor: a learned z/a type embedding is added to the positional
  embedding and the output head is zero-initialised (untrained model ==
  copy-last). `rollout(..., return_state=True)` + `continue_rollout(state, a)`
  exist for the probe continuation (equal to concatenating plan + probe actions).
* CLI defaults: `train_latent --exp latent_v1`, `train_predictor --exp pred_v1`
  / `--latent_exp latent_v1`; the sbatch stages pass `--exp $EXP` (default
  `v1`) explicitly for both. `train_predictor` accepts several `--latent_dir`
  and `--init_ckpt` / `--out_name` for online fine-tuning.
* Tactile-JEPA input gain: `models.JepaTokenizer(input_scale=...)` multiplies
  the taxel window before the frozen encoder. Tactile-JEPA normalises with the
  real XELA statistics (std ≈ 93/100/109 raw units per axis) whereas the sim
  taxels are tanh-bounded to [−1, 1]; on 96 valve-shard windows the pooled
  latent's per-dimension std across samples was 2.1e-4 at gain 1 (0.5 fp16
  quanta; max pairwise L2 0.014), 1.4e-2 at gain 100 (33 quanta; max pairwise
  0.81; high/low-contact separation ratio 0.89) and 2.2e-2 at gain 300. The
  production gain is 100 (`ENCODER_INPUT_SCALE` in `stages.inc`, collector CLI
  default): the collector records it in `meta.json`, `train_latent` stores it
  as the top-level key `encoder_input_scale` of `latent.pt`/`last.pt`
  (`models.checkpoint_input_scale`), and `precompute_latents`, `CEMValvePlanner`
  (hence eval/videos) and `online_finetune`'s collect worker take it from the
  checkpoint, so the live tokens match the training tokens. Mismatches are
  reported as warnings, never silently mixed.

### 14.4 Planner / eval / video / online (sections 8–11)

* `CEMCfg` has two extra fields `max_batch=16384` (sequences per predictor
  forward) and `warm_start=True`; `cfg_from_json` builds either config from
  the `--obj_cfg` / `--cem_cfg` JSON flags. `cem.py` is pure torch (no Isaac
  Gym import).
* Objective choices left open by section 8: `q_0 = proprio_head(z_t)`;
  `tau_before` for envs already in contact is `tac_head(z_t)`; the contact term
  sums over the planned steps 1..H only (probe steps feed `stab`); `explore`
  = index of the first predicted contact (H if none, 0 if live contact);
  the current mean is always candidate 0; std is reset to `sigma_init` every
  step and the mean warm-started by a one-step shift. eval/record set
  `contact_thresh = env.contact_threshold` unless `--obj_cfg` is given.
* `eval_valve.py` extra flags: `--task`, `--device`, `--work_dir`,
  `--out_dir`, `--obj_cfg`, `--cem_cfg`,
  `--override`, `--log_every`; extra metrics `mean_max_rotation_rad`,
  `mean_contact_steps`, `mean_episode_len`, `episodes_finished`, `per_env`,
  `policy_stats`, `policy_config`, `successes_without_contact` (successes whose taxels never
  crossed the contact threshold; `mean_exploration_steps` averages only over successes that
  touched). Steps are counted like `progress_buf`.
  Uniform-random episodes can end early through the base-class reset rule
  (fingertips > 1.5 m from the object); such episodes count as finished.
* `record_demo.py` extra flags: `--task`, `--render_every` (2), `--fov`,
  `--cam_offset`, `--name`, `--device`, CEM flags, `--override`. Frame =
  camera RGB + 280 px tactile panel (920x480 by default).
* `online_finetune.py`: driver (`--stage driver`, default) that runs collect
  (own worker process `--stage collect`), `precompute_latents.py`,
  `train_predictor.py --init_ckpt ... --out_name predictor_online.pt` (4000
  steps, lr 1e-4, warmup 100) and `eval_valve.py` per round via subprocesses;
  `--dry_run` prints the commands. Final checkpoint copied to
  `runs/predictor/<pred_exp>/predictor_online.pt`.

* Planner changes after the first production CEM evaluation (job 8122758, 64
  envs, offline predictor v1): the pure spec-8 planner never found the wheel
  (0 % success, 3 % contact, 57 of 64 episodes ended by the far-from-object
  reset within 50 steps) because the un-gated `rot` term (predicted wrist
  rotation, ~1.8–3.3 per plan) dwarfs the `explore` penalty (0.02 × 8) and the
  8-step horizon (0.13 s) cannot see the ~1 s reach/insert motion. Two changes:
  (1) `ValveObjectiveCfg.gate_rot = True` multiplies `rot` by the fraction of
  plan steps with predicted contact, so free spinning earns nothing; (2) an
  optional approach prior (`CEMValvePlanner(approach_policy=...)`, CLI
  `--approach scripted|none` on eval_valve/record_demo/online_finetune, default
  `scripted`): `ScriptedValvePolicy(mode="eval")` driven by the NOMINAL valve
  position (`eval_valve.NominalValveEnv`, no per-env placement noise) executes
  reach/insert/grasp until the env's first tactile contact (or its phase
  reaches ROTATE), then CEM takes over with its plan mean warm-started from the
  last prior action. `phase` during the prior = scripted phases 0–2, afterwards
  5/6; stats gain `approach_frac` and `handover_step_mean`. The eval stage adds
  the row `cem_<EXP>_noapproach` (pure planner) for the exploration-steps
  comparison. The online stage uses the cheaper `ONLINE_CEM_CFG`
  (128 samples × 2 iterations) because the full CEM costs ~4 s/step for 64 envs
  on an RTX A4000.
* Planner variant checks with the v1 predictor (16 envs × 300 steps, seed 0
  unless noted; jobs 8124544 / 8124722 / 8125238; JSONs in
  `tmp/planner/eval/`): hard gate on rot + stab (default) 6/16 successes, mean
  max rotation 0.84 rad (seed 1: 6/16, 0.48 rad); hard gate on rot only 4/16,
  0.48 rad; soft gate 3/16, 0.54 rad; soft gate + contact_thresh 0.25 4/16,
  0.47 rad; halved arm/hand sigma 2/16; lam_contact 1.0 3/16; lam_rot 2 /
  lam_stab 0.25 3/16; no approach prior 0/16 (no contact at all); zero taxels
  0/16. In every variant the hand holds the wheel for only ~15–28 of the ~230
  post-hand-over steps (in-contact fraction < 10 %): the v1 predictor, trained
  on data where touch is silent for two thirds of the rotation, cannot keep a
  grasp it cannot feel. The sensorised grasp (14.6) and a re-collection are the
  intended fix; the online rounds fine-tune the predictor on these CEM
  trajectories in the meantime.

### 14.5 Slurm (section 12)

* `smoke.sbatch` is `smoke_valve.sbatch` (`smoke_base.sbatch` covers the
  pre-existing base checks). Every sbatch script sources `stages.inc`, which
  holds one `stage_*` function per stage with env-var-overridable sizes
  (`EXP`, `COLLECT_NUM_ENVS`, ... , `<STAGE>_EXTRA_ARGS`, see
  `docs/VALVE_PIPELINE.md`). `#SBATCH --output` is the hard-coded production
  path (sbatch does not expand `$TACJEPA_WORK`); `run_pipeline.sh` passes
  `--output` explicitly and supports `--dry-run --skip-online --from --to
  --after --with-ppo --exp`. `mini_pipeline.sh` runs the whole chain with
  tiny sizes in one job and prints `MINI PIPELINE PASSED`.
* `eval`/`videos` use `predictor_online.pt` when it exists (else
  `predictor.pt`); eval names `cem_<EXP>`, `scripted`, `random`,
  `cem_<EXP>_zero_taxels`, `cem_<EXP>_offline`, `ppo`.

### 14.6 Sensorised grasp (scripted policy v2: palm-pad press)

Problem (measured with the per-body contact diagnostic added to `smoke_test_valve.py`,
16 envs x 300 steps, job 8124866): with the peg grasp of 14.1 the wheel turned
(success 1.0, 5.1 rad) but the taxels were silent on 63 % of the ROTATE steps
(in_contact 0.37, mean `contact_mag` 1.1) and only **29 %** of the hand-wheel
contact force was carried by XELA patch bodies (index 4.4 N, ring 0.9 N, palm 7.7 N
per env-step) -- the rest sat on bare finger links (`index_link_2` 14.2 N,
`ring_link_2` 6.8 N, `index_link_3` 5.8 N, ...). Forces on bare link meshes never
reach the taxels, so the data was mostly "wheel turns, touch reads 0".

**Patch geometry facts** (convex-hull analysis of the hand asset; PhysX uses
convex hulls for mesh collisions, `scratchpad` scripts `fk_tool.py`/`pinch_search.py`):
* The 11 phalanx patches (`link_*_4x4`) are 6 mm plates *inside* the phalanx
  hulls, offset 9 mm sideways; only a 2.2 mm strip protrudes on the palmar side.
  The knuckle pads (`link_1B/5B/9B`) hang 2.7 cm below the MCP joints, fully
  exposed, facing along the finger.
* The 4 fingertip patches (`*aftc`) are 8 mm "fins" in the finger's sagittal
  plane that protrude ~1 cm beyond the fingertip hull on the palmar *and* dorsal
  side (their sensing normal points sideways).
* The 3 palm patches (`ahr_palm_*`) float 1.7 cm below the palm hull, fully
  exposed (5.2 x 3.2 cm); `ahr_palm_3` reaches furthest along the approach axis
  (front edge at d = 0.253 m from the `iiwa7_link_7` origin, 3.5 cm from the
  wrist-roll axis, 54.7 deg below the index->ring line).
* Hand frame used below: d = along the wrist-roll axis toward the wheel,
  v = palmar (down), h = sideways toward the index/thumb. With the roll axis on
  the hub, the palm hull (d <= 0.195, above the axis) and the palm pads
  (d <= 0.253, below the axis) sweep spokes unless the wheel plane is at
  d >= 0.26, and the thumb tip never gets beyond d = 0.18.

**Strategies evaluated** (all with the roll axis exactly on the wheel axis, the
hand rolled with the privileged `valve_angle` so a spoke lies on the contact
surface, and the diagnostics of `smoke_test_valve.py`; 16 envs x 300 steps):

| strategy | success | rot (rad) | first contact | ROTATE in_contact | contact_mag | sensorised share | notes |
|---|---|---|---|---|---|---|---|
| (0) peg (14.1, before) | 1.00 | 5.07 | 61 | 0.366 | 1.14 | 0.289 | bare `index/ring_link_2/3` 32 N; forearm on the table 46 N |
| (a) thumb-index pinch | -- | -- | -- | -- | -- | -- | infeasible: thumb tip reaches d <= 0.18 only, wheel plane must be at d >= 0.26 |
| (b) two fingertip fins ("fins" preset, jobs 8125054/8125368) | 1.00 | 5.0-6.0 | 89-91 | 0.59-0.78 | 2.4-2.8 | 0.48-0.51 | fin dorsal edges press 2 opposite spokes axially; the tangential drag (2-5 N at an 11.5 cm lever) exceeds the 0.35 N m MCP/PIP motors: the index extends to its joint limit, the ring folds and slides onto bare `ring_link_2/3` |
| (b') single locked index fin | 1.00 | 5.17 | 87 | 0.61 | 1.42 | 0.78 | MCP/PIP at the extension limits; weak press (contact above the knuckle line) |
| (c) palm-pad edge press, valve y=-0.22 (job 8125472) | 0.75 | 3.68 | 128 | 0.93 | 5.1 | 1.000 | arm at the edge of its reach (link-7 origin 0.83 m from the shoulder): 2-3 cm control-point error, 72-step INSERT |
| **(c) palm-pad edge press, valve y=-0.18 (final)** | **1.00** | **5.21** | **98** | **1.000** | **5.8** | **0.999** | no bare-link force, no arm-table contact, hand bodies >= 2.4 cm above the table |
| (c) palm-pad edge press, valve y=-0.16 | 1.00 | 5.26 | 95 | 0.97 | 5.6 | 1.000 | equivalent; -0.18 keeps the valve closest to the original placement |

**Final strategy (`preset="palm"`, the new default of `ScriptedValvePolicy`):**
all four fingers are curled away under the palm (nothing but the palm pads gets
within 5 cm of the wheel plane), the IK controls the `iiwa7_link_7` origin (on the
roll axis, so the target does not orbit while rolling) to `hub + (0, 0.259, 0)`
with the roll axis levelled onto the wheel axis (`level_wrist`, 6 deg pitch
correction of the default palm orientation), joint 7 is rolled during REACH to
`roll = valve_angle - 54.7 deg (mod 90 deg)` so a spoke lies on the `ahr_palm_3`
front edge, INSERT brings the pad edge onto the spoke's near face, GRASP ramps an
axial press of `press_depth = 0.02` m (the arm pushes with ~25-50 N, resisted by
the valve axle, carried entirely by the patch body) and ROTATE advances the roll
target about the wheel axis (`roll_cmd` -0.3 -> 0.05 rad/step); the wheel follows
by friction (needed tangential force ~8 N << mu N). Collect mode keeps all the
randomisation of 2.4 (random episodes, target/hand noise, perturbation; a re-open
now retreats to the pre-grasp target and re-aligns). Implementation details that
were necessary: (i) the joint-7 roll target *integrates* (rate-limited velocity
command) -- a target tied to the measured angle caps the roll at K/D x 0.05 rad =
0.5 rad/s and, once the target ran > pi ahead, the wrapped error reversed the
roll; (ii) the IK step is multiplied by `press_gain` from GRASP on (the step is the
PD lead, i.e. the force the arm can exert when blocked); (iii) joints 1..6 are
biased in the IK null space toward an elbow-up reference pose (`ELBOW_UP_POSE`,
found by a null-space walk with the link-7 pose fixed) because `iiwa7_link_5`
otherwise rests on the table edge with 20-80 N (also in the old peg grasp).

**Cfg change:** `AllegroKukaXelaValve.yaml` `valvePos: [0, -0.18, 0.675]` (was
-0.22): the palm-pad geometry puts the link-7 origin 0.259 m in front of the hub,
at the reach limit of the KUKA for y = -0.22. The support post (0.10 m behind the
wheel) still clears the table edge (y = -0.20) by 5 cm (3 cm with the placement
noise). Observation layout (1221 = 117 + 1104), `num_actions` 23, the URDF and
all other cfg values are unchanged. The old grasp is available as
`preset="peg"` (it adapts to the new placement: offsets are hub-relative).

**New measurements / acceptance checks in `smoke_test_valve.py`:** during
ROTATE the per-body net contact force (`env.contact_force_net`) is accumulated
and grouped into XELA patch bodies by hand part, bare hand links by name, arm
links and non-hand bodies (valve, table); printed as a table with the
*sensorised share* = patch / (patch + bare). JSON keys
`rotate_sensorised_share`, `rotate_patch_force_by_part`,
`rotate_bare_link_force_by_body`, `rotate_arm_force_by_body`,
`rotate_contact_mag_mean`, `rotate_align_err_deg_mean`, `hand_min_z`, and for
`--collect_steps` `collect_sensorised_share`, `collect_rotate_contact_frac`.
Checks (CLI thresholds): `--rotate_contact_frac 0.85`, `--sensorised_share 0.85`,
`--rotate_contact_mag 2.0`, plus "hand bodies stay above the table top"; the
canonical `python smoke_test_valve.py --num_envs 16 --steps 300` must pass.
The test also prints the contact-line-vs-nearest-spoke angle and the per-axis
control-point error at ROTATE entry.

**Final acceptance (job 8125517, `tmp/grasp/final/`):**
`python smoke_test_valve.py --num_envs 16 --steps 300 --collect_steps 300` ->
`SMOKE TEST PASSED`: success 16/16, mean max rotation 5.21 rad (298 deg), first
contact step 98, ROTATE in_contact 1.000, mean contact_mag 5.76, sensorised share
0.999 (palm patches 141 N per env-step, bare `palm_link` 0.13 N, arm links 0),
lowest hand body z 0.554 (table top 0.530). 64 envs: `SMOKE TEST PASSED`, success
62/64 (0.969), 4.89 rad, first contact 102, in_contact 0.979, contact_mag 5.47,
share 0.980. Collect mode (16 envs x 300 steps, 11.5 % random episodes, phase
mix reach 17 / insert 18 / grasp 13 / rotate 26 / perturb 15 %): in_contact on
0.434 of all env-steps (the 0.50 target is missed because the first episode's
~100-step approach and the random episodes take ~45 % of a 300-step window),
0.841 of the ROTATE/PERTURB env-steps, sensorised share 0.875 over all steps,
2.35 rad at episode end (56 % of episodes >= 45 deg). A faster approach (pre-grasp
3 cm closer, larger IK steps; job 8125602) raised the collect fraction only to
0.46-0.49 and cost eval quality (in_contact 0.83-0.89, harder impacts), so the
timing was kept. Demo (`videos/demo_scripted_sensorised`, seed 7, 4 envs): 3/4
success, +238/+301/+316 deg with the tactile panel active throughout, env 2 is the
failure mode below (-53 deg).

**Open issues.** (i) While the press builds up the arm settles laterally under
load (~0.5-0.8 cm, PD compliance) and drags the spoke by friction: in ~half of
the envs the wheel is pushed ~18 deg backwards so the spoke sits at the trailing
end of the 3.2 cm pad strip; drive and contact persist, but in 1-3 of 32 envs
(the same env indices for a given seed, e.g. env 22) the spoke slides off the
strip and the episode fails (3-6 % failures). Lighter/slower presses (0.010-0.015
m, 30-step ramp; job 8125759) do not change this; a press depth of 0.03 m starts
to touch `middle_link_1`. The failures are tied to the per-env valve placement:
every failing env (16, 22, 24, 49 across seeds 3/42) has its valve 1.8-2.9 cm
*below* nominal (`valvePosNoise` z is +-3 cm), and with the placement noise
switched off 32/32 envs succeed at both seeds (job 8125823). Raising the nominal
hub height by ~1-2 cm or shrinking the z noise would remove them. (ii) Joint-7 travel limits one episode to ~5 rad of
rotation (alignment uses up to 55 deg of it). (iii) Only one patch (24 taxels) is
loaded and the force is high (contact_mag 5-6, taxels near tanh saturation), so
`taxelForceScale` could be lowered if the learned models need a wider dynamic
range. (iv) The pad edge tolerates ~1.5 cm of hub-position error; the CEM approach
prior in `eval_valve.py` uses the *nominal* valve position (`NominalValveEnv`,
placement noise up to 3 cm), so its reach/insert prior will miss the spoke more
often than the privileged data-collection policy.

### 14.7 Finger patch placement fix (Phase 1 of the finger-front grasp plan)

`gen_xela_urdf.py` placed every patch with `rpy = 0`, so the box's thin axis
(the sensing normal, patch-local z) pointed along the phalanx joint axis, i.e.
sideways: the 11 phalanx plates sat inside the finger hulls (2.2 mm palmar
strip exposed) and the 4 fingertip patches stood up as fins in the sagittal
plane. Front-of-finger contacts therefore landed on bare link meshes (14.6).
Convex-hull extents of the Allegro collision meshes in the link frames show the
palmar face of every phalanx at y = +0.0098 (dorsal motor bump at y = −0.0147),
fingertip hulls at y = +0.0085 / +0.0096 (thumb), and the thumb's proximal link
with its palmar face at y = −0.0098 (its chain is rotated). The generator now
has an explicit `FINGER_PATCH_POSE` table: each finger/thumb patch is a plate on
the palmar face (`rpy = (−π/2, 0, 0)` → patch +z = link +y; `(+π/2, 0, 0)` for
the thumb proximal link), centred 1 mm outside the hull so 4 mm of the 6 mm
plate (5 mm of the 8 mm fingertip plate) protrude; fingertip plates are
30 × 22 mm flush with the tip end; knuckle pads (link_1B/5B/9B) and the three
palm pads are unchanged (the palm pads still float 1.7 cm below the palm hull —
a separate decision, since the v2 palm-press policy depends on it). The
observation layout, taxel order and `num_actions` are unchanged; the hand
self-collision filter makes the plates invisible to the hand itself.

Evidence (`smoke_test_finger_contact.py`, 8 envs, jobs 8152354/8152436/
finger-final): finger pads pressed flat on the table → sensorised share 1.000
with taxels active on index/middle/ring (contact_mag 0.8, in_contact 0.91);
peg grasp (index pushes a spoke with its front): index-finger sensorised share
0.69 → 0.88, index bare-link force 3.4–5.0 N → 0.8 N; the ring finger, which
pushes with its back, stays blind in both (no dorsal sensor exists). The old
"fins" preset pressed the dorsal edge of the fin artefact and drops from 0.50
to 0.03 — it is obsolete. The v2 palm-press smoke test still passes with the
new URDF (share 1.000, 16/16 success, job 8152215). Acceptance:
`python smoke_test_finger_contact.py --num_envs 8` (table_pads share ≥ 0.85
and peg index-finger share ≥ 0.80; the old placement fails the second check).

### 14.8 Touch-triggered finger-front grasp (Phase 2 of the finger-front grasp plan)

**Goal.** Replace the v2 palm-pad press (14.6) by a human-like grasp whose
contacts are the *fronts* of the fingers (the palmar XELA plates of 14.7), whose
closing is triggered by the env's tactile flag instead of a timer, and which
produces repeated touch -> close -> push -> release transitions for the data.
Implemented as the new default preset `"fingers"` of `ScriptedValvePolicy`
(`strategy="fingers"` code path; `"palm"` and `"peg"` keep the legacy path with
their old values restored through `_LEGACY_BASE`; `"fins"` is obsolete -- it
pressed the dorsal edge of the fin artefact removed in 14.7 -- and now warns).

**Geometry (FK of `kuka_allegro_xela.urdf`, hand frame of 14.6: h = sideways
toward the index, v = palmar, d = along the wrist-roll axis toward the wheel; all
relative to the `iiwa7_link_7` origin; `scratchpad/geom_fingers.py`).** With
straight fingers the finger axes pass almost through the roll axis (v = -0.0025)
and every palmar pad surface lies at v = +0.011; index / middle / ring medial
pads (`link_2/6/10_4x4`) at h = [0.050, 0.076] / [0.000, 0.024] / [-0.053,
-0.027], d = [0.264, 0.294]; fingertip pads at d = [0.301, 0.335]; the hull
strips around the PIP (d = 0.244-0.264) and DIP (d = 0.292-0.301) joints carry
no plate. The Allegro `*_joint_0` of this URDF is a twist about the finger's own
long axis (it tilts the pad normal, it does not abduct), so the ~5 cm finger
pitch is fixed. A spoke's near-tangential ("top") face is 0.006 m from the hub
axis while the hub cylinder (r = 0.02, 0.035 m long) is 0.014 m prouder, so with
one finger pad flat on a spoke face the neighbouring finger is always over the
hub cylinder: only ONE finger can push a spoke with its front, the next one lands
on the hub, the third has to be lifted; and whichever side the hub is on, the
spoke pointing away from the pusher passes between two fingers (0.7-1.3 cm gaps
for `hub_offset_h = -0.009`; -0.005 collides with the middle, -0.018 with the
ring). The policy therefore places the hub at `(h, v) = (hub_offset_h,
hub_offset_v) = (-0.009, 0.017)` in the hand frame (v = height of the link-7
origin above the hub, i.e. the index pad surface on the spoke's top face) and the
link-7 origin `grasp_dist = 0.275` in front of the wheel plane: the index medial
pad lies on the spoke at r = 0.059-0.085, the middle medial pad (middle lifted
12.5 deg, pad 5 mm higher) lands on the hub cylinder ~5 mm after the index
touches the spoke and acts as a *sensorised depth stop* that carries the press and
adds a friction drive on the hub, the ring is hyper-extended at all three joints
(-16 deg each, medial pad 2.4 cm above the index pad plane: clear of the hub and
of the opposite spoke even after the press), the palm pads stay 7 mm in front of
the hub's near face and the thumb is parked under the palm. Finger-motor limits
(0.35 N m) bound a medial-pad normal force to ~4.7 N at the 7.5 cm MCP lever
while the env's `in_contact` needs sum|taxel| > 0.5, i.e. ~5 N on patch bodies:
this is why two pads (index on the spoke + middle on the hub) are needed for the
trigger, and why the index MCP yields toward its extension limit under the
tangential load of the stroke (which is what tilts its pad and lets the bare
DIP-joint strip of the fingertip link touch the spoke, see the open issues).

**Policy.** REACH: open hand (`OPEN_CFG`: index straight, middle lifted 12.5 deg,
ring hyper-extended, thumb parked), diff-IK of the link-7 origin to
`hub + pregrasp_dist (0.40) * y - (h_off * h_hat(rho) + v * v_hat(rho))` with the
joint-7 roll target `rho` on a spoke alignment (privileged `valve_angle` mod
90 deg; `align_mode="nearest"`: the alignment that needs the least roll-back and
still leaves joint-7 headroom for a full stroke -- after a stroke this is the
spoke the fingers just pushed, so a re-grasp costs no roll-back at all; fallback
`align_range = (-0.4, 1.17)`; `align_tol` 0.05 rad; roll target rate 0.08 rad/step
while unloaded). INSERT: sub-stage 0 slides in to `grasp_dist` with the pads
`approach_clearance = 0.015` above the spoke face (IK step 0.10 rad for the
unloaded approach: ~2x faster than the 0.05 of 14.6), sub-stage 1 lowers the hand
at `descend_rate = 2 mm/step`; the transition to GRASP is `env.in_contact`
(per-env, no timer); `descend_max_steps = 35` without contact, or a slide-in that
times out more than `insert_abort_err = 2.5 cm` from its target, lifts, retreats
and re-approaches. While the hand descends and closes the roll target follows the
measured wheel increments (`track_wheel_press`): the index pad pushes the free
spoke 5-15 deg ahead before the depth stop engages and the spokes must stay in
the finger gaps. GRASP: hand ramps to `GRASP_CFG` (index MCP +6 deg, index and
middle DIP 30 deg -- a visible close whose fingertips point into free space beyond
the spoke; tighter hooks (DIP >= 60 deg) or a flexed PIP drop the bare DIP-joint
hull onto the spoke's far-top edge, measured sensorised share 0.3-0.5 vs 0.7)
over 10 steps, press on to `press_depth = 0.015` (deeper presses sink the hand
until the lifted ring meets the opposite spoke), 15 steps. ROTATE: rigid rotation
of the hand about the wheel axis -- the integrating joint-7 roll target advances
by `roll_cmd` (0.04 rad/step in eval) and the link-7 position target orbits the
hub on the 1.9 cm circle given by the same `(h_off, v)` offsets (`max_roll_lead
= 0.5` rad) -- until the measured roll progress reaches `stroke_angle` (2.1 rad
eval, U(1.2, 2.6) collect); then release: REACH with the re-grasp flag holds the
arm for `release_steps = 10` while the hand opens, retreats with the roll frozen
until the fingertips are `clear_dist = 0.365` in front of the hub, re-aligns and
repeats. The elbow-up null-space bias of 14.6 is kept (without it `iiwa7_link_5`
rests on the table with 15-40 N during the stroke); the elbow swivel it drives is
compensated on joint 7, which shifts the joint-7 <-> hand-roll offset by up to
~1 rad per episode -- hence the unwrapped roll bookkeeping (`roll_unwrapped`)
and the headroom-aware alignment. Collect mode keeps the randomisation of
2.4/14.6: 15 % random episodes, per-episode pre-grasp / grasp placement noise
(2 cm / 4 mm in h, v, d), hand-config noise 0.1, |roll_cmd| ~ U(0.15, 0.4) with
15 % backward strokes (the hand rolls off the spoke: contact-lost data), PERTURB
bursts after U(40, 120) ROTATE steps (Gaussian action noise for U(20, 60) steps)
after which the stroke resumes if the taxels still read contact and otherwise (or
with p = 0.3) the hand releases and re-approaches, per-step hand noise during
ROTATE/PERTURB. Phase semantics are unchanged (0 reach, 1 insert, 2 grasp,
3 rotate, 4 perturb, -1 random); the CEM prior still hands over at `phase >= 3`.
The policy additionally exposes `sub`, `regrasp`, `v_off`, `stroke_prog`,
`stroke_angle`, `strokes`, `closing_step` (progress_buf of the first GRASP
action), `roll_unwrapped` and `p_target` in `params`.

**Variants evaluated** (`tmp/grasp2/sweep1..7`, jobs 8153479 / 8153631 / 8153746 /
8153852 / 8153985 / 8154034 / 8154122; 16 envs x 300 steps, eval mode, seed 42;
"share" = sensorised share of the ROTATE hand-wheel force, "first/close" = mean
first-contact / first-GRASP-action step, "in_c" = in_contact fraction of ROTATE
steps, "cmag" = mean contact_mag during ROTATE):

| variant | success | rot (rad) | first / close | in_c | cmag | share | notes |
|---|---|---|---|---|---|---|---|
| sweep1 first version | 0.94 | 1.37 | 69 / 71 | 0.07 | 0.10 | 0.03 | hand-frame v sign inverted: slid in 1.5 cm too low, stuck 5.8 cm short, fingertip links on the wheel; wrapped-roll re-alignment ran joint 7 to both limits |
| sweep2 v sign + unwrapped roll | 0.94 | 1.71 | 100 / 102 | 0.44 | 0.51 | 0.32 | insertion works; bare `index/middle/ring_link_3`; 1 stroke (REACH 160 steps) |
| sweep2 press 0.025 | 1.00 | 1.93 | 89 / 91 | 0.63 | 0.72 | 0.34 | best of sweep 2 |
| sweep2 `hub_offset_h` -0.005 | 0.69 | 0.92 | 116 | 0.04 | 0.04 | 0.01 | the spoke pointing away from the index hits the middle finger |
| sweep3 DIP hook 1.55 rad (tight) | 1.00 | 2.05 | 89 / 91 | 0.61 | 0.53 | 0.29 | bare DIP-joint hull of the index on the spoke's far-top edge |
| sweep3 DIP 1.2 / 0.8 / flat (PIP 0.2) | 0.88 / 0.81 / 0.81 | 1.9 / 1.8 / 1.8 | 89 | 0.68 / 0.70 / 0.74 | 0.74 / 0.79 / 0.85 | 0.51 / 0.67 / 0.70 | looser hooks help; PIP flexion drops the DIP region onto the spoke |
| sweep3 press gain 2 | 0.94 | 2.35 | 89 | 0.74 | 1.65 | 0.43 | more force, more bare contacts |
| sweep4 null-space off, ring curled | 0.88 | 2.61 | 37 / 39 | 0.67 | 2.00 | 0.49 | approach 2x faster (first contact 37) but `iiwa7_link_5` on the table (23 N) and the curled ring sweeps through the opposite spoke |
| sweep4 same, no DIP curl | 0.88 | 2.06 | 37 | 0.82 | 2.56 | 0.53 | |
| sweep4 null-space 0.1 (v2) | 0.75 | 1.77 | 88 | 0.52 | 1.17 | 0.40 | the damped projector leaks: slow approach, 0.05-0.1 rad wrist tilt |
| sweep5 ring hyper-extended, press 0.015, ns 0.03 | 0.94 | 2.30 | 47 / 49 | 0.58 | 1.56 | 0.43 | ns 0.1: 0.38 success (slide-in never converges); ns 0: table 15 N |
| sweep6 + collision guard | 0.44 | 1.15 | 47 / 88 | 0.95 | 1.34 | 0.77 | contacts during a non-converged slide-in are no longer grasps: 9/16 envs loop retreat/re-approach; the properly seated grasps are almost fully sensorised (seed 3: share 0.95) |
| sweep7 tilt weight 3, ns 0.03, projector damping 0.005, +1 cm clearance per collision | 1.00 | 2.29 | 42 / 121 | 0.95 | 1.75 | 0.89 | no table contact; index 0.90 / middle 0.93; the first contact is still a slide-in collision at 1.5 cm clearance (closing 80 steps later) -> 2.5 cm default |
| sweep7 ns 0 / ns 0.1 | 1.00 / 0.56 | 2.11 / 1.17 | 37 / 86 | 0.96 / 0.91 | 1.91 / 2.25 | 0.72 / 0.99 | table 27 N / half the envs never insert |

**Final acceptance (job 8154379, `tmp/grasp2/final/`, seed 42; "before" =
the v2 palm press of 14.6, job 8125517).** `python smoke_test_valve.py --num_envs
16 --steps 300 --collect_steps 300` -> `SMOKE TEST PASSED`:

| metric (eval, 300 steps) | before: palm press (16 env) | after: fingers (16 env) | after: fingers (64 env) |
|---|---|---|---|
| success (>= 45 deg) | 1.00 | **1.00** | 1.00 |
| mean max rotation (rad) | 5.21 | **3.35** | 3.32 |
| first-contact step | 98 | **44** | 54 |
| closing step (first GRASP action) / minus first contact | timer (grasp at ~90) | 115 / +71 (2 in the envs without a slide-in bump) | 111 / +57 |
| closed before the first touch | n/a (fingers curled from the start) | **0 / 16** | 0 / 64 |
| first contact on finger patch bodies | 0 (palm pad) | **16 / 16**, bare-link force 0 | 64 / 64 |
| ROTATE in_contact fraction | 1.000 | **0.889** | 0.856 |
| ROTATE mean contact_mag | 5.76 | **2.07** | 1.94 |
| ROTATE sensorised share | 0.999 (all palm) | **0.934** | 0.807 |
| per-finger share (force N) | -- | index 1.00 (1.9), middle 0.93 (7.8), ring n/a (0.3) | index 1.00 (2.3), middle 0.78 (8.8), ring 0.01 (0.8) |
| ROTATE patch force by part (N / env-step) | palm 141 | index 1.9, middle 7.3, palm 12.4 (palm pad on the hub face) | index 2.3, middle 6.8, palm 10.4 |
| bare-link force (N / env-step) | palm_link 0.13 | palm_link 0.63, middle_link_2 0.57, ring_link_2 0.31 | middle_link_2 1.97, palm_link 1.86, ring_link_2 0.80 |
| arm-link force / lowest hand body z | 0 / 0.554 | 0 / 0.558 | iiwa7_link_5 0.03 / 0.551 (table 0.530) |
| hand-vs-spoke angle during ROTATE | -- | 6.6 deg | 6.8 deg |
| strokes per episode | 1 (continuous) | 1.00 (3.0 rad each) | 0.97 |
| NaNs / rest drift / free drift | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The 64-env run fails two checks (overall share 0.807 < 0.85, middle 0.78 and
ring 0.01 < 0.80 for fingers carrying > 0.5 N): with the larger placement spread
the hand sinks a little more during the press in some envs and the bare hulls
next to the middle medial pad and the ring's PIP meet the hub / opposite spoke
(1-2 N). Collect mode (300 steps): 16 env -- phase mix random 12.5 / reach 34 /
insert 31 / grasp 4 / rotate 14 / perturb 5 %, in_contact on **0.174** of all
env-steps (v2: 0.434; the target 0.50 is missed: the bump-and-retry before the
first grasp and the random episodes take ~2/3 of a 300-step window), on 0.665
of the ROTATE/PERTURB env-steps, sensorised share 0.727 over all steps, 11 GRASP
closings, contact gained / lost on 160 / 159 env-steps, 2.36 rad at episode end
with **75 %** of the finished episodes >= 45 deg, closed-before-touch env-step
fraction 0.049; 64 env -- in_contact 0.183, ROTATE/PERTURB 0.77, share 0.44
(bare `palm_link` 4.3 N: the perturbation bursts press the palm hull onto the
hub), 47 closings, 413 / 409 contact gains / losses, 64 % of the episodes
>= 45 deg. `python smoke_test_finger_contact.py --num_envs 8` -> PASSED
(table_pads share 1.000; peg index share 0.88, 4.8 rad; fingers share 0.954,
index 1.00 / middle 0.95, 3.47 rad max rotation). Demo
(`videos/demo_scripted_fingers`, seed 7, 4 envs): 4/4 success, +170 / +198 /
+185 / +169 deg, first contact at steps 33-42; frames at steps 31 / 67 / 121 /
175 show the open extended hand approaching with an empty taxel panel, the open
hand lifted and retreating after the slide-in bump, the pads on the spoke with
the panel active (sum|taxel| 0.63, +40 deg) and the stroke at +162 deg with the
panel active (3.82).

**New measurements / acceptance checks in `smoke_test_valve.py`** (all with CLI
thresholds and JSON keys): per-finger sensorised share during ROTATE
(`--finger_share 0.8` for every finger carrying more than
`--finger_share_min_force 0.5` N per env-step; `rotate_finger_share`,
`rotate_finger_force`); the body group carrying the episode's first contact
(finger patches / palm patches / bare links / arm; `--first_contact_finger_frac
0.9`, `first_contact_group_counts`, `first_contact_bare_force_max`); closed
before touch (`--closed_before_touch_frac 0.10`: the max over index/middle/ring of
the mean flexion of joints 1-3 exceeds `--hold_flex_threshold 0.35` rad at any
step before `first_contact_step`; `closed_before_touch_frac`,
`max_flex_before_touch`); the closing step (first GRASP action) against the
first-contact step (`closing_step`, `closing_minus_contact_mean`, check: closing
after contact in every env); strokes per env. `--rotate_contact_mag` now
defaults to 1.2 (the 2.0 of 14.6 was the palm press's 140 N against the axle;
the finger grasp is bounded by the 0.35 N m finger motors at ~10-12 N on the
pads, contact_mag 1.3-2.1 measured). The collect section reports the
closed-before-touch env-step fraction, GRASP closings, contact gained / lost
env-steps, strokes and the success rate of the finished episodes.
`smoke_test_finger_contact.py` gained the `fingers` scenario (default scenarios
`table_pads,peg,fingers`; every finger carrying > `--fingers_min_force 1.0` N
must be sensed with share >= 0.8 and the wheel must turn >= 45 deg; the
end-of-episode rotation is now the per-env maximum because the 300-step episode
resets on the scenario's last step).

**Open issues.** (i) In most envs the episode's first `in_contact` event is a
bump of a fingertip pad (sensorised, 10-80 N for one step) at the wheel plane
during the slide-in; the policy treats a contact that far from the insertion
target as a collision, lifts, retreats with 1 cm more clearance and inserts
cleanly, so closing follows the first contact by ~70 steps instead of 2 (two
envs out of 16 are clean on the first attempt; a staged slide-in --
`stage_insert`, converge and level 3 cm before the wheel plane -- makes 11/16
clean but costs ~60 steps per grasp and lowered ROTATE in_contact to 0.79, so it
is off). The bump happens with the wrist level (tilt < 0.005) and at
1.5 mm/step, so it is geometric: which spoke/face it is was not resolved (the
probe `tmp/grasp2/first_contact_probe.py` prints the bodies). (ii) The index MCP
yields under the tangential load (0.35 N m at a 7.5 cm lever = 4.7 N), so the
hand leads the wheel by 5-10 deg during the stroke and the sustained patch force
is 10-12 N (contact_mag 1.3-2.1 < the 2.0 of the palm press); more force needs a
rigid backstop (a press on the hub through the middle pad raises contact_mag to
2.5-2.9 but also the bare-link share, sweep 4). (iii) The lifted ring's PIP-region
hull sits 3-6 mm above the opposite spoke's top face after the press and grazes
it in some envs (0.3-1.0 N, unsensed): at 64 envs the ring crosses the 0.5 N
floor of the per-finger check (share 0.0-0.25) and the overall share drops to
0.82-0.85. (iv) The elbow-up null-space bias (gain 0.03, nearly exact
projector) still leaks a little: a REACH->INSERT transition needs ~20 steps for
the tilt to settle below 0.02 rad, and without it `iiwa7_link_5` carries
15-40 N on the table. (v) Collect mode: in_contact on only 0.13-0.17 of all
env-steps (v2: 0.43) because the first grasp of an episode is reached at step
~110 (bump + retry) and the stroke takes ~80 steps; the ROTATE/PERTURB steps are
in contact 0.62-0.78 of the time and 56-69 % of the finished episodes reach
45 deg. (vi) The 9 mm bare hull strips around the PIP/DIP joints (no plates in
14.7) are what every residual bare-link contact lands on; plates there would
close the gap.

### 14.9 Direct approach and collect-mode coverage

**Cause of the approach bump (probe `tmp/grasp3/bump_probe.py`, job 8154698, 14.8 policy, 16 envs, seed 42).**
The probe logs, per env and step up to the first `in_contact`, the link-7 error to its target and the wrist tilt in
the hand frame, the three fingertip plates located relative to the hub, and every hand body with |F| > 0.3 N
located in the wheel frame (radius, distance to the nearest spoke line, height above the wheel plane) with its force
in the hand frame. In 14 of 16 envs the first contact is a **frontal** force (+y only, 10-117 N, hand-frame h/v
components 0.0) on one fingertip plate (`0aftc` index 4x, `1aftc` middle 7x, `2aftc` ring 3x) whose origin is
17-22 mm in front of the hub centre: the plate's leading edge meets a spoke's **near face** (y = +6 mm) at
r = 58-88 mm, 2-16 mm from that spoke's centre line, or (middle, 3 envs) the hub's near face (y = +17.5 mm,
plate centre at r = 23-34 mm), at d_meas = 0.333-0.355 -- exactly when the fingertips (d = 0.347 from link 7)
cross the wheel. The two clean envs touched with the index/middle medial pads at the grasp pose (d = 0.276).
Which obstacle depends on the error direction:

* index plate on the index spoke (envs 0, 11, 13, 15): the hand is 13-22 mm too far palmar (e_v) **and** pitched
  25-37 mrad (another 9-13 mm at the 0.35 m fingertip lever): together more than the 25 mm slide-in clearance;
* middle plate on the spoke that passes between middle and ring (envs 2-5) or on the hub face (1, 7, 14): 6-29 mm
  sideways error (e_h) plus 10-22 mrad yaw against a nominal **6.5 mm** gap between the middle plate edge and
  that spoke;
* ring plate on the same spoke from the other side (envs 6, 9, 10): e_h -13..-19 mm plus 26-29 mrad yaw.

The errors grow during the slide-in itself (e_v -3 -> -22 mm, pitch -9 -> -37 mrad over 10 steps): the 14.8 INSERT
jumped the IK target 12.5 cm to `grasp_dist` and the clamped IK drove the arm at ~5 mm/step; with the PD
(K/D = 10 1/s) the hand lags ~0.1 s x speed and the arm's inertia turns the lag into sideways/tilt deviations.
Roll alignment was not the problem (roll error < 0.03 rad, contact line vs spoke < 1.5 deg), nor was the plate
thickness in the target (the plates are within the 25 mm clearance when the hand is where it is commanded),
nor the wrist level at the REACH exit (tilt < 0.02). It is IK lag at the approach speed, amplified by the 0.35 m
lever to the fingertips, against 6.5 mm of sideways clearance.

**Fix: a straight-line, speed-profiled, gated approach** (`insert_profile=True`, default; `False` restores 14.8).
Common Allegro practice: pre-shape at a standoff, approach on a straight line to a pre-contact pose a few mm from
the object, make contact slowly, close on touch. Implemented in `_act_fingers` / `_advance_fingers`:

1. *Standoff.* REACH brings the pre-shaped open hand to `pregrasp_dist = 0.38` (fingertips 3.3 cm in front of the
   wheel plane; the collect-mode standoff noise now only pushes outward -- a standoff inside `clear_dist` could
   never satisfy the REACH exit and timed out after 150 steps).
2. *Rate-limited setpoint along the wheel axis.* INSERT no longer jumps the IK target to `grasp_dist`; the link-7
   target moves on a setpoint `d_sp` with a speed profile: `slide_speed` 8 mm/step, decelerating into a **gate**
   where the fingertip plates would be `cross_margin` = 12 mm in front of the spokes' near faces, `cross_speed`
   3 mm/step while the fingertip plates are between `+12 mm` and `-18 mm` of the near faces (setpoint or measured),
   8 mm/step again, `final_speed` 2 mm/step in the last `final_zone` = 1 cm. The IK command leads the setpoint by
   `sp_feedforward` x speed (the PD's D/K = 6-step lag; capped at `sp_max_lead` = 3 cm), so the hand, not just its
   target, follows the profile.
3. *Alignment finished before the crossing.* At the gate the setpoint is held until the **predicted fingertip error**
   (link-7 error across the line + 0.347 m x (target axis - link-7 z), i.e. position and tilt combined) is below
   `gate_tip_h` = 4 mm sideways and `gate_tip_v` = 12 mm palmar (2.5 cm of palmar clearance above the index spoke)
   and the roll error below `align_tol`. Inside the zone the hand keeps creeping (holding mid-crossing brakes the
   arm, pitches the wrist and re-triggers the gate; it only holds if the error doubles).
4. *Damped, cross-line-weighted IK while unloaded.* `lat_gain` = 1.5 weights the error across the approach line,
   and `ik_vel_damping` = 0.10 s subtracts the cross-line/tilt part of the link-7 velocity (mapped to the joints) from
   the IK step -- extra damping only in those directions (joint-space damping halved the approach speed; `lat_gain`
   2 without damping, or an integral term, produced a sustained 24-step +-15 mrad wrist oscillation that kept the
   gate shut; measured, see the sweep table).
5. *Pre-contact pose and guarded touch.* After the fingertips are past the spokes the hand comes down from 25 mm to
   `precontact_clearance` = 6 mm while finishing the slide (sub-stage 0 ends when the setpoint has arrived and the
   hand is within 1 cm along the line / 4 mm sideways; the P-only IK leaves up to ~1 cm of static palmar offset,
   which the guarded move absorbs). Sub-stage 1 is a guarded move: the target is at most `touch_lead` = 12 mm below
   the *measured* hand height (and moves at most 3 mm/step, floor `touch_floor` = 20 mm), so the hand comes down at
   ~1.5 mm/step and then pushes with a bounded force until `env.in_contact` fires; GRASP follows on the next step.
   Deeper guarded moves (lead 18 mm, floor 25 mm) were faster but pitched the wrist and put the ring's proximal
   link on the opposite spoke (6-15 N bare; first contact on bare links in 6/16 envs).
6. *Collisions stay a fallback.* A contact while the fingertips are still in front of or between the spokes and
   link 7 is more than `near_dist` = 1.5 cm short of the grasp pose aborts the insertion (lift, retreat with +1 cm
   clearance, re-approach) and is counted in `approach_retries` / `collisions`; any contact once the fingertips are
   past the spokes is a pad on the spoke top / hub and is treated as the touch.
7. *Axial press.* GRASP ramps the link-7 target `press_axial` = 8 mm beyond `grasp_dist`, so the palm pads (7 mm
   in front of the hub face) press on the hub face. 14.8 got this by accident: its hand reached ROTATE ~1 cm behind
   its axial target (control-point error -1.0 cm in y), which is where its palm-patch force (12 N/env-step, about
   half of `contact_mag`) came from; with the accurate approach the palm barely touched and ROTATE in_contact fell to
   0.66-0.78 (per-env contact_mag bimodal, 0.7-0.9 in the envs without palm contact).
8. *Ring posture.* The ring is spread with `ring_joint_0` = +0.5 rad in the open (approach) configuration
   (`ring_spread`; joint 0 rotates the finger about its proximal axis, so for the hyper-extended ring it moves the
   DIP 17 mm sideways, FK). Without it the ring's proximal link (`ring_link_1`, 7-23 N) met the hub's near-face rim
   during the guarded touch in 2/16 and 7/64 envs (first contact on a bare link, then a timed-out descent). The
   hold configuration returns the ring to 0 (`ring_spread_hold`): spreading it during the stroke as well lowered
   ROTATE in_contact to 0.66-0.82.
9. *Rejected* (measured, `tmp/grasp3/sweep1..11`): integral action on the cross-line error (sustained oscillation,
   success 0.06), `lat_gain` 2 (same), joint-space velocity damping (approach at 2.5 mm/step), damping 0.2 (gate
   never opens, success 0.06), `hub_offset_h` -0.010 (middle plate hits the spoke between middle and ring during
   the slide-in: retry-free 0.69), `grasp_dist` 0.279 (middle medial hull on the hub, share 0.23), middle spread
   -0.2 rad (loses the hub depth stop, in_contact 0.55), a stronger elbow-up null-space gain during the touch (0.08:
   leaks into the task, retries in 11/16), a palmar integral after the crossing (hand 1 cm deeper: first contact on
   bare links in 6/16).

**Collect mode.** `random_episode_prob` 0.15 -> 0.05 (fingers; the legacy presets keep 0.15). Every release +
re-approach costs ~85 steps without contact (release 6, retreat, re-align, gated slide-in, touch), so the time
budget is moved into the strokes: slower collect roll commands (`roll_mag_range` (0.08, 0.22) -> 0.013-0.037
rad/step) and longer strokes (`stroke_range` (2.4, 3.4) rad); the roll sign, rate, stroke angle, ROTATE/PERTURB
durations and re-open flag are re-drawn per stroke (`collect_redraw_per_stroke`), so backward "slip" strokes
(15 %, now 0.3-0.8 rad long, `backward_stroke_range`) are interspersed instead of filling whole episodes;
contact-maintaining perturbations (`perturb_sigma_arm` 0.15 -> 0.04, `perturb_sigma_hand` 0.25 -> 0.10, per-step
hand noise 0.05 -> 0.03, per-episode hand-config noise 0.1 -> 0.06, `reopen_prob` 0.3 -> 0.15); the setpoint speeds
are x1.25 in collect (`collect_speed_scale`), the release hold is 6 steps (`collect_release_steps`), the h grasp
noise is 3 mm (the middle/ring gap to the spoke between them is 6.5 mm), and the standoff noise only pushes
outward (see 1.).

**Approach and grasp sweeps** (`tmp/grasp3/sweep1..11`, jobs 8154787 / 8154837 / 8154893 / 8154962 / 8155025 /
8155055 / 8155139 / 8155168 / 8155222 / 8155255 / 8155281; 16 envs x 300 steps, eval, seed 42; "retry-free" =
envs without an aborted insertion before the first grasp, "fc finger" = first contact on finger patch bodies,
"palm_link" = GPU-reported bare palm_link force during ROTATE):

| variant | success | first contact | retry-free | fc finger | ROTATE in_c | cmag | share | palm_link (N) |
|---|---|---|---|---|---|---|---|---|
| 14.8 final (job 8154379) | 1.00 | 44 (bump) | 0.12 | 1.00 | 0.889 | 2.07 | 0.934 | 0.6 |
| profile + lat_gain 2 + integral | 0.06 | 202 | 0.06 | 0.50 | 0.852 | 1.47 | 0.945 | 0.0 |
| profile + lat_gain 2, no integral | 1.00 | 112 | 0.94 | 1.00 | 0.856 | 1.59 | 0.816 | 1.3 |
| + joint-space damping 0.1, lat_gain 1.5 | 1.00 | 107 | 0.94 | 1.00 | 0.805 | 1.70 | 0.897 | 0.5 |
| + guarded touch (lead 12 mm) | 1.00 | 104 | 0.88 | 1.00 | 0.951 | 1.68 | 0.937 | 0.8 |
| + cross-line damping, 8 mm/step slide, feed-forward | 1.00 | 85 | 1.00 | 0.94 | 0.921 | 1.41 | 0.885 | 1.3 |
| same, damping 0.2 | 0.06 | 67 | 0.06 | 0.12 | 0.938 | 2.28 | 0.983 | 0.0 |
| + gate only at entry, deep touch (lead 18, floor 25 mm) | 1.00 | 78 | 1.00 | 0.56 | 0.906 | 1.25 | 0.639 | 2.5 |
| same, lead 12 / floor 20 mm | 1.00 | 87 | 0.94 | 0.88 | 0.895 | 1.32 | 0.798 | 2.5 |
| touch ramps back to 12 mm press, no ring spread | 1.00 | 91 | 0.88 | 0.88 | 0.784 | 1.33 | 0.887 | 0.6 |
| + ring spread 0.5 rad (open + hold) | 1.00 | 83 | 0.94 | 1.00 | 0.656 | 1.67 | 0.702 | 4.1 |
| `grasp_dist` 0.279 / middle spread -0.2 | 1.00 | 81 / 84 | 1.00 / 0.94 | 1.00 | 0.610 / 0.548 | 0.83 / 0.76 | 0.225 / 0.907 | 7.5 / 0.6 |
| axial press 8 mm, no ring spread | 1.00 | 91 | 0.88 | 0.88 | 0.933 | 2.75 | 0.873 | 4.0 |
| axial press 12 mm / 8 mm without ramp-back | 1.00 | 91 | 0.88 | 0.88 | 0.952 / 0.992 | 3.60 / 3.42 | 0.707 / 0.868 | 15.8 / 6.7 |
| `hub_offset_h` -0.010 | 0.88 | 70 | 0.69 | 0.94 | 0.972 | 4.17 | 0.732 | 19.0 |
| axial 8 mm + ring spread (open + hold) | 1.00 | 83 | 0.94 | 1.00 | 0.820 | 2.56 | 0.839 | 7.0 |
| same + null-space 0.08 during the touch | 1.00 | 96 | 0.31 | 1.00 | 0.728 | 2.13 | 0.702 | 10.1 |
| **final: axial 8 mm + ring spread open only** | **1.00** | **83** | **0.94** | **1.00** | **0.938** | **2.61** | **0.807** | **7.2** |
| final with axial press 0 (job 8155364, cancelled after the 16-env runs) | 1.00 | 83 | 0.94 | 1.00 | 0.792 | 1.55 | 0.695 | 2.9 |
| final with axial press 4 mm | 1.00 | 83 | 0.94 | 1.00 | 0.905 | 2.48 | 0.791 | 6.6 |

**About `palm_link`.** The palm hull ends at d = 0.194 from link 7 (convex hull of `base_link.obj` in the hand
frame), 5-6 cm short of the hub face; it cannot touch the wheel in the grasp pose. A CPU-PhysX probe of the final
policy (`tmp/grasp3/palm_contacts.py`, 2 envs, `get_env_rigid_contacts`, job 8155200) lists the wheel's
contacts during GRASP/ROTATE as `link_2_4x4` (index medial pad), `link_6_4x4` (middle medial pad), `link_5A_4x4`
(middle proximal pad on the hub rim), `ahr_palm_3` (palm pad on the hub face) and `ring_link_2` (the ring's
dorsal-lateral corner on the near-face edge of the spoke between middle and ring, 2.9 N) -- and 0.00 N on
`palm_link` at every sampled step. On the GPU pipeline the net-contact tensor reports 7-12 N on `palm_link`,
proportional to the palm-pad force (~25 % of it; 14.8 had 0.6 N with 12 N on the pads). The smoke test still
counts it as bare (the metric is unchanged); without that term the ROTATE share would be 0.94 (16 envs) /
0.94 (64 envs).

**Final acceptance (job 8155314, `tmp/grasp3/final/`, seed 42; "before" = 14.8 final, job 8154379).**

| metric (eval, 300 steps) | before (16 env) | after (16 env) | before (64 env) | after (64 env) |
|---|---|---|---|---|
| success (>= 45 deg) / mean max rotation (rad) | 1.00 / 3.35 | **1.00 / 3.45** | 1.00 / 3.32 | **1.00 / 3.42** |
| aborted insertions before the first grasp (retry-free envs) | 14 / 16 bump + retreat (0.12) | **1 / 16 (0.94)** | n/a (closing +57 steps after the first contact on average) | **7 / 64 (0.89)** |
| closing <= 5 steps after the first contact | 2 / 16 | **15 / 16 (0.94; +2 steps)** | -- | **59 / 64 (0.92)** |
| first-contact step / closing step | 44 / 115 | 82.6 / 88.6 | 54 / 111 | 80.8 / 87.7 |
| first contact on finger patches / closed before touch | 16/16 (the bump) / 0 | **16/16 (pad at the grasp pose) / 0** | 64/64 / 0 | **62/64 / 0** (2: forearm on the table) |
| ROTATE in_contact | 0.889 | **0.938** | 0.856 | **0.925** |
| ROTATE contact_mag | 2.07 | **2.61** | 1.94 | **3.26** |
| ROTATE sensorised share (without the GPU palm_link term) | 0.934 (0.961) | 0.807 (0.941) | 0.807 (0.874) | 0.776 (0.938) |
| per-finger share (force N): index / middle / ring | 1.00 (1.9) / 0.93 (7.8) / n.a. (0.3) | 1.00 (1.0) / 0.85 (9.1) / 0.00 (1.2) | 1.00 (2.3) / 0.78 (8.8) / 0.01 (0.8) | 1.00 (1.1) / 0.75 (11.2) / 0.00 (0.9) |
| patch force by part (N/env-step) | index 1.9, middle 7.3, palm 12.4 | index 1.0, middle 7.7, palm 32.0 | index 2.3, middle 6.8, palm 10.4 | index 1.1, middle 8.4, palm 46.0 |
| bare links (N/env-step) | palm_link 0.6, middle_link_2 0.6, ring_link_2 0.3 | palm_link 7.2, ring_link_2 0.9, middle_link_1 0.8, middle_link_2 0.5 | middle_link_2 2.0, palm_link 1.9, ring_link_2 0.8 | palm_link 12.4, middle_link_2 1.8, middle_link_1 1.0, ring_link_2 0.7 |
| arm-link force / lowest hand body z | 0 / 0.558 | link_5 0.9 / 0.561 | 0.03 / 0.551 | link_5 0.8 / 0.557 |
| contact line vs spoke during ROTATE | 6.6 deg | 2.7 deg | 6.8 deg | 3.2 deg |
| NaNs / rest drift / free drift | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

| collect mode | before 16x300 | after 16x300 | after 16x600 | before 64x300 | after 64x300 | after 64x600 |
|---|---|---|---|---|---|---|
| in_contact, all env-steps | 0.174 | **0.383** | **0.372** | 0.183 | **0.306** | **0.320** |
| in_contact, ROTATE/PERTURB steps | 0.665 | 0.735 | 0.773 | 0.77 | 0.736 | 0.752 |
| random episodes (started) / random env-steps | p = 0.15 / 0.125 | 0 / 32 / 0.000 | 0 / 48 / 0.000 | p = 0.15 / n/a | 7 / 128 (0.055) / 0.024 | 10 / 192 (0.052) / 0.038 |
| finished episodes >= 45 deg | 0.75 (16) | **0.94** (16) | **0.94** (32) | 0.64 | **0.78** (64) | **0.77** (128) |
| closed-before-touch env-step fraction | 0.049 | **0.000** | **0.000** | 0.007 | **0.000** | **0.000** |
| GRASP closings / strokes / contact gained-lost | 11 / -- / 160-159 | 17 / 6 / 216-216 | 33 / 18 / 343-344 | 47 / -- / 413-409 | 59 / 28 / 620-620 | 124 / 57 / 1319-1318 |
| aborted insertions (collisions) | -- | 7 (7) | 9 (8) | -- | 32 (16) | 60 (33) |
| phase mix reach / insert / grasp / rotate / perturb | 34 / 31 / 4 / 14 / 5 % | 26 / 23 / 6 / 30 / 15 % | 29 / 24 / 5 / 30 / 13 % | n/a | 29 / 27 / 5 / 25 / 11 % | 28 / 26 / 5 / 27 / 10 % |

(The 16-env runs drew no random episode by chance; p = 0.05 per episode, 5.2-5.5 % of the episodes at 64 envs.)

Other checks: `smoke_test_finger_contact.py --num_envs 8` -> table_pads share 1.000, peg index 0.88 (passes), but
the `fingers` scenario **fails**: middle share 0.48 (0.66 in a rerun of the scenario alone, job 8155347)
< 0.80, share 0.63-0.76. With `{"press_axial": 0.0}` it passes (share 0.83, middle 0.81) -- the axial palm press is
what puts the middle's proximal hull on the hub-face edge in that 8-env test (the smoke test's 16-env middle share
is 0.85). The test gained `--policy_cfg` (merged into the fingers scenario) for this comparison. The legacy presets
still work unchanged: `{"preset": "palm"}` 16/16, 5.15 rad, ROTATE in_contact 1.000, share 1.000; `{"preset":
"peg"}` 16/16, 4.97 rad (both report "closed before touch" because their fingers are pre-curled by design).
Demo (`videos/demo_scripted_fingers_v2`, seed 7, 4 envs): 4/4 success, +194 / +198 / +191 / +198 deg, first
contact at steps 76 / 88 / 89 / 79 with no retreat; frames: step 61 the open hand at the pre-contact pose with an
empty taxel panel, step 81 pads on the spoke and hub (sum|taxel| 0.81, wheel +16 deg), step 131 the stroke
(+99 deg, 3.43, palm patches dominant), step 221 released and retreating for the re-grasp (+195 deg).

**New measurements / acceptance checks in `smoke_test_valve.py`** (CLI thresholds, JSON keys): per-env aborted
insertions before the first grasp (INSERT -> REACH transitions; `approach_retries`, `approach_retries_mean`,
`approach_retry_free_frac`, `--approach_retry_free_frac 0.9`); closing minus first contact per env
(`closing_minus_contact`, `closing_lag_ok_frac`, `--closing_lag_max 5`, `--closing_lag_frac 0.9`); `--success_frac`
default 0.7 -> 0.9; `--mean_max_rotation 2.0`; `--first_contact_step_max 65` (mean); the three hand bodies carrying
the most force at the first contact of every env whose first contact is not on finger patches (printed); collect
mode: started / random episodes (`collect_episodes_started`, `collect_random_episodes`,
`collect_random_episode_frac`, `collect_random_step_frac`, `--collect_random_frac_max 0.15`), aborted insertions
and collisions (`collect_approach_retries`, `collect_collisions`), finished episodes (`collect_episodes_finished`),
and asserting checks `--collect_contact_frac 0.40`, `--collect_success_frac 0.60`, `--collect_closed_before_touch
0.05`. The policy exposes `d_sp`, `tip_err`, `approach_retries`, `collisions` and `gate_wait` in `params`. Probes:
`tmp/grasp3/bump_probe.py` (per-step hand-frame trace up to the first contact, contacting bodies in the wheel
frame), `tmp/grasp3/trace2.py` (setpoint / gate / fingertip error per step), `tmp/grasp3/palm_contacts.py`
(CPU-PhysX contact pairs).

**Unmet targets / open issues.** (i) First contact at step 81-83 (target ~60): REACH from the start pose takes
~25 steps, the gated slide-in ~30 (12 cm, 3.6 cm of it at 3 mm/step), the guarded touch ~10-15 (the P-only IK
leaves the hand ~1 cm above the pre-contact pose; an integral term that removes it pushed the hand onto bare links);
closing is 2 steps after the touch. (ii) Sensorised share 0.81 / 0.78 < 0.85 and the ring's per-finger share: the
remaining bare force is the GPU-reported `palm_link` term (see above; 0.94 without it), the ring's dorsal corner
on the spoke between middle and ring when the hand leads the wheel by 5-10 deg during the stroke (0.9-1.2 N; the
ring is unsensed on that side, and a joint-0 spread during the stroke made ROTATE contact worse), and the middle's
proximal/medial hull on the hub rim (0.5-1.8 N). (iii) 1/16 and 7/64 envs still abort one insertion: with low
valve placements the forearm (`iiwa7_link_5`, 11-24 N) rests on the table edge during the guarded touch, so the
hub stop never loads and the descent times out (the re-approach then succeeds); a stronger elbow-up null-space
gain during the touch made it worse. (iv) Collect in_contact 0.37-0.38 (16 envs) and 0.31-0.32 (64 envs) < 0.40:
every first approach (~85 steps of a 300-step episode) and every re-grasp (~85 steps) is contact-free, and
ROTATE/PERTURB steps are in contact only 0.74-0.77 of the time (perturbations, hand noise, backward strokes);
at 64 envs the finished-episode success is 0.77-0.78. (v) The finger-contact test's `fingers` scenario fails
with the default axial press (see above); `press_axial = 0` fixes it but lowers ROTATE in_contact to 0.79 and
contact_mag to 1.55 in the smoke test. (vi) The 14.8 statement that `*_joint_0` is a pure twist is only true for a
straight finger: it rotates the finger about its proximal axis, so a flexed or hyper-extended finger's distal links
swing sideways (FK above).

### 14.10 Planner hold term, horizon 12 and hand-over metrics (Phase 3 of the finger-front grasp plan)

**Changes (`cem.py`, `eval_valve.py`, `tests/test_cem.py`, `scripts/nexus/report.py`).**

- `ValveObjectiveCfg` gains three fields:
  - `lam_hold=0.5`: `+ lam_hold * hold`, where `hold` is the mean predicted contact over the plan **and** the
    3-step probe (the hold has to survive the wrist probe, not only the probe's last frame).
  - `lam_loss=1.0`: `- lam_loss * loss`, where `loss` is the mean predicted *no-contact* over the plan steps, counted
    only while the hand is touching now (live `in_contact`). Letting go of a held wheel is penalised directly.
  - `hold_soft=True`: both use `clamp(pred_contact_mag / contact_thresh, 0, 1)` instead of the 0/1 flag, so
    CEM gets a gradient toward firmer contact below the threshold.
  `TERM_NAMES` gains `hold` and `loss`; the existing `contact` (signature change) term is unchanged.
- `CEMCfg.horizon` 8 -> 12. Context 4 + plan 12 + probe 3 = 19 steps stays inside the predictor's `max_ctx` 32.
- Hand-over is unchanged in code: the plan is warm-started with the prior's action at the hand-over step. The
  touch-triggered `fingers` prior (14.8/14.9) hands over at the first touch while its hand is still open, so
  closing is now the planner's decision (the v2 `palm` prior was already curled at hand-over).
- `eval_valve.py --approach_preset {fingers,palm,peg}` picks the prior's preset (default: the scripted default,
  `fingers`; `palm` matches the v2 data). The eval JSON now records `approach`, `approach_preset`, `obj_cfg`, `cem_cfg`.
- New eval metrics (`EpisodeTracker`, JSON keys; `summary.md` and `report.py` gain two columns):
  - `closed_before_contact_frac`: envs that touched and had any index/middle/ring flexion joint (1..3)
    **commanded** (`env.cur_targets`) beyond 0.4 rad before the first touch. Commanded, not measured, because a
    finger blocked by the wheel still shows the decision to close. The measured mean-flexion definition of
    `smoke_test_valve.py` (0.35 rad) never fires for the `fingers` hold pose (~0.2 rad mean; DIPs 0.5 rad).
  - `closed_without_contact`, `mean_closing_minus_contact` (the commanded target crosses 0.4 rad a few steps
    after the grasp command because of `act_moving_average` and the prior's grasp ramp: the scripted fingers
    policy measures 12.1 here vs <= 5 in the smoke test, which counts the GRASP action).
  - `contact_persistence`: in-contact fraction of the steps after the planner's hand-over (or after the first
    touch for policies without one); `mean_longest_contact_run`; `contact_at_end_rate`;
    `lost_contact_after_success_frac` (any no-contact step after reaching 45 deg; strict, 1.0 for every policy
    so far); `handover_rate` / `mean_handover_step`.
- Tests: `test_hold_and_loss_terms` (new); horizon-dependent expectations use `H`. All 11 pass (login node CPU).

**A/B on the v2 checkpoints** (latent `runs/latent/v2/latent.pt`, predictor `runs/predictor/v2/predictor_online.pt`;
64 envs x 300 steps, seed 0, 256 x 3 CEM; jobs 8168972-76, 8169078-80; JSONs in `$TACJEPA_WORK/tmp/phase3/runs/`).
"old" = `{"lam_hold": 0, "lam_loss": 0}` (the 14.4 objective).

| run | prior | objective | H | success | mean rot. (deg) | mean max rot. (rad) | contact persistence | longest run | in contact at end | closed before contact | closing - contact | s/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p3_palm_old | palm | old | 8 | 0.78 | 51.8 | 1.05 | 0.19 | 22.2 | 0.03 | 1.00 | n/a | 2.6 |
| p3_palm_terms_h8 | palm | new | 8 | 0.81 | 53.1 | 1.02 | **0.44** | **59.8** | **0.53** | 1.00 | n/a | 2.6 |
| p3_palm_h12_noterms | palm | old | 12 | 0.94 | 89.4 | 1.81 | 0.15 | 22.5 | 0.03 | 1.00 | n/a | 4.1 |
| **p3_palm_new** | palm | new | 12 | **1.00** | **100.3** | **1.98** | 0.35 | 44.7 | 0.50 | 1.00 | n/a | 4.2 |
| p3_fingers_old | fingers | old | 8 | 0.66 | 53.7 | 0.95 | 0.14 | 16.8 | 0.03 | 0.00 | 5.1 | 2.1 |
| p3_fingers_new | fingers | new | 12 | 0.73 | 59.6 | 1.04 | 0.29 | 30.0 | 0.23 | 0.00 | 5.6 | 4.2 |
| p3_scripted | (fingers policy) | - | - | 1.00 | 197.6 | - | 0.45 | 76.5 | 0.41 | 0.00 | 12.1 | - |

(v2 final eval for reference: `cem_v2` 0.75 / 48.5 deg with the then-default palm prior and the old objective.)

Findings:
1. The horizon carries success and rotation (0.78 -> 0.94, max rotation 1.05 -> 1.81 rad); the hold/loss terms
   carry holding (persistence 0.19 -> 0.44, longest contact run 22 -> 60 steps, in contact at the end 3 % -> 53 %).
   Together: 1.00 success, 100 deg, persistence 0.35. Cost: 1.6x planning time per step.
2. With the touch-triggered prior the planner never closes before contact (0/61 touched envs) and closes
   ~5-6 steps after the first touch, i.e. its own decision after hand-over. 3/64 envs never touch: the prior
   aims at the NOMINAL valve position and those placements are off by more than its alignment tolerance.
3. With the v2 predictor the fingers prior is worse than the palm prior (0.73 vs 1.00): the predictor has only
   seen curled-finger palm presses, so an open hand on a spoke is out of distribution. This is what Phase 4
   (v3 data from the `fingers` policy) is for.
4. The executed plans' `loss` term averages ~0.000 in every run while the real persistence is 0.29-0.44: the v2
   predictor is over-confident that contact is kept. More contact-loss events in the v3 data (perturb / slip /
   release) should help; until then raising `lam_loss` has little effect because the predicted loss is ~0.

New defaults apply to every caller (`eval_valve.py`, `record_demo.py`, `online_finetune.py`; the online stage's
`ONLINE_CEM_CFG` 128 x 2 keeps horizon 12). Pass `--cem_cfg '{"horizon": 8}' --obj_cfg '{"lam_hold": 0, "lam_loss": 0}'`
to reproduce the 14.4 planner.

### 14.11 Auxiliary valve-rotation head (privileged label at training time only)

**Why.** The 14.4 rotation term is the predicted wrist (joint-7) change, a proxy for wheel rotation. On v3 latents
(shards 3/9, ~200 k pairs) the per-step wrist change correlates with the wheel change at only −0.37 overall
(−0.70 while in tactile contact; 58 % of wheel motion happens without tactile contact), so CEM is rewarded for
wrist twists that slip. A linear probe recovers the per-step wheel change from `[z_t, z_{t+1}]` with R² 0.77
(`z_t` alone 0.73), so the information is already in the latent.

**Deviation from section 1.** `valve_rotation` (privileged) is used as a **training label** for one readout head.
At plan time the head's inputs are latents only (taxels + proprio), so the planner stays tactile-only at test
time. Flag this in the report.

**Changes.**
- `models.ValveRotHead(z_t, z_{t+1}) -> dtheta_t` (rad, target direction): MLP(512→256→1) with `scale`/`offset`
  buffers (label std/mean). `load_latent_checkpoint` exposes the optional key `rot_head` as `ck["rot_head"]`.
- `train_rot_head.py`: fits the head on frozen precomputed latents (offline shards, 1024 envs/shard, plus the online
  round latents at 30 % of each batch; last shard of every dir held out; smooth-L1 on standardised targets,
  20 k steps). Writes a **copy** of `latent.pt` with `rot_head`, `rot_head_config`, `rot_head_metrics` (default
  `runs/latent/<exp>/latent_rot.pt`; `latent.pt` and the predictor are unchanged). Validation: per-step R², and the
  planner's quantity — the head summed over a 12-step predictor rollout vs the true wheel rotation, next to the
  wrist proxy's correlation.
- `cem.ValveObjectiveCfg.rot_source = "auto" | "wrist" | "valve"` (auto: valve when the latent checkpoint has a
  head) and `gate_valve_rot = False`: with the head, `rot = sum_k head(ẑ_k, ẑ_{k+1})` over the plan (k = 0 is the
  live latent), not gated by predicted contact (stab is still gated). `--obj_cfg '{"rot_source": "wrist"}'`
  reproduces 14.10.
- Slurm: `stage_rot_head` / `stage_eval_rot` in `stages.inc`, `scripts/nexus/rot_head.sbatch`
  (eval name `cem_<EXP>_rot`). Also fixed: `eval_one` now passes `--out_dir "$EVAL_DIR"` (the v3 eval ignored
  `EVAL_DIR=runs/eval_v3` and wrote to `runs/eval/`).
- Tests: `test_valve_rot_head_term` (test_cem, 12/12 pass on the login node CPU).

**Results** (job 8175392; v3 latent + `predictor_online.pt`, 64 envs × 300 steps, seed 0, same command as
`cem_v3` except the latent checkpoint; `runs/eval/cem_v3_rot.json`, `runs/latent/v3/latent_rot_rot_head_metrics.json`).

Head validation, 12-step rollout sum vs true wheel rotation (corr): offline 0.96 (R² 0.92) vs wrist proxy 0.56;
online CEM rounds 0/1/2: 0.38 / 0.44 / 0.67 vs wrist proxy −0.04 / −0.10 / 0.17. Per-step R² 0.89 offline, ~0.39 online
(only 10–17 % of online steps move the wheel).

| run | success | mean rot. (deg) | contact persistence | longest run | in contact at end | steps to success |
|---|---|---|---|---|---|---|
| cem_v3 (wrist proxy) | 0.375 | 25.8 | 0.251 | 15.9 | 0.016 | 130.1 |
| **cem_v3_rot (valve head)** | **0.938** | **118.7** | 0.308 | 27.2 | 0.094 | 98.6 |

60/64 succeed; 3 envs never touch the wheel (contact rate 0.953, an approach-prior failure), so 60/61 touched envs
succeed. Every env still lets go after success (lost contact after success 1.0). Planning cost unchanged (6.5 s/step).

### 14.12 Cleanup of unused code (2026-11-10)

Only local (uncommitted) files were touched; code that came from `main` (e.g. `collect_data.py`,
`smoke_test_xela.py`) is unchanged. Behaviour of every production stage is unchanged.

- **Scripted policy:** removed the obsolete `fins` preset (14.7) and the v1 `peg` preset (built for the old
  valve position). `palm` is the only legacy preset left; `_LEGACY_BASE` is folded into it (its resolved cfg is
  identical, checked key by key). Options only `peg` used are gone (`rotate_mode="j7"`, `align_spokes=False`,
  `reopen_retreat=False`, `insert_roll`/`grasp_roll`); the legacy path now always uses the IK roll, spoke
  alignment and retreat-on-reopen that `palm` already used. `control_point="palm"` / `level_wrist=False` stay:
  the `table_pads` scenario of `smoke_test_finger_contact.py` uses them (it now passes them explicitly instead
  of borrowing the `peg` preset). Removed scenarios: `peg`, `fins`, `curl_wheel` (peg-only). Default scenarios:
  `table_pads,fingers`. `eval_valve.py --approach_preset` accepts `fingers|palm`.
- **Rejected experiments:** `ValveObjectiveCfg.gate_soft` (soft contact gate, worse in 14.4) and
  `train_latent.py --hard_negatives/--hard_neg_frac/--hard_neg_margin/--lam_hard`.
- **Cube-env fallback:** `eval_valve.py` / `record_demo.py` / `collect_valve_data.py` require the valve env
  (no taxel-only rotation/contact fallback, no `object_init_state` camera fallback; `EpisodeTracker` lost its
  `contact_threshold` argument; the collector's `has_valve` meta key is no longer written).
- **Debug flags:** `--no_amp` (eval/record/online; `CEMValvePlanner(amp=...)` is gone, autocast is on whenever
  the planner runs on CUDA) and `--ppo_stochastic` (PPO is always deterministic). The no-op `--headless` of
  `collect_valve_data.py` (and its use in `stage_collect`).
- **Dead code:** unused imports/variables (pyflakes clean apart from the deliberate `import isaacgym` lines),
  `ShardIndex.all_shard_ids`, `train_common.load_json` / `to_device`, `train_predictor.DEFAULT_HORIZONS`,
  `CEMValvePlanner.num_acts`, `scripted.flex_rad` / `DEFAULT_ARM_POSE` / `hub_target`, the unread task-cfg keys
  `env.subtask`, `env.stiffnessScale`, `env.forceLimitScale`, a duplicate search path in
  `tactile_jepa_adapter.py`.


### 14.13 Merge of `merged-shane-jai`, valve-trained tactile encoder, scene variation, commanded rotation (2026-11-17)

**Merge.** `origin/merged-shane-jai` was merged into `valve_task` (commit 8265eee, no conflicts): it adds
`JEPA-Tactile/` (Shane's force-domain JEPA code, reports and videos, 636 MB in the work tree) and switches the
submodule URLs to https. The merge keeps the `manifeel-isaacgymenvs` gitlink at 75b3a42: `merged-shane-jai`
rewinds it to c2c34de (the commit Jai's root `requirements.txt` pins), which is an ancestor of the valve work.
Consequences: `JEPA-Tactile/scripts/setup_pipeline.py` / `jai_runtime.py --check-sources` fail on this branch
(pin mismatch), and following JEPA-Tactile's `git submodule update --init` would check the submodule out without
the valve env. Nothing in the valve pipeline needs either.

**What is reused from JEPA-Tactile.** Only `jepa_tactile/learning/force_jepa.py` (`ForceEncoder`, `ForceJEPA`,
`GeometryMasks`, `FrozenForceJEPA`) and `configs/xela-layout.json`. They import in the valve venv without any
external checkout. Everything else is not portable to the valve env: the trainer, episode format, fusion, world
model and CEM are hard-wired to 22 joints (UR5e + Allegro), a 69-D proprio with palm pose, 10 Hz absolute joint
targets and Isaac Lab; Shane's valve task has no Isaac Gym port; none of his checkpoints or datasets are in the
repository.

**Encoder training (`train_encoder.py`, stage `train_encoder`).** See the module docstring for the differences
from `JEPA-Tactile/scripts/train_force_jepa.py` (shard windows, input scale, contact-balanced sampling,
active-taxel loss weight, patch-block masks, held-out-env gates and probes). Checkpoint format is JEPA-Tactile's
`force-jepa-v1`, so `FrozenForceJEPA` loads it.

**Tokenizer seam.** `models.py`: `ForceJepaEncoder` (adapter with the `encode -> {patch, pooled}` interface),
`build_tokenizer(kind="force_jepa", encoder_ckpt=...)`, and a tokenizer *spec* `{kind, ckpt, input_scale}` that
`train_latent.py` stores in `latent.pt` (`"tokenizer"`); `precompute_latents.py` (`--tokenizer auto`),
`CEMValvePlanner`, `online_finetune.py` and the collector rebuild the front end from that spec. Latent checkpoints
without the key resolve to the pretrained encoder with their `encoder_input_scale` (v1-v3 checkpoints keep
working). The shards' `z_tac` only describes the encoder that ran at collection time: `train_latent.py` uses it
for the tactile statistics only when the spec matches, otherwise it estimates them from its own tokenizer
(`--tac_stats_batches`). The collector gained `--encoder {jepa,force_jepa,none}`, `--encoder_ckpt` and
`--override`; `meta.json` gained `tokenizer`, `overrides` and `valve_placement`.

**First real-data check (job 8459419, 4000 steps, batch 256, valve_v3 shards, RTX A5000, 23 min, fp32).** No
collapse; masked-prediction error on active taxels 0.27 with the visible context vs 2.08 with a zeroed context
(gain 7.8) and 0.82 with another sample's context. Held-out-env linear probes (R²):

| target | encoder pooled | encoder per-patch pooled | shard `z_tac` (pretrained, gain 100) | raw per-patch force sums (linear baseline) |
| --- | --- | --- | --- | --- |
| log1p(contact_mag) | 0.863 | 0.935 | 0.947 | 0.889 |
| per-patch load (18-D) | 0.336 | 0.613 | 0.704 | 0.751 |
| per-step valve rotation | 0.725 | 0.715 | 0.582 | 0.407 |

So after a short run the valve-trained encoder is better on rotation and worse on load localisation than the
pretrained encoder with the gain; the pooled vector has an effective rank of 3.7 (mean pooling over 368 taxels
dilutes single-pad contacts). It is not a demonstrated improvement yet.

**Commanded rotation.** `ValveObjectiveCfg.target_angle / target_tol / lam_overshoot` (default `None` = the
maximise-rotation objective, unchanged). With a target the planner accumulates `rot_est`, a non-privileged
estimate of the wheel rotation since the episode start (the `ValveRotHead` on consecutive live latents; without a
head the live wrist-roll change while in contact), and the rotation term becomes the tracking term `track`
(see "Review fixes, second pass" below for its final form). `eval_valve.py --target_angle_deg/--target_tol_deg` adds the `target_*` metrics;
`--approach_pose true` drives the approach prior with the true valve pose (privileged, diagnosis only);
`NominalValveEnv` now also hides the per-env axis tilt. Stage `stage_eval_target` (in `rot_head.sbatch`).

**Slurm.** `stages.inc`: `ENCODER_KIND`, `ENCODER_STEPS/BATCH/DATA_DIRS/RUN_DIR/CKPT`, `COLLECT_ENCODER`,
`TASK_OVERRIDES`, `EVAL_PLACEMENT_SEED`, `TARGET_ANGLES_DEG`, `TARGET_TOL_DEG`, `TARGET_EVAL_TRUE_POSE`;
`run_pipeline.sh` chain `smoke_valve -> collect -> [train_encoder] -> train_latent -> train_predictor -> online
-> [rot_head] -> eval -> videos` (`--with-rot-head`); `mini_pipeline.sh` runs the encoder stage with
`ENCODER_KIND=force_jepa` and the rotation head + one commanded-angle eval with `MINI_ROT=1`. With the default
settings every command line is the same as before.

**Hardening after the first review pass.** The tokenizer spec also carries the sha256 of the encoder checkpoint
(`build_tokenizer_from_spec` refuses a checkpoint whose content changed under an existing latent model);
`ForceJepaEncoder.encode` sanitises non-finite input (the upstream `ForceEncoder` raises on it); `stage_rot_head`
only uses online-round latents written by the current latent checkpoint (`ONLINE_DATA_DIR` is not EXP-specific
by default); `stage_eval_rot` adds a `--zero_taxels` row for the rotation-head planner;
`train_latent.sbatch` 4 h -> 6 h. `train_encoder.py` gathers its input statistics over all shards and takes its
initial / final diagnostics and probes on the shard with the most contact: one shard is one slice of the
lock-step episode cycle, and the approach slice has no contact (first GPU mini run: 60 collected steps contain
no contact at all, so the mini pipeline collects 180 steps with `ENCODER_KIND=force_jepa`).

**Scene variation (env + scripted policy).** New cfg keys `valveTiltNoiseDeg: [yaw, pitch]` and
`valveTiltCenterDeg: [yaw, pitch]` (degrees, default 0): the valve actor is rotated about the hub by
`Rz(yaw) Rx(pitch)`, drawn once per env index from `valvePlacementSeed` through a generator of its own
(`draw_valve_tilt_unit`), so position draws and the default scene are unchanged (the 64-env smoke JSON is
bit-identical to the pre-change code). Env attributes: `valve_quat` (N,4 xyzw), `valve_axis` (N,3),
`valve_tilt_deg` (N,2), `valve_quat_nominal`, `valve_axis_nominal`, `variation_settings()`.
`ScriptedValvePolicy` works in a per-env task frame (the world rotated back by `valve_quat` about the hub), a
strict no-op for identity quaternions. `NominalValveEnv` gives the approach prior the nominal position and the
nominal (tilt-centre) orientation. `render_dataset.py` composes the replay env with the dataset's overrides,
reproduces the tilt of the chosen envs and checks against `meta.json` `valve_placement`.

Scripted `fingers` preset, eval mode, 300 steps (success / mean rotation / first-contact step):

| overrides (`task.env.` omitted) | envs | success | rotation | first contact |
| --- | --- | --- | --- | --- |
| defaults | 64 | 1.000 | 196° | 81 |
| `valveTiltNoiseDeg=[5,5]` / `[10,10]` / `[15,15]` | 64 | 1.000 / 0.984 / 0.844 | 193° / 182° / 150° | 96 / 110 / 110 |
| `valvePosNoise=[0.03,0.02,0.03]` / `[0.05,0.03,0.05]` | 64 | 0.984 / 0.953 | 180° / 168° | 93 / 101 |
| `resetDofPosRandomIntervalArm=0.1` / `0.2` | 64 | 1.000 / 1.000 | 196° / 192° | 88 / 111 |
| **recommended**: `valveTiltNoiseDeg=[15,7.5] valveTiltCenterDeg=[0,7.5] valvePosNoise=[0.04,0.02,0.03] resetDofPosRandomIntervalArm=0.075` | 3 × 256 | 767 / 768 | 192–194° | 82–83 |
| aggressive: `valvePos=[0.0,-0.18,0.70] valveTiltNoiseDeg=[20,10] valveTiltCenterDeg=[0,5] valvePosNoise=[0.05,0.03,0.04] resetDofPosRandomIntervalArm=0.1` | 2 × 256 | 0.996 / 0.992 | 195° | 91–92 |

The limits are geometric: with the wheel pitched down (or the hub low) the forearm (`iiwa7_link_5`) lands on
the table (pitch −10° over yaw ±15°: 0.68 success; −15°: 0.11), with pitch ≥ +20° or yaw ±30° the arm runs out
of reach. Hence the recommended profile biases the pitch range upward (0..15°) instead of using symmetric
noise. Arm start noise never reduced success but starts episodes in collision (about 2 % at 0.075, 4 % at 0.1,
8 % at 0.15–0.2). Collect mode under the recommended profile: in-contact fraction 0.311 (defaults 0.332),
success at episode end 0.794 (0.839). The scripted policy driven by the nominal pose (the CEM approach prior)
still touches the wheel in ≥ 97.7 % of envs, with its own success 0.84–0.87 under the recommended profile vs
0.90–0.93 in the default scene (128 envs, ±3 points run to run). Placement and tilt remain per env index (the
valve is a fixed-base articulation); only the wheel start angle and the arm / hand start pose change per
episode. `smoke_test_valve.py` prints the variation settings and a per-bin breakdown; its acceptance thresholds
already fail at the committed code (first-contact step ≤ 65, sensorised share), so stage S0 needs
`SMOKE_EXTRA_ARGS=--no_assert` (or `--from collect`).

**Review fixes (two of four reviewers; job-independent, all covered by tests).** `precompute_latents.py` stores
a fingerprint (sha256 of the latent checkpoint, tokenizer spec, identity of the raw dataset) in the latents
`meta.json` and recomputes shards whose fingerprint differs instead of skipping them by file name;
`online_finetune.py` always recomputes the latents of a re-collected round; `stage_rot_head` accepts online
latents by that fingerprint. `train_latent.py` refuses to train a pretrained-encoder latent on shards collected
with `--encoder none` / `force_jepa` without an explicit gain (their `meta.json` records 1.0, the degenerate
setting) and `stage_train_latent` passes `--encoder_input_scale $ENCODER_INPUT_SCALE` for `ENCODER_KIND=jepa`;
the tokenizer statistics are stratified over all training shards. `train_encoder.py` sanitises non-finite
taxels, writes an `encoder.last.pt` snapshot at every evaluation, evaluates on the training envs when the
held-out envs have no contact, and writes `encoder.rejected.pt` (never `encoder.pt`) when the representation
collapsed (exit 3) or there was nothing in contact to judge it on (exit 4). `raw_patch` in the probes is a raw
linear baseline, not an information ceiling (the encoder exceeds it on the rotation target).

**Review fixes, second pass (commanded angle, Slurm drivers).**
- *Tracking term.* The first version scored only the rotation summed over the horizon, so every plan with the
  right total scored the same and nothing rewarded standing still on the target (a reviewer's best-case CPU
  replay - perfect model, wheel follows the wrist - held the target only within a ±6° random walk). The term is
  now the mean over the plan steps of the asymmetric distance between the remaining angle and the rotation
  predicted up to that step, and once `target_reached` the arm plan is re-centred on zero (arm actions are
  per-step increments) with its sampling std multiplied by `hold_sigma_scale` (0.25).
- *Rotation estimate.* `train_rot_head.py` now validates what the commanded-angle planner uses, the head
  ACCUMULATED over a held-out shard (`integral_eval`, printed by `stage_rot_head`, in `report.py`). On the v3
  artefacts (100-step slices): scripted data - when the true wheel crosses 45 / 90 / 135° the estimate fails to
  get there in 3 / 0 / 0 % of envs and is about 1.5° late; CEM-driven data (online round 2) - it fails to get
  there in 17 / 33 / 75 %, and when it does the wheel is already more than 10° past in 23 / 44 / 33 %. The
  estimate, not the tracking term, bounds how accurately a commanded angle can be hit.
- *Hand-over.* `CEMValvePlanner(handover="grasp")` / `eval_valve.py --handover grasp` hands over when the prior
  enters its GRASP phase instead of at the first tactile contact; row `cem_<EXP>_rot_graspho`. Motivation: in
  the 8-env mini runs under the recommended variation profile the nominal-pose prior made first contact at
  step ~46 in 3 of 8 envs, while the true-pose prior and the scripted policy touch after step 60, i.e. those
  contacts are bumps on the way in, and "first touch" hands that pose to the planner.
- *Evaluation.* The planner's estimate is compared with the true rotation of the same frame;
  commanded-rotation runs are written to `summary_target.md` (in `summary.md`, `success_rate` means "ever
  ≥ 45°").
- *Drivers.* `best_predictor_ckpt` ignores a `predictor_online.pt` older than `latent.pt` / `predictor.pt`;
  `ONLINE_DATA_DIR` defaults to `data/valve_online_$EXP`; `ENCODER_KIND` is validated, `run_pipeline.sh` rejects
  `--from` / `--to` stages that are not part of the chain, and `stage_train_latent` refuses to overwrite a latent
  model trained on the other encoder kind (`ALLOW_ENCODER_CHANGE=1`); `precompute_latents.py` removes latent
  shards without a raw shard and refuses a `--shards` subset run on a directory with another fingerprint;
  `stage_rot_head` checks the fingerprint of `$LATENTS_DIR` too; `rot_head.sbatch` 12 h; `report.py` shows the
  encoder gates and probes, the rotation-head rows, the commanded-rotation table and the accumulated-estimate
  validation.

**Tests.** `tests/test_encoder.py` (14 tests, CPU): window gathering vs `make_window`, split/balance, encoder
training + checkpoint, tokenizer + specs, latent -> precompute -> predictor -> planner on the force-JEPA
tokenizer, collector encoder choices, encoder hash guard, contact-free shards, held-out envs without contact,
rejected runs, non-finite taxels, stale latents, pretrained-gain guard, stratified tokenizer statistics.
`tests/test_cem.py::test_target_angle_tracking` (per-step tracking, plan shape, hold damping) and
`::test_handover_at_grasp_phase`.

### 14.14 Closed-loop diagnostics on the v3 models; rotation odometer and brake hold for commanded rotation (2026-11-18)

The v4 chain (14.13) needs about a day. While it ran, the existing **v3** models (pretrained Tactile-JEPA
encoder, default scene, `runs/latent/v3/latent_rot.pt` + `runs/predictor/v3/predictor_online.pt`) were used
to answer what the 60-step mini runs cannot: does the code as merged still reproduce v3, what does the scene
variation cost, and does "turn by X and hold" work at all. All runs: 64 envs × 300 steps, seed 0, results in
`$TACJEPA_WORK/runs/eval_v3var/<tag>/` (table: `python $TACJEPA_WORK/tmp/diag/tab_all.py`); per-step traces
of 32/64-env runs in `$TACJEPA_WORK/tmp/trace/*.npz`.

**Regression check.** `cem_v3_rot` re-run with the working tree of 14.13 reproduces the 2026-11-05 result
exactly: success 0.938, 118.7° mean rotation, and identical per-env first-contact and hand-over steps. The
merge, the tilt-capable scripted policy, the tokenizer seam and the commanded-angle code did not change the
maximise-rotation planner.

**Scene variation (v3 planner dropped into the v4 scene: tilt/position profile of 14.13, placement seed 1042).**

| policy | approach pose | hand-over | success ≥ 45° | mean rotation | first contact (step) |
|---|---|---|---|---|---|
| CEM, default scene (reference) | nominal | touch | 0.938 | 118.7° | 80.6 |
| scripted | true | – | 1.000 | 185.3° | 82.6 |
| CEM | nominal | touch | 0.766 | 87.6° | 66.8 |
| CEM | nominal | grasp | 0.688 | 76.7° | 66.7 |
| CEM | true | touch | 0.891 | 110.1° | 82.4 |

A planner trained in the default scene transfers to the tilted / shifted valve when the approach prior
knows the valve pose (0.89 vs 0.94). The blind nominal-pose approach costs 12 points (0.77): it touches the
wheel ~15 steps early, i.e. bumps it on the way in. Handing over at the prior's GRASP phase instead of the
first touch (14.13) makes it worse on v3 (0.69), so `touch` stays the default. `stage_eval_rot` now adds the
row `cem_<EXP>_rot_truepose` when a scene profile is set (`EVAL_ROT_TRUE_POSE`), so the v4 table separates
"the blind approach missed" from "the planner failed after the touch".

**Tactile encoders, like for like** (`$TACJEPA_WORK/tmp/diag/probe_encoders.py`: the same 24k taxel windows
for every encoder, 70 % in contact, ridge probes fitted on the training envs and scored on held-out envs;
on `valve_v4` the held-out envs have valve poses the probes never saw). Per-patch-pooled tokens (18 × 192):

| encoder | data | contact R² | per-patch load R² | wheel rotation per step R² |
|---|---|---|---|---|
| ForceJEPA trained on valve_v4 (20k steps) | valve_v4 | 0.90 | 0.70 | **0.74** |
| pretrained Tactile-JEPA (gain 100) | valve_v4 | 0.92 | **0.89** | 0.51 |
| ForceJEPA with random weights (control) | valve_v4 | 0.93 | 0.88 | 0.58 |
| raw per-patch forces (linear, 108-D) | valve_v4 | 0.68 | 0.66 | 0.40 |
| ForceJEPA trained on valve_v4 | valve_v3 | 0.93 | 0.68 | **0.85** |
| pretrained Tactile-JEPA | valve_v3 | 0.97 | **0.92** | 0.80 |
| ForceJEPA with random weights | valve_v3 | 0.96 | 0.86 | 0.78 |

With the pooled 192-D token (what the planner's `tac` readout targets) the gap on rotation is larger (v4 data:
0.74 vs 0.48 pretrained vs 0.53 random) and the valve-trained encoder is behind the pretrained one on
per-patch load (0.37 vs 0.54). So training on valve data buys the task-relevant temporal signal and costs static force fidelity; a
random-weight encoder of the same architecture is a strong baseline on everything static, which matches
Shane's finding. The probe table `train_encoder.py` prints is not reliable on varied-scene data: a patch that
no training env loads has zero variance there, the standardisation divides by 1e-8, and one held-out env that
does load it gives R² = −170 (`raw_patch`) / 0.08 (`encoder`, per-patch load) for the v4 encoder; the script
above drops such features, and so does `train_encoder.ridge_r2` now (features constant on the training envs are
dropped, per-dimension R² floored at −1; the v4 `metrics.json` was written before that fix).

**Commanded rotation with the 14.13 code does not work.** Within ±10° at the end of the episode: 0.08 at 45°,
0.08 at 90°, 0.19 at 135°; median final error 47 / 47 / 36°; for a 45° command the wheel ends at 79.5° on
average. Two independent causes, both visible in the traces:

1. *The estimate reads low.* The rotation head summed over the episode ends 23–37° below the true angle.
   CEM does not turn the wheel like the scripted policy: after the hand-over the mean non-wrist arm action is
   0.39 (scripted ROTATE: 0.025), and 42 % of all wheel motion happens in steps ≥ 6.9° (0.12 rad) per control
   step, which the scripted data contains in 0.2 % of its motion. Per-step gain of the head (estimated / true
   motion) by step size: 0.7 below 1.7°, 0.3–0.5 above.
2. *The hold does not hold.* When the estimate entered the band the true angle was right (median 83–93°), but
   those envs ended at a median of 115–126°. (a) Arm actions are position-target INCREMENTS
   (`allegro_kuka_base.pre_physics_step`: `target = prev_target + 10·dt·a`, clamped): the commanded target
   runs ahead of the joint, so "zero arm action" does not stop the wrist. (b) The fingers keep their (CEM)
   targets and push the wheel. (c) The hold ended whenever the estimate left the band, and planning resumed.

**What was tried on the estimator** (`$TACJEPA_WORK/tmp/rot_head_exp/`: v3 latents, one whole CEM round held
out, the estimate replayed over whole 300-step episodes exactly like the planner). Share of the forward wheel
motion read on the held-out round, 2 seeds each:

| variant | forward gain | per-step R² | scripted data R² |
|---|---|---|---|
| latent pair, smooth-L1, 30 % CEM data (the 14.11 recipe) | 0.56 | 0.31 | 0.90 |
| latent pair, MSE or wide Huber, 30–70 % CEM data | 0.60–0.62 | 0.19–0.30 | 0.42–0.83 |
| latent pair + 4 frames of history | 0.58 | 0.24 | 0.90 |
| **latent pair + proprio pair (`zq`), 2 hidden layers, MSE** | 0.70 | 0.39 | 0.91 |
| proprio pair only (`q`: no touch at all) | 0.73 | 0.30 | 0.91 |
| GRU over the episode on latent + proprio | 0.66 | 0.41 | 0.92 |

The loss and the data mix are not the problem; the input is. With the pretrained-tactile latent, a head that
sees only the joint readings tracks the wheel as well as one that also sees the latent, and better than the
latent alone: on v3 the rotation estimate is proprioceptive, touch adds little (the `q` row is the ablation
`train_rot_head.py` now reports for every run, so v4 will show whether the valve-trained encoder changes
that). One hidden layer loses the scripted data when fitted with MSE on more CEM data (R² 0.80), two keep it.
A second CEM round adds little (band-entry score at 45 / 90°: 0.48–0.55 / 0.43–0.48 with one round, 0.55 /
0.47 with two). The fit is not the generalisation: the `zq` head reads 100 % of the motion on the envs it was trained
on and 79 % (57 % on fast steps) on held-out envs of the same rounds, and the closed loop looks like the
held-out number.

**Changes (`models.py`, `cem.py`, `train_rot_head.py`, `eval_valve.py`, `scripts/nexus`).**
- *Odometer head.* `ValveRotHead(inputs="z"|"zq"|"q", layers=1|2)`: `zq` adds the pair of normalised proprio
  vectors (non-privileged) to the latent pair. `train_rot_head.py` writes two heads into `latent_rot.pt`:
  `rot_head` (latent-only, the 14.11 recipe; the rotation TERM of the plan, evaluated on predicted latents) and
  `rot_odo` (`--odo_inputs zq`, 2 hidden layers, MSE, 50 % CEM data; `none` = no odometer). The planner uses
  `rot_odo` only for its running estimate `rot_est` (`ValveObjectiveCfg.rot_est_source`: `auto` = odometer >
  rotation head > wrist proxy; evaluated in float32), so the maximise-rotation objective is untouched.
- *Held-out data.* Online rounds now hold out one env in five over ALL shards (whole CEM episodes) instead of
  the last shard: the heads see the last third of a CEM episode for the first time and the validation sees
  whole episodes. This also changes the training set of `rot_head`, so `cem_<EXP>_rot` is not comparable
  run-for-run across this change (v3 re-check below: no regression). The rollout check still uses only the
  last shard of the held-out envs, which the predictor has not seen either.
- *Validation of the estimate* (`integral_eval`, per directory and pooled over the rounds as `val_online_all`,
  for the estimator in use and for the variants `plan_head` / `z` / `zq` / `q`): share of the wheel motion
  read per step (overall, fast steps, forward, backward; also on the estimator's own training envs), median
  final error of the episodes that turned ≥ 30°, and per target where the true wheel is when the estimate
  says "target" (within / past / short of the tolerance) and how often it never gets to the point where the
  brake begins. `stage_eval_target` prints warnings from these numbers; `report.py` tabulates them.
- *Brake hold* (`ValveObjectiveCfg.hold_mode="brake"`, the default; `"plan"` = the 14.13 behaviour). The
  planner tracks the arm position targets its own executed actions command (`arm_target`: the env's rule,
  including the action of a terminal frame that the env applies on top of the reset pose; limits and
  increment size come from the env through `eval_valve.make_policy`). Once `rot_est ≥ target − hold_margin`
  (default: the tolerance) while the planner is in control, the hold is LATCHED until the episode ends and the
  latched envs execute, instead of the CEM plan: arm = pull each joint's target back onto the joint (once per
  joint, then no more increments), hand = targets set to the current finger positions.
- *Evaluation.* `eval_valve.py` records per run which estimator fed `rot_est`, the hold mode, how many envs
  held, the true angle and the estimate's error when the hold began, and how far the wheel still travelled
  (`hold_*` metrics; `summary_target.md` and `report.py` show them). `--target_hold_margin_deg` /
  `TARGET_HOLD_MARGIN_DEG` set where the brake begins.

**What did not help** (all on v3, target 90°, traced): a calmer arm (CEM arm std 0.1 instead of 0.3: estimate
error unchanged, within ±10° 0.08–0.12); limiting the non-wrist arm actions to ±0.05 and the wrist to ±0.25
after the hand-over, with either hand-over rule (the planner then hardly turns the wrist: 41–50 % reach 45°,
and both estimators are far out of distribution, the latent-only head by +100°); freezing the finger targets
instead of relaxing them (0.11 vs 0.20 within ±10° at 64 envs); an anti-wind-up limit on the commanded target
(fewer jumps, 13 % instead of 39 % of the motion in steps ≥ 6.9°, but no better end result in 32-env runs).

**Result on v3** (default scene, 64 envs × 300 steps, seed 0; "within" = final angle within ±10° of the command):

| target | 14.13 code (latent head, plan hold) | + odometer, plan hold | + odometer + brake hold |
|---|---|---|---|
| 45° | 0.08 within, median error 47° | 0.14, 43° | **0.58, 8°** (over 0.27, under 0.16) |
| 90° | 0.08, 47° | 0.08–0.14, 41–42° | **0.28, 19°** (over 0.34, under 0.38) |
| 135° | 0.19, 36° | 0.11, 49° | 0.17, 36° (over 0.23, under 0.59) |

- The odometer alone removes the bias of the estimate (signed error at the end −23…−37° → −5…−17°) but not the
  misses; the brake hold with the old estimate (first version of the hold) gets 0.22 at 90°: it starts braking
  late, true angle +4° past the target instead of −4° before it. Both together give the last column.
- With the brake hold 81 / 70 / 42 % of the envs get to the brake point; of those 69 / 36 / 22 % end within
  ±10°. When the hold begins the true wheel is 6 / 4 / 9° before the target (median) and the estimate is
  within 2 / 6 / 10° of the truth (median), and the wheel then travels another 8 / 4 / 3° (median). Contact at
  the end of the episode rises from 0.1 to 0.33–0.48 (the relaxed hand stays on the wheel).
- A larger brake margin (15°) is worse (0.36 / 0.27 / 0.16), so the margin stays at the tolerance.
- Maximise-rotation with the re-trained heads: success 0.953, 118.4° (reference 0.938, 118.7°): unchanged.
- The estimator validation written by the new `train_rot_head.py` on v3, pooled over the held-out envs of the
  three rounds: `zq` reads 0.79 of the motion (0.57 on fast steps), final error median 12.6°, true wheel
  within ±10° when it says 45 / 90 / 135° in 0.74 / 0.50 / 0.33; the latent-only plan head 0.60 (0.35),
  19.7°, 0.48 / 0.22 / 0.17; proprio only 0.78 (0.55), 10.3°, 0.74 / 0.44 / 0.33.
- `rot_est_abs_err_deg_mean` (estimate vs truth at the END of the episode) is not meaningful under the brake
  hold: after the latch the estimate keeps integrating a regime it never saw (relaxed fingers, braked arm) and
  nothing uses it. Read `hold_start_est_err_deg_median` / `hold_start_est_abs_err_deg_median` instead.

**What still limits "turn by X and stop"** (v3; v4 will show whether the valve-trained encoder moves any of it).
- 19 / 30 / 58 % of the envs never get to the brake point: in tracking mode the planner stalls or loses the
  wheel before it is there, and one wrist stroke caps the rotation near 120°, so 135° is mostly out of reach.
- The planner turns the wheel by impacts, not with a firm grasp (42 % of the motion in jumps ≥ 6.9° per step,
  contact persistence 0.3). That is what the estimator cannot follow (it reads 57 % of those jumps) and why
  the wheel is still moving 5.5° per step when the brake begins. A quasi-static regime (arm kept still, slow
  wrist) is what the scripted policy does; forcing it by clamping the planner's arm actions makes the planner
  stop turning (see "What did not help"), so it needs a change in the objective or in the data the predictor
  sees, not a clamp.
- One seed, 64 envs: the binomial standard error of a rate near 0.3 is 0.06.
- Everything here is the default scene. Under the v4 variation the blind approach misses more often (first
  table), which adds to the "never gets there" share.

**Reviews.** Two review rounds (three + two independent reviewers, each finding checked against the code and,
where possible, reproduced on CPU). Fixed from them: the estimator is scored where it claims the target (the
first metric rewarded under-reading); segments that start inside the band are not counted; per-segment end
values; the odometer runs in float32 (bf16 autocast cost ~0.7° per episode with a constant sign); held-out and
training-env gains are reported side by side; the brake pulls each joint back once and then stops commanding it
(re-centring on every step turned the offset between the tracked and the real target into a creep of ~10° of
wrist roll per hold, which carried the wheel); the tracked target accounts for the terminal-frame action the
env applies after a reset; non-positive targets are rejected; install-order guards (`train_rot_head.py` needs
the new `models.py`, a raw `rot_odo` in a checkpoint raises); an online round with one env is training-only.
Stated, not changed: the plan head is re-trained on the new split; the gains describe the turning phase only.

**Tests.** `tests/test_cem.py` (18): `test_rot_est_odometer`, `test_valve_rot_head_inputs`,
`test_hold_brake_latch`, `test_hold_brake_stops_the_arm` (the planner against an arm that follows the env's
increment rule: the joints come to rest although the tracked target is offset, and the tracked target follows
the env through a reset). `tests/test_rot_head.py` (2, new): `integral_eval` on constructed trajectories
(under- and over-reading estimators score symmetrically) and `train_rot_head.main` on synthetic latent shards
(plan head + odometer written, splits, pooled validation, predictor rollout check, stale odometer dropped).
`tests/test_encoder.py::test_ridge_probe_ignores_train_constant_features`. All six CPU suites: 57 tests.

### 14.15 Collect profile "diverse" and staggered episode starts (2026-11-18)

Motivation (data audit of `valve_v3` / `valve_v4`, 2.46 M transitions each, ~8000 complete 300-step episodes):
the scripted behaviour policy turns the wheel slowly and smoothly (median 1.2° per step, 0.1 % of the wheel
motion in steps ≥ 6.9°, vs 42 % when CEM drives), almost only forward (96 % of moving steps), never stops on
an angle and holds, and always approaches the TRUE valve pose. All 2048 envs reset on the same steps, so each
100-step shard is one phase of the episode (in contact: 1 % … 56 % depending on the shard).

**`ScriptedValvePolicy(cfg={"collect_profile": "diverse"})`** (collect mode; `collect_valve_data.py
--collect_profile diverse`, `COLLECT_PROFILE=diverse`). Additions, all off in the default profile:
- *Fast strokes* (30 % of strokes, `fast_roll_mag_range` 0.6–1.0, `fast_max_roll_step` 0.8, `max_roll_lead`
  1.2). With the default roll clamp / lead the arm's PD lag caps a stroke near 4.7°/step; these values reach
  ~8°/step.
- *Speed changes within a stroke* (2 % per step): pause / slow / fast, direction kept.
- *Stop and hold* (new phase 5 HOLD, 35 % of strokes, at 20–90 % of the stroke, 20–90 steps): the arm targets
  are pulled back onto the joints once and then left alone, and the fingers relax (60 %) or keep the grip, i.e.
  the CEM planner's brake hold of 14.14. Afterwards the stroke resumes (30 % of those in reverse for 0.1–0.6 rad)
  or the hand releases (30 %, or when contact was lost).
- *Nominal-pose approach* (30 % of episodes): the first approach aims at the cfg valve pose (`valvePos`, tilt
  centre), like the planner's approach prior; its first contact or a failed insertion ends it (release,
  re-approach on the true pose).
- 8 % fully random episodes (default 5 %), 20 % of strokes in the roll-off direction (default 15 %).

**`--stagger_starts` / `COLLECT_STAGGER=1`**: after the initial reset every env's episode timer starts at a
random step, so episodes are out of phase across envs (the first episode of each env is truncated).

**Equivalence.** With the default profile the policy draws the same random numbers and produces the same
actions as before: a 256-env × 300-step collection is byte-identical to the old code, in collect mode and in
the scripted policy's eval mode (which the planner's approach prior uses). `--policy_cfg '{...}'` overrides
individual policy keys; the profile, the flag and the relevant keys are written to `meta.json`.

**Measured** (2048 envs × 1200 steps, v4 scene profile, seed 42; default profile with synchronised starts in
brackets, from `valve_v4`):

| | diverse + stagger | default |
|---|---|---|
| wheel motion in steps ≥ 3.8° / ≥ 6.9° | 30 % / 11 % | 0.6 % / 0.1 % |
| backward share of moving steps | 6.8 % | 4.1 % |
| rows in a HOLD | 3.6 % | 0 |
| rows in contact with the wheel standing still | 3.3 % | 2.4 % |
| rows in contact during the approach (bumps) | 1.6 % | 1.1 % |
| rows in contact (all) | 21 % | 32 % |
| contact share per shard | 22–24 % (first shard 5 %) | 1–56 % |
| complete scripted episodes turning ≥ 45° / ≥ 90° | 78 % / 65 % | 86 % / 80 % |

The price is about a third less contact data per transition (holds, re-approaches after nominal bumps, more
random episodes) and fewer long strokes; collecting 1.5× as many steps restores the volume (about 3 minutes of
simulation per 2.5 M transitions). Not covered: the CEM planner's jumps come from whole-arm pushes, these from
fast wrist rolls; whether the predictor and the rotation estimate trained on this data close the gap has to be
measured with a full chain (`COLLECT_PROFILE=diverse COLLECT_STAGGER=1 bash scripts/nexus/run_pipeline.sh
--exp v5 ...`). Test: `tests/test_collect_cpu.py::test_staggered_starts_and_profile_meta`.
