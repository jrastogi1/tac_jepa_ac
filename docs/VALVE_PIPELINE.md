# Running the valve pipeline on the UMIACS Nexus cluster

How-to for teammates: setup, running every stage, where outputs land, how to
read the numbers, how to make videos, and what to do when something breaks.
The *method* (models, losses, planner objective, data format) is specified in
[`valve_pipeline_design.md`](valve_pipeline_design.md); this page only covers
operating it. All paths below are relative to the repo checkout
`$TACJEPA_REPO` (`/nfshomes/glcai/tac_jepa_ac`) unless stated otherwise.

## 1. Layout

| What | Where |
|---|---|
| git checkout (code only, home quota is nearly full) | `$TACJEPA_REPO` = `/nfshomes/glcai/tac_jepa_ac` |
| venv, Isaac Gym binary, caches, data, runs, videos, logs | `$TACJEPA_WORK` = `/fs/gamma-scratch/glcai/tac_jepa_ac` |
| python 3.8 venv | `$TACJEPA_WORK/env` |
| Isaac Gym Preview 4 (TacSL build) | `$TACJEPA_WORK/IsaacGym_Preview_TacSL_Package` (NFS master copy) |
| Slurm logs | `$TACJEPA_WORK/logs/<jobname>-<jobid>.out` |
| cluster scripts | `scripts/nexus/` |
| pipeline code | `manifeel-isaacgymenvs/isaacgymenvs/tasks/allegro_kuka/predictor_pipeline/` |

Never write large files under `/nfshomes` (about 2 GB free). Everything the
scripts produce goes under `$TACJEPA_WORK`.

## 2. One-time setup (login node)

```bash
cd /nfshomes/glcai/tac_jepa_ac
bash scripts/nexus/download_isaacgym.sh   # Google-Drive tarball -> $TACJEPA_WORK/IsaacGym_Preview_TacSL_Package
bash scripts/nexus/setup_env.sh           # venv + pinned deps (requirements-nexus.txt) + editable repo installs
```

`setup_env.sh` is idempotent; re-run it after pulling a requirements change.
It ends with an import check (`isaacgym`, `torch 2.4.1+cu121`, `tactile_ssl`).

Tactile-JEPA weights come from the Hugging Face hub
(`Tactile-JEPA/tactile-jepa-xela`, file `pretrain/encoder.safetensors`) and are
cached under `$HF_HOME = $TACJEPA_WORK/cache/hf`. Compute nodes have no
internet, so every job runs with `HF_HUB_OFFLINE=1` and the cache must be
populated once from the login node (it already is; to refresh it run
`python manifeel-isaacgymenvs/smoke_test_tactile_jepa.py --steps 10 --device cpu`
with `HF_HUB_OFFLINE` unset).

## 3. Every session

```bash
cd /nfshomes/glcai/tac_jepa_ac
source scripts/nexus/env.sh            # modules, venv, caches on scratch, PYTHONPATH, Vulkan ICD
source scripts/nexus/stage_isaacgym.sh # node-local copy of Isaac Gym (see caveat)
cd manifeel-isaacgymenvs               # all python entry points run from here
```

**NFS staging caveat.** Isaac Gym's carb plugin loader segfaults when the
package is imported from NFS (`unknown type for the object ...` spam followed by
SIGSEGV). `stage_isaacgym.sh` rsyncs the package to node-local disk
(`/scratch0/$USER/...`, falls back to `/tmp`) and puts that copy first on
`PYTHONPATH`; it is incremental (seconds). Batch jobs do this automatically via
`common.sbatch.inc`, interactive shells must source it on every node.
`import isaacgym` works on the login node (no GPU: creating a sim does not), so
`--help`, unit tests and dry runs can be done there.

Rules the code follows (keep them when adding entry points): python 3.8 syntax and
`import isaacgym` before `import torch`. The pipeline modules can be invoked by file
path (`python isaacgymenvs/tasks/allegro_kuka/predictor_pipeline/<module>.py`, what the
sbatch scripts do) or as modules
(`python -m isaacgymenvs.tasks.allegro_kuka.predictor_pipeline.<module>`);
`isaacgymenvs/tasks/__init__.py` imports isaacgym before the task modules so both work.

## 4. Stages and scripts

Every stage is one sbatch script in `scripts/nexus/` (gamma account/partition,
QoS `medium`, 1 GPU, 8 CPUs, 48 GB). The scripts are thin wrappers around the
stage functions in `scripts/nexus/stages.inc`, which hold the exact production
command lines; `mini_pipeline.sh` runs the very same functions with tiny sizes.

| Stage | Script (job name) | Time | Runs | Output |
|---|---|---|---|---|
| S0 smoke | `smoke_valve.sbatch` (`tacjepa-smoke-valve`) | 30 min | `smoke_test_valve.py --num_envs 16 --steps 300` | log line `SMOKE TEST PASSED` |
| S1 collect | `collect.sbatch` (`tacjepa-collect`) | 6 h | `collect_valve_data.py --task AllegroKukaXelaValve --num_envs 2048 --total_steps 1200 --shard_steps 100 --policy mixed` | `$TACJEPA_WORK/data/valve/shard_*.npz`, `meta.json` (~9 GB) |
| S2 latent | `train_latent.sbatch` (`tacjepa-train-latent`) | 4 h | `train_latent.py --exp v1 --steps 15000` | `runs/latent/v1/latent.pt`, `metrics.json`, `tb/` |
| S2b+S3 predictor | `train_predictor.sbatch` (`tacjepa-train-predictor`) | 4 h | `precompute_latents.py` then `train_predictor.py --exp v1 --steps 20000` | `runs/latent/v1/latents/shard_*_z.npz`; `runs/predictor/v1/predictor.pt`, `metrics.json` |
| S5 online | `online.sbatch` (`tacjepa-online`) | 6 h | `online_finetune.py --rounds 3` (256 envs x 300 CEM steps, 4000 train steps, eval 64 envs per round) | `runs/predictor/v1/predictor_online.pt`, `runs/predictor/v1/online/metrics.json`, `data/valve_online/round_*` |
| S6 eval | `eval.sbatch` (`tacjepa-eval`) | 2 h | `eval_valve.py` for `cem`, `scripted`, `random`, `cem --zero_taxels` (+ `cem` with the offline predictor when an online one exists, + `ppo` when a baseline checkpoint exists); 64 envs x 300 steps, seed 0 | `runs/eval/<name>.json`, row appended to `runs/eval/summary.md` |
| S7 videos | `videos.sbatch` (`tacjepa-videos`) | 1 h | `record_demo.py` for `cem` and `scripted`, 4 envs x 300 steps, 640x480 @ 30 fps | `videos/cem_v1/`, `videos/scripted/` (`env_*.mp4`, `tiled.mp4`, `summary.json`); `tiled.mp4` copied to `demo_videos/` |
| baseline | `ppo_baseline.sbatch` (`tacjepa-ppo-baseline`) | 12 h | `train.py task=AllegroKukaXelaValve train=AllegroKukaXelaValvePPO headless=True num_envs=4096 max_iterations=3000 experiment=valve_ppo` | `runs/valve_ppo_<date>/nn/valve_ppo.pth` (best) and `last_valve_ppo_ep_*.pth` |

`eval` and `videos` use `predictor_online.pt` when it exists, else
`predictor.pt` (`stages.inc: best_predictor_ckpt`). The eval run names are
`cem_v1`, `scripted`, `random`, `cem_v1_zero_taxels`, `cem_v1_offline`, `ppo`.

### Sizes and paths are environment variables

All production defaults live at the top of `scripts/nexus/stages.inc` and can
be overridden when submitting (sbatch exports your environment):

```bash
EXP=v2 sbatch scripts/nexus/train_latent.sbatch                # runs/latent/v2
COLLECT_NUM_ENVS=512 COLLECT_STEPS=600 sbatch scripts/nexus/collect.sbatch
LATENT_STEPS=3000 sbatch scripts/nexus/train_latent.sbatch
PRED_STEPS=5000 sbatch scripts/nexus/train_predictor.sbatch
EVAL_NUM_ENVS=32 EVAL_STEPS=300 sbatch scripts/nexus/eval.sbatch
COPY_DEMOS=0 sbatch scripts/nexus/videos.sbatch
```

Main variables: `EXP` (run tag, default `v1`), `SEED` (42), `DATA_DIR`,
`COLLECT_NUM_ENVS/COLLECT_STEPS/COLLECT_SHARD_STEPS/COLLECT_POLICY`,
`LATENT_STEPS/LATENT_BATCH`, `PRED_STEPS/PRED_BATCH`,
`ONLINE_ROUNDS/ONLINE_NUM_ENVS/ONLINE_STEPS/ONLINE_TRAIN_STEPS/ONLINE_EVAL_ENVS`,
`EVAL_NUM_ENVS/EVAL_STEPS/EVAL_SEED/EVAL_PREFIX`,
`VIDEO_NUM_ENVS/VIDEO_STEPS/VIDEO_FPS/VIDEO_WIDTH/VIDEO_HEIGHT/VIDEO_PREFIX`,
`PPO_NUM_ENVS/PPO_MAX_ITERS/PPO_EXP/PPO_CHECKPOINT`, `ENCODER_INPUT_SCALE`
(see below), and `<STAGE>_EXTRA_ARGS` (appended verbatim to the python command,
e.g. `COLLECT_EXTRA_ARGS=--overwrite`).

### Tactile-JEPA input gain (`ENCODER_INPUT_SCALE`, default 100)

The frozen Tactile-JEPA encoder normalises its input with the statistics of the
real XELA sensor (per-axis std of roughly 100 raw units), while the simulated
taxels are `tanh`-bounded to [-1, 1] (`taxelForceScale` 0.1, `taxelNormalize`
true in the valve task config). Fed as is, the pooled JEPA latent of simulated
windows varies by about 2e-4 per dimension across samples (half an fp16
quantum, so the stored `z_tac` targets would be quantisation noise). Measured
on valve shards, a gain of 100 on the window before the encoder raises that to
1.4e-2 per dimension with a clear separation between high- and low-contact
windows, which is why the collect stage passes
`--encoder_input_scale $ENCODER_INPUT_SCALE` (100). The value is recorded in
`meta.json` by the collector, stored in `latent.pt` by `train_latent.py`
(`--encoder_input_scale` overrides the meta value) and read from there by
`precompute_latents.py`, the CEM planner (eval, videos) and the online collect
rounds, so all stages see the same tokens. Change it only by re-collecting (or
pass `LATENT_EXTRA_ARGS="--encoder_input_scale X"` together with a matching
`COLLECT_EXTRA_ARGS`).

### Valve-trained tactile encoder (`ENCODER_KIND=force_jepa`)

Instead of the frozen pretrained (magnetic-domain) Xela encoder and its gain, the
tactile front end can be a JEPA encoder **trained on the valve shards
themselves**. The model is `ForceJEPA` from `JEPA-Tactile/` (merged from
`merged-shane-jai`: a 4-layer per-taxel transformer, masked-taxel prediction,
EMA teacher); the training loop is `predictor_pipeline/train_encoder.py`
(JEPA-Tactile's own trainer cannot read valve shards). Exporting
`ENCODER_KIND=force_jepa` changes the chain as follows:

| Stage | What changes |
| --- | --- |
| `collect` | `--encoder none`: `z_tac` in the shards is zero (the encoder does not exist yet). |
| `train_encoder` (new, `train_encoder.sbatch`) | `train_encoder.py` on `$DATA_DIR` (+ `$ENCODER_DATA_DIRS`) → `runs/encoder/$EXP/encoder.pt` (`force-jepa-v1`) and `metrics.json`. |
| `train_latent` | `--tokenizer force_jepa --encoder_ckpt $ENCODER_CKPT`; the tactile statistics are estimated from the tokenizer; the tokenizer identity is stored in `latent.pt` (`"tokenizer": {kind, ckpt, input_scale}`). |
| precompute, online, eval, videos, rot head | unchanged commands: every one rebuilds the tokenizer recorded in `latent.pt`. |

`encoder.pt` is referenced by absolute path from `latent.pt`; do not move or
delete it while a latent checkpoint that depends on it is in use.

`train_encoder.py` holds out every tenth env (= held-out valve placements) and
writes three gates plus linear probes to `metrics.json`:

- `evaluated_on_contact` (the diagnostics saw in-contact windows; otherwise exit
  code 4), `not_collapsed` (pooled feature std; a collapsed encoder exits with
  code 3), `context_used` (masked-prediction error on active taxels is lower
  with the visible taxels than with a zeroed context), `beats_initial`. A run
  that fails one of the first two writes `encoder.rejected.pt` instead of
  `encoder.pt`, so the chain stops and no later stage can pick it up;
- held-out R² of ridge probes from the pooled tokens (`encoder`), the per-patch
  pooled tokens (`encoder_patch_pool`), the shards' stored `z_tac` (the
  pretrained encoder, when present) and the raw per-patch force sums of the
  first and last frame (`raw_patch`, a raw linear baseline, not an upper bound)
  to: contact magnitude, per-patch load and the per-step valve rotation.

Read the probes before trusting a run: the encoder is only worth swapping in if
its rows are at least as good as the `z_tac` rows.

### Scene variation (`TASK_OVERRIDES`, `EVAL_PLACEMENT_SEED`)

`TASK_OVERRIDES` is a space-separated list of hydra task overrides that is passed
to smoke, collect, the online rounds, eval and videos, and recorded in
`meta.json` (`overrides`, `valve_placement`: hub position and base orientation
of every env). What can vary:

| What | Key | When it is drawn |
| --- | --- | --- |
| valve start angle | `valveInitAngleRandom` (always on: uniform over the full circle) | every reset |
| arm / hand start pose | `resetDofPosRandomIntervalArm`, `resetDofPosRandomIntervalFingers` | every reset |
| valve position | `valvePosNoise` (± metres around `valvePos`) | once per env index (`valvePlacementSeed`) |
| valve axis orientation | `valveTiltNoiseDeg` (± degrees yaw, pitch) | once per env index (`valvePlacementSeed`) |

The valve is a fixed-base actor, so position and tilt are fixed for the life of
an env; a 2048-env collection therefore contains 2048 distinct placements.
`EVAL_PLACEMENT_SEED` makes eval and videos draw their placements from another
seed, i.e. evaluate on placements the data never contained (without it the
64 eval envs reuse the first 64 collection placements).

Validated profile (scripted policy 767/768 successes over three 256-env runs,
contact and speed as in the default scene; design doc 14.13 has the sweep and
the geometric limits):

```bash
export TASK_OVERRIDES="task.env.valveTiltNoiseDeg=[15,7.5] task.env.valveTiltCenterDeg=[0,7.5] task.env.valvePosNoise=[0.04,0.02,0.03] task.env.resetDofPosRandomIntervalArm=0.075"
export EVAL_PLACEMENT_SEED=1042
```

i.e. yaw ±15°, pitch 0..15° (pitching the wheel downward puts the forearm on
the table), hub ±4 / 2 / 3 cm, arm start noise 0.075. The smoke stage's
acceptance thresholds fail at the committed code already, so pass
`SMOKE_EXTRA_ARGS=--no_assert` (or start the chain `--from collect`).

Collection behaviour (design doc 14.15): `COLLECT_PROFILE=diverse` adds fast
strokes, stop-and-hold phases (brake + relaxed fingers, like the planner's
hold), reverse strokes and nominal-pose approaches to the scripted behaviour
policy; `COLLECT_STAGGER=1` puts the envs' episodes out of phase so every
shard mixes all phases. Both default to the v1-v4 behaviour, which they
reproduce byte for byte.

A full run with the valve-trained encoder, the variation profile, the rotation
head and the commanded-angle evaluations:

```bash
ENCODER_KIND=force_jepa DATA_DIR=$TACJEPA_WORK/data/valve_v4 \
ONLINE_DATA_DIR=$TACJEPA_WORK/data/valve_online_v4 EVAL_DIR=$TACJEPA_WORK/runs/eval_v4 \
SMOKE_EXTRA_ARGS=--no_assert \
    bash scripts/nexus/run_pipeline.sh --exp v4 --with-rot-head
```

### Commanded rotation (`stage_eval_target`)

By default the planner maximises rotation and "success" is ≥ 45°.
`eval_valve.py --target_angle_deg X [--target_tol_deg T]` instead commands
"turn the wheel by X and hold it" (design doc 14.13 / 14.14):

- **Estimate.** The planner keeps its own running estimate `rot_est` of how far
  the wheel has turned: the odometer head of `latent_rot.pt` (`rot_odo`, sees
  consecutive latents AND the consecutive joint readings; written by
  `train_rot_head.py`), else the rotation head on consecutive latents, else the
  wrist-roll proxy (`--obj_cfg '{"rot_est_source": "odo|head|wrist"}'` forces
  one).
- **Tracking.** It tracks the remaining angle at every plan step and penalises
  overshoot.
- **Hold.** Once the estimate is within the tolerance of the target
  (`--target_hold_margin_deg` / `TARGET_HOLD_MARGIN_DEG` to start earlier) the
  hold is latched for the rest of the episode: the arm's position targets are
  pulled back onto the current joints once (arm actions are target increments,
  so a zero action does not stop a wound-up wrist) and the finger targets are
  set to the current finger positions. `--obj_cfg '{"hold_mode": "plan"}'` gives
  the first version (keep planning with a damped arm), which did not hold.

The report gains `target_*` metrics (within-tolerance rate at the end of the
episode, reached rate, mean/median final error, over/undershoot rates) and
`hold_*` metrics (share of envs that got to the hold, true angle and estimate
error when it began, wheel travel afterwards); the run is listed in
`summary_target.md` (`success_rate` in `summary.md` means "ever ≥ 45°" and does
not describe these runs). `rot_head.sbatch` runs it for `TARGET_ANGLES_DEG`
(default `45 90 135`, tolerance `TARGET_TOL_DEG` 10) and, with
`TARGET_EVAL_TRUE_POSE=1`, once more with `--approach_pose true` (the approach
prior gets the true valve pose: privileged, diagnosis only).

Reference (v3 models, default scene, 64 envs, one seed): 58 % of the episodes
end within ±10° of a 45° command, 28 % of a 90° command, 17 % of 135° (the first
version: 8 / 8 / 19 %). What limits it: a fifth to a half of the envs never get
to the target (one wrist stroke caps the rotation near 120°), and the planner
turns the wheel in jumps the estimate reads only partly.

How well a commanded angle can be hit is bounded by the planner's rotation
estimate. `train_rot_head.py` validates it on held-out CEM-driven episodes
(whole episodes of one env in five of every online round): share of the wheel
motion it reads, final error, and per target where the true wheel is when the
estimate says "target" - for the estimator in use and for the variants
latent-only / latent + proprio / proprio-only (the last one says how much of
the estimate comes from touch). `stage_eval_target` prints warnings from these
numbers and `report.py` tabulates them; read them before interpreting the
`target_*` numbers. The fit on the training envs says nothing (it reads 100 %
there).

Maximise-rotation rows of `rot_head.sbatch`: `cem_<EXP>_rot`,
`cem_<EXP>_rot_zero_taxels` (taxels zeroed), `cem_<EXP>_rot_graspho`
(`--handover grasp`: the approach prior keeps control until its own GRASP
phase; worse than the default on v3 under variation) and, with a scene
profile, `cem_<EXP>_rot_truepose` (approach prior given the true valve pose:
the difference to `cem_<EXP>_rot` is what the blind nominal-pose approach
costs; v3 planner in the v4 scene: 0.77 vs 0.89 success).

## 5. Running

### The whole chain

```bash
bash scripts/nexus/run_pipeline.sh                 # smoke_valve -> collect -> train_latent -> train_predictor -> online -> eval -> videos
bash scripts/nexus/run_pipeline.sh --dry-run       # print the sbatch commands only
bash scripts/nexus/run_pipeline.sh --skip-online   # leave out S5
bash scripts/nexus/run_pipeline.sh --from train_predictor --exp v2   # restart later in the chain
bash scripts/nexus/run_pipeline.sh --from eval --to eval             # just re-evaluate
bash scripts/nexus/run_pipeline.sh --with-ppo      # also submit the PPO baseline (after the smoke test)
bash scripts/nexus/run_pipeline.sh --after 8114937 # chain onto a job that is already queued
```

Every job depends on the previous one with `--dependency=afterok` and is
cancelled automatically if a predecessor fails (`--kill-on-invalid-dep=yes`).
Job ids are printed and appended to `$TACJEPA_WORK/logs/pipeline_jobs.txt`.
The PPO baseline is *not* a dependency of `eval` (it takes 12 h); when it has a
checkpoint, re-run `--from eval --to eval` to add the `ppo` row.

### Single stages and one-off commands

```bash
sbatch scripts/nexus/collect.sbatch                                     # one stage, fire and forget
bash scripts/nexus/run_gpu.sh --time 00:20:00 --name mytest -- python smoke_test_valve.py --num_envs 8   # wait + print the log
```

`run_gpu.sh` runs any command on a gamma GPU node from `manifeel-isaacgymenvs`
with the venv, node-local Isaac Gym and `HF_HUB_OFFLINE=1`, waits, prints the
last 200 log lines and propagates the exit code. Queue waits are usually a few
minutes; batch your checks.

### Mini pipeline (end-to-end validation, ~30 min of GPU)

```bash
sbatch scripts/nexus/mini_pipeline.sh                                   # one job, tiny sizes
MINI_ONLINE=1 sbatch scripts/nexus/mini_pipeline.sh                     # include one tiny online round
MINI_TO=train_predictor sbatch scripts/nexus/mini_pipeline.sh           # stop early
STAGES_DRY_RUN=1 bash scripts/nexus/mini_pipeline.sh                    # login node: print every command, run nothing
```

Runs smoke (16 envs) -> collect (64 envs x 60 steps, 3 shards) -> latent (60
steps) -> precompute + predictor (60 steps) -> eval (8 envs x 60 steps, 4
policies) -> videos (1 env x 60 steps, cem + scripted) and prints
`MINI PIPELINE PASSED`. It writes only to `data/valve_mini`, `runs/latent/mini`,
`runs/predictor/mini`, `runs/eval/mini_*`, `videos/mini_*`, never to the
production paths. Use it after changing any module to make sure the chain still
fits together.

### Monitoring

```bash
bash scripts/nexus/status.sh            # squeue, recorded job ids, tail of the newest log per stage, outputs so far
bash scripts/nexus/status.sh -n 40 -s train_latent
tail -f $TACJEPA_WORK/logs/tacjepa-collect-<jobid>.out | grep -v "unknown type"
scancel <jobid>                         # cancel; dependents are killed automatically
```

## 6. Where outputs land (`$TACJEPA_WORK`)

```
data/valve/                shard_00000.npz ... (T=100 steps x N=2048 envs each, float16 taxels), meta.json
data/valve_online/round_r/ online rollouts of the CEM planner (same format)
runs/latent/<EXP>/         latent.pt (spec checkpoint), last.pt (+optimizer, --resume auto), metrics.json, tb/
runs/latent/<EXP>/latents/ shard_*_z.npz (z float16 [T,N,256] + proprio/actions/done/...), meta.json
runs/predictor/<EXP>/      predictor.pt, last.pt, metrics.json, tb/, predictor_online.pt, online/{metrics.json,round_r/}
runs/eval/                 <name>.json per run, summary.md (one markdown row per run, appended)
runs/valve_ppo_<date>/     rl_games baseline: nn/valve_ppo.pth, nn/last_*.pth, summaries/ (tensorboard)
videos/<name>/             env_<i>.mp4, tiled.mp4 (2x2 grid), summary.json
logs/                      <jobname>-<jobid>.out, pipeline_jobs.txt
```

## 7. Reading the metrics

* **Collect log**: per-shard throughput, fraction of steps in contact and mean
  valve rotation. Healthy data has a sizeable in-contact fraction (the scripted
  policy touches the wheel in ~all envs by step ~60) and positive mean rotation.
* **Latent** (`runs/latent/<EXP>/metrics.json`, keys under `train`/`val`):
  `nce` (InfoNCE loss), `nce_acc` (in-batch top-1 accuracy of matching
  `g(z_t,a_t)` to `z_{t+1}`; chance = 1/batch), `l_proprio`, `l_tac`,
  `l_contact` (readout MSEs) and `r2_proprio`, `r2_tac`, `r2_contact` (readout
  R^2 on held-out shards; close to 1 means `z` keeps proprioception / the
  pooled tactile latent / the contact magnitude).
* **Predictor** (`runs/predictor/<EXP>/metrics.json`): teacher-forcing L1,
  `roll_l1_k{1,4,8,12}` (k-step open-loop rollout error) next to
  `copy_l1_k{...}` (copy-last baseline at the same horizon),
  `rollout_curve` and `beats_copy_last` - the model is only useful for planning
  if it beats copy-last at every horizon.
* **Online** (`runs/predictor/<EXP>/online/metrics.json`): per-round collect
  statistics, train metrics and the eval metrics below (CEM with the new
  predictor on 64 envs), so you can see whether fine-tuning helps.
* **Eval** (`runs/eval/summary.md`, `runs/eval/<name>.json`): `success_rate`
  (valve rotated >= 45 deg within the episode), `mean_rotation_deg`,
  `contact_rate`, `mean_first_contact_step` (over envs that touched),
  `mean_steps_to_success` and `mean_exploration_steps` (= first-contact step over
  successful envs, the proposal's "number of exploration steps"); CEM runs also
  carry `objective_terms` (mean rot/stab/explore/contact/action terms of the
  executed plans). Compare `cem_v1` against `scripted`, `random`,
  `cem_v1_zero_taxels` (planner without touch) and `ppo`.
* **TensorBoard**: `tensorboard --logdir $TACJEPA_WORK/runs --port 6006` on the
  login node, then `ssh -L 6006:localhost:6006 nexus...` from your laptop.

## 8. Demo videos

`sbatch scripts/nexus/videos.sbatch` (or the `videos` stage of the chain)
renders headless camera sensors (no X display needed) with an overlay (step,
time, valve rotation + success flag, contact magnitude, wrist angle, policy,
CEM objective terms, taxel-bar panel with a 10-frame history). Outputs:
`$TACJEPA_WORK/videos/cem_v1/` and `videos/scripted/` with one `env_<i>.mp4`
per env, `tiled.mp4` (2x2 grid) and `summary.json` (per-env rotation/success).

With `COPY_DEMOS=1` (the default) each `tiled.mp4` is copied to
`demo_videos/<name>.mp4` in the repo (skipped above `COPY_DEMOS_MAX_MB`=50 MB
or when home has < 200 MB free). `*.mp4` is git-ignored everywhere *except*
`demo_videos/*.mp4`, which is meant to be committed. Other policies / sizes:

```bash
VIDEO_NUM_ENVS=1 VIDEO_STEPS=600 sbatch scripts/nexus/videos.sbatch
bash scripts/nexus/run_gpu.sh --time 00:20:00 --name vid -- python isaacgymenvs/tasks/allegro_kuka/predictor_pipeline/record_demo.py \
    --policy random --num_envs 2 --steps 120 --out_dir $TACJEPA_WORK/videos/random
```

Copy videos to your machine with `scp nexus:/fs/gamma-scratch/glcai/tac_jepa_ac/videos/cem_v1/tiled.mp4 .`.

## 9. Troubleshooting

* **Job log ends right after `Importing module 'gym_38'` / segfault, or floods
  `[Warning] [carb] unknown type for the object`**: Isaac Gym was imported from
  NFS. Make sure `common.sbatch.inc` / `stage_isaacgym.sh` ran (`[stage_isaacgym]
  isaacgym from /scratch0/...` in the log). If `/scratch0` is full on that node
  the script falls back to `/tmp`; a few warnings at import time are harmless.
* **Vulkan / camera errors** (`vkCreateInstance`, `No ICD found`, black frames):
  `env.sh` points `VK_ICD_FILENAMES` at the driver's ICD manifest
  (`/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json` on gamma nodes, else a
  generated `$TACJEPA_WORK/vulkan/nvidia_icd.json`). The job log prints the
  value; check `ls /usr/share/vulkan/icd.d` on the node and that `libGLX_nvidia.so.0`
  is in `ldconfig -p`. Only rendering (videos, `smoke_test_render.py`) needs
  Vulkan; physics/tactile stages do not.
* **`gymtorch` build errors** (`ninja`, `nvcc`, `Error building extension`):
  the torch C++ extension is built on first use into
  `$TORCH_EXTENSIONS_DIR = $TACJEPA_WORK/cache/torch_extensions`. Delete
  `cache/torch_extensions/gymtorch` and re-run; the build needs the CUDA
  toolkit matching torch 2.4.1+cu121 and happens on the GPU node (`smoke_base.sbatch`
  does it explicitly).
* **Hugging Face: `OfflineModeIsEnabled` / `Cannot find the requested files in
  the cache`**: the weights are not in `$HF_HOME`. Populate it from the login
  node (section 2); do not unset `HF_HUB_OFFLINE` in jobs (compute nodes cannot
  reach the hub and would hang on retries).
* **`Disk quota exceeded` / `No space left on device` under `/nfshomes`**: home
  is ~92 % full. Nothing in the pipeline should write there: check `--work_dir`
  / `--out_dir` arguments, `runs/` inside `manifeel-isaacgymenvs` (train.py
  writes a `config.yaml` stub there; rl_games checkpoints go to
  `$TACJEPA_WORK/runs` via `train_dir` in the PPO yaml), and pip/HF caches
  (`env.sh` moves them to scratch).
* **`already contains N shards; pass --overwrite`**: `collect_valve_data.py` refuses
  to mix runs. Use `COLLECT_EXTRA_ARGS=--overwrite` or another `DATA_DIR`.
* **`Key 'xyz' is not in struct`** when setting a Hydra/OmegaConf key: the
  composed config is in struct mode; wrap assignments in `with open_dict(cfg):`.
* **`PyTorch was imported before isaacgym modules`**: a script imports torch (or
  something that imports torch) before `import isaacgym`; move the isaacgym import
  to the top of the entry point.
* **Dependent jobs vanish from the queue**: `--kill-on-invalid-dep=yes` removed
  them because a predecessor failed; read that stage's log, fix, then
  `run_pipeline.sh --from <stage>`.
* **Queue stuck in `Priority`/`Resources`**: normal on gamma; QoS `medium` allows
  2 days per job. `squeue -u $USER --start` estimates the start time.
* **A GPU job must be re-run while another teammate's job holds the data dir**:
  all stages are read-only on their inputs; only `collect` (with `--overwrite`)
  and `online` write into `data/`.
