# Simulator-validated can pregrasp demonstrations

The collector uses privileged can geometry only to generate an expert. It reads the current object pose and the local collision-mesh radius/height. The actor observations saved for BC are the same 1173 values as the PPO baseline: signed-log current XYZ forces from 368 taxels followed by 69 proprioceptive values. Object pose, reset state and teacher contact diagnostics are stored separately.

The initial target is a *pregrasp* initialization, not an approach trajectory from the default home pose. Arm IK solves an open-hand palm pose near the cylinder. The lift path is solved backward from its raised endpoint and checked for continuity to avoid wrist flips near singularities. A feedback integral correction compensates arm sag using ordinary position targets; actuator limits, gravity, can mass (349 g), friction and contact materials remain unchanged. Thumb/index/middle pad targets can be fitted to opposing cylinder surfaces with `--hand-ik`. Physical contact/lift validation determines success, not the geometric IK fit.

A trial is accepted only when the final five 10 Hz control steps all satisfy:

- object-center lift at least 0.04 m above its settled starting height;
- thumb and at least one other finger have opposing object-specific resultant contact forces (each above 0.05 N, cosine less than -0.2);
- object displacement relative to the palm differs by less than 0.035 m from the initial pregrasp displacement.

The hand must first settle open without moving the can more than 0.015 m in XY or Z, and palm target position error must be under 0.025 m. All commanded joints obey soft limits. Initialization joint writes occur only at reset; close/lift/hold uses `env.step` position actions. No object attachments, kinematic object motion or added forces are used during a grasp. Success here is a held lift, **not the full transport-to-goal task**.

## Generate

On an allocated GPU, from the project root:

```bash
bash scripts/sim_python.sh scripts/collect_pregrasps.py \
  --output data/can-anchor-search --attempts 24 --target 4 \
  --hand-ik --low-grasp --fixed-reset-seed 2 --local-probability 0

bash scripts/sim_python.sh scripts/collect_pregrasps.py \
  --output data/can-local-demos --attempts 120 --target 32 --hand-ik \
  --anchors-from data/can-anchor-search --local-probability 1 \
  --position-sigma .0005 --angle-sigma .5
```

`--position-sigma` is meters per axis and `--angle-sigma` is degrees per Euler component. Reusing an anchor also reuses its object reset seed. The initial verified neighborhood is narrow; larger perturbations must pass fresh physical checks. Expand these scales as a later policy curriculum, rather than treating arbitrary perturbed states as successful.

The scripted defaults use a 0.06 m commanded palm lift, 16 closing actions, 20 lifting actions, five holding actions and 12 unrecorded open-hand warmup actions. Accepted trajectories typically contain 41 labeled BC transitions. Rejected trials have diagnostics but are excluded from `accepted/`.

Each accepted NPZ has observations/actions, current force/proprioception sequences, actual/commanded joints, object states, phase labels, joint bounds, arm/hand pregrasp configurations, palm target/lift path and physical validation traces. It also includes canonical robot/root/object/table state and the exact warmup actions. The shared `collection-config.json` records the environment and generation settings.

## Reproduce a reset and grasp

```bash
bash scripts/sim_python.sh scripts/replay_pregrasp.py \
  data/can-anchor-search/accepted/SAMPLE.npz --output data/replay-check.json
```

By default, replay restores the measured **pregrasp** joint positions/velocities, robot/object/table root states and controller targets directly, plus the recorded instantaneous tactile-force cache. This reproduces the actual BC starting state without warmup drift. Sensor history is marked cold rather than fabricated; the current-frame PPO/BC actor is compatible, while a future history-based encoder must collect fresh history. Subsequent force observations are recomputed by the simulator. The saved force cache is observation state and does not apply mechanical forces.

`--reset-mode canonical` alternatively restores the earlier canonical state and replays warmup actions. That procedure passed one of two representative packaged replay checks and is retained for diagnosis; it is not the preferred training reset. Direct snapshot reset fixed the failed train example, with zero initial object/joint error and a successful 5.6 cm lift. Neither mode restores internal PhysX solver/contact caches bitwise; replay checks cover representative samples, not an exhaustive repeatability benchmark.

## Validate and package for BC

```bash
.venv/bin/python scripts/validate_pregrasp_dataset.py data/can-anchor-search data/can-local-demos
.venv/bin/python scripts/pack_pregrasp_bc.py data/can-anchor-search data/can-local-demos --output data/can-bc-package
```

The package contains train/validation NPZ files with `observations[N,1173]`, `actions[N,22]`, and episode indices, plus source manifests. All perturbations of an anchor family stay in the same split, including when collected by different workers. With few independent anchor families, validation is limited and may be imbalanced; this data bootstraps local grasp/lift behavior and does not establish broad object-placement generalization. Independent approach/exploration and full transport demonstrations remain separate work.

CPU geometry/acceptance checks: `.venv/bin/python scripts/validate_pregrasp_logic.py`.

## Collected starter set

`data/pregrasp-can-bc-v1/` contains 64 physically validated demonstrations (2624 labeled transitions), split into 32 train and 32 validation demonstrations (1312 transitions each) by the two anchor families/object reset seeds. The equal split follows the available families; it is not a random transition split.

Across the stored trajectories, the minimum final-hold lift is 0.04236 m, mean final lift is 0.05577 m, mean settled pregrasp palm-position error is 0.00134 m, and maximum final-hold palm-relative drift is 0.02488 m. The complete self-contained package occupies approximately 14 MiB. See `statistics.json`, `collection-report.json`, `feature-spec.json`, and `demonstrations/`. Dataset collection GPUs were stopped when the target was met. Representative replay checks are recorded separately; these are not policy evaluation statistics.

Both representative direct-snapshot checks (one train, one validation) passed, with zero initial object/joint error, final lifts of 0.05617 m and 0.05791 m, and maximum object-trajectory deviations of 0.00399 m and 0.00232 m. Canonical-warmup results remain in the package as diagnostic comparisons. These two checks do not establish an exhaustive reset repeatability rate.
