# DexTouch-inspired grasp and transport

The default scene reconstructs the visible arrangement in the authors' public
simulation video: a ground-mounted UR5e beside a tall, narrow white shelf, an
object on the shelf, a checkerboard floor, and a red transport goal below shelf
height. The previous broad tabletop with the arm on it was incorrect for this
reference and has been replaced. The 368-taxel Xela hand remains our research
embodiment; it is not the authors' original FSR-equipped skin.

## Scene verification

| Item | Current setting | Evidence / confidence |
| --- | --- | --- |
| Arm | UR5e fixed at world `(0,0,0)` | Ground mounting visible in simulation video |
| Hand | 16-joint Allegro attached to wrist | Nominal embodiment matches; 110 mm mount spacer is unmeasured |
| Shelf | White solid plinth, depth 0.45 m, width 0.80 m, height 0.65 m | Shape inferred visually; dimensions unpublished |
| Shelf position | Center `(0.60,0,0.325)`, bounds `(0.375,-0.4,0)` to `(0.825,0.4,0.65)` | Estimated coordinates |
| Initial palm | `(0.28,0,0.70)`, facing shelf, fingers up | Reference-style initialization, not recovered author joint angles |
| Goal | Red marker `(0.20,-0.25,0.12)` | Below-shelf goal visible; exact coordinates unknown |
| Floor | Continuous collider with grey checkerboard visuals | Qualitative visual match |

Sources: [paper](https://arxiv.org/html/2401.12496v2),
[project page](https://lee-kangwon.github.io/dextouch/),
[simulation video](https://lee-kangwon.github.io/dextouch/videos/training_grasping.mp4).
Reference PDF and frames are cached in `logs/dextouch-reference/`.
Images establish qualitative placement, not metric calibration.

## Task and control

Defaults are in `configs/grasp-transport.json`.

- One articulation has 6 arm + 16 hand joints; only the arm base is fixed.
- Actions run at 10 Hz, held for twelve explicit 1/120 s steps. This corresponds
  to six 1/60 s frames with two nominal substeps. It matches published rates,
  not Isaac Gym's exact internal stepping or solver version.
- Normalized position actions map to joint limits. The old accumulating delta
  mapping remains optional. The authors' exact scaling/filtering is unpublished.
- Uniform spawn offsets use the published +/-0.30 and +/-0.15 m ranges and
  random yaw. Paper horizontal/depth axes map to world Y/X; absolute center
  and coordinate correspondence remain inferred.
- A lift is detected when object-origin height exceeds the shelf by 10 cm.
  The paper's exact object reference point is not specified; `bottom` is an
  optional alternative, not a confirmed equivalent definition.
- After lifting, the object may travel DOWN below the shelf to the goal.
  Success requires proximity plus hand contact. Default extra hold time is zero.
  An unheld object reaching the floor is a drop. The old below-table reset and
  above-table-at-goal restriction incorrectly blocked this reference-style task.
- Goal tolerance (5 cm), 20 s timeout, contact requirement, gains, friction,
  collision margins and mount transform are explicit unconfirmed settings.
- `reward_mode=paper` follows the published reaching-progress, pre-lift height,
  picked bonus, post-lift goal-progress and L1 joint-velocity penalty structure.
  Exact weights are unpublished: local defaults are 1 for positive terms and
  0.001 for the speed penalty. They are not recovered DexTouch weights.
  Sparse success reward remains available.

Paper-style rewards and evaluator diagnostics use simulator state. They are
baseline/training interfaces, NOT permitted tactile-only CEM planning costs.
The policy observation excludes object state. No policy/world model is trained.

## Observation profiles and touch

| Profile | Observation dictionary |
| --- | --- |
| Xela: `grasp-transport.json` | proprioception (69), force (368x3), history (10x368x3), readiness (1), task (5) |
| Baseline: `grasp-transport-dextouch.json` | proprioception (69), binary contact (16), task (5), total 90 values |

Proprioception is q(22), dq(22), palm pose/velocities(13), and palm-relative
fingertip coordinates(12). Task input contains the known goal and range half
widths. The baseline does not receive the Xela history.

TacSL queries both target and shelf SDFs; an analytic floor plane adds floor
contact. Previously the target-only adapter made the shelf invisible to touch.
PhysX supplies mechanical response; no extra sensor forces are applied.

Hardware taxel anchors are below parts of the CAD contact surface. The
`xela-contact-surfaces.json` manifest projects contact queries along each
outward normal to its source convex collision hull (0.4 mm for flat finger
pads, about 1.4-2.8 mm for curved tips, effectively zero on the palm). Hardware
anchor positions, orientations and encoder ordering remain unchanged. Surface
query velocities include the offset. This is geometry, not sensor calibration.

120 Hz physics is bracket-interpolated to 100 Hz force and q/dq samples, with
explicit timestamps and less than one physics step of delivery latency. History
is cleared at reset and becomes ready after ten fresh samples. Saved episode
IDs must be respected when constructing temporal training windows.

The baseline uses a 0.01 N threshold. Twelve channels cover three finger-link
regions per finger. Four palm regions partition actual contact impulses by
proximity to visually inferred FSR sites; force is not duplicated across sites.
Shelf/floor contact is included. This is an APPROXIMATE mechanical normal-force
adapter: exact sensor footprints, normal-plus-shear response and original skin
geometry remain unavailable. It does not turn Xela skin into the original FSR
skin. These differences must be disclosed in comparisons.

## Assets and physical limitations

`configs/dextouch-object-catalog.json` lists 12 visually identified non-cup YCB
objects from Fig. 3 with original textures and published YCB masses. Each has a
`configs/grasp-<object_id>.json` variant. The three nesting cup IDs remain
unresolved: this is 12 of 15, not an exact full benchmark claim. Real-world
unseen objects are not silently added to the simulated training set.

One object is selected at process startup. Multi-object training scheduling and
thousands-of-environments vectorization are not implemented. Original visual
meshes/textures are retained. Watertight convex-hull SDF colliders fill mug
handles and pitcher recesses; that is a known contact-fidelity limitation.

All 43 hand collision shapes receive nominal compliant material (2000 N/m,
10 N*s/m, friction 0.8). Torque drives hold the links under gravity; native
acceleration drives were replaced. Self collisions remain disabled. Mount,
actuator gains and skin compliance are uncalibrated. Per-taxel TacSL estimates
are not calibrated real Xela forces or magnetic readings. Force-to-magnetic
conversion remains blocked; feeding these forces directly to the released
magnetic-domain encoder would not establish transfer.

## Commands

From the project root:

This uses the existing `assets/generated/xela-hand.usd` native hand import.
For a clean rebuild, first run the earlier `validate_xela_sim.py` GPU script.

```bash
.venv/bin/python scripts/download_manipulation_assets.py --reference-set
.venv/bin/python scripts/build_manipulation_assets.py
.venv/bin/python scripts/build_reference_objects.py
.venv/bin/python scripts/project_contact_surfaces.py
.venv/bin/python scripts/validate_manipulation_contract.py
.venv/bin/python scripts/validate_reference_objects.py
```

On an allocated A4000, one simulator process at a time:

```bash
bash scripts/sim_python.sh scripts/validate_grasp_transport.py
bash scripts/sim_python.sh scripts/validate_reference_scene.py
bash scripts/sim_python.sh scripts/run_grasp_transport.py --steps 30
bash scripts/sim_python.sh scripts/run_grasp_transport.py \
  --config /workspace/configs/grasp-002_master_chef_can.json --steps 30
bash scripts/sim_python.sh scripts/run_grasp_transport.py \
  --config /workspace/configs/grasp-transport-dextouch.json --steps 30
```

The runner defaults to `hold`. `random` adds small variations around the current
pose. `zero` literally sends normalized zero targets, which is NOT a hold in
position-control mode. These are smoke controllers, not learned policies.
Recordings contain 100 Hz force/q/dq samples, targets, action-rate commands,
episode IDs and separate diagnostic object state. Diagnostic object state must
never enter the policy inputs or latent predictor's observation encoder.
Diagnostic object state has its own physical timestamp; it is read at the
bracketing physics step, whereas force/q/dq samples are interpolated to 100 Hz.

`scripts/reference_objects_smoke.sh` exercises each object in a separate process.
`logs/reference-object-audit.json` checks geometry scale, closed positive-volume
SDFs and physical roots. GPU object reports are `logs/object-smoke-<id>.*`.
These are settling/interface tests, not successful grasp evaluations.

For a preview:

```bash
.venv/bin/python scripts/prepare_render_scene.py \
  assets/generated/dextouch-matched-scene.usd assets/generated/dextouch-matched-display.usd
bash scripts/render_python.sh scripts/validate_rendering.py \
  --scene /workspace/assets/generated/dextouch-matched-display.usd \
  --root-prim /World/Robot --name dextouch-matched-preview \
  --eye -1.2 -1.6 1.4 --target .35 0 .4
```

The dark hand and hidden taxel markers simplify scene comparison. Sensor poses
are unchanged; `export_snapshot(..., show_taxels=True)` restores all 368 markers.
Physics remains Sim 5.1 / Lab 2.3.2; rendering uses the separate Sim 6.0 image.
The original configuration values are archived as `grasp-transport-development.json`;
they do not restore the old scene/assets automatically.

Passing checks establishes a functioning research environment, not exact
DexTouch reproduction or directly comparable published success rates.
