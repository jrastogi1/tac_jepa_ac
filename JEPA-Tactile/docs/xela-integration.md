# Xela hand integration and rendering

## What is verified

The simulation now imports the **Xela-equipped Allegro hand** described by the
pinned Tactile-JEPA assets. Eighteen TacSL sensors attach to its moving rigid
bodies, using 368 explicit taxel positions and individual orientations. The
GelSight demo's 500-point grid is not resampled or reshaped into this layout.

| Sensor type | Patches | Taxels per patch | Total |
| --- | ---: | ---: | ---: |
| Curved fingertips | 4 | 30 | 120 |
| Finger pads | 11 | 16 | 176 |
| Palm pads | 3 | 24 | 72 |

Physical coordinates and normals come from `assets/xela/urdf/xela.xacro`;
mounting transforms and joint axes come from `ahrcpcpn.urdf`. Hardware taxel IDs
are preserved in numeric order within each patch, and patches follow upstream
`XELA_FLATTEN_ORDER`. This is validation against the pinned hardware description,
not independent measurements of a physical hand or a new hardware packet stream.

The approximate grid used by upstream pretraining for topology is also saved,
but is explicitly separate from physical geometry. In particular, the curved
fingertips retain their different surface normals. See the generated
`configs/xela-layout.json` for coordinates, rotations, ordering and source hashes.

For USD import, the identity fixed world mount is removed, leaving `palm_link`
as the physical root. Mesh bytes are copied unchanged under USD-safe filenames:
the bundled importer cannot use names beginning with digits such as `4x6`.
The four numeric-prefix fixed fingertip links/joints are also mapped to explicit
`xela_` names during import. Without this mapping the importer sanitizes them to
the same identifier and silently drops three fingertip meshes. Semantic patch
names and encoder ordering remain the original upstream names.
The native importer is pinned to 2.4.30, matching the Sim 5.1 image. This avoids
the newer importer API expected by the Lab convenience converter.

## Sensor and adapter contract

- `XelaTacSLSensor` replaces only TacSL's point-grid generator. Its SDF query,
  velocity correction and force-field computation use the upstream implementation.
- A taxel's local **+Z points outward**. Returned forces are forces on the sensor:
  compression produces negative `Fz`. `Fx` and `Fy` remain signed shear components.
- `tactile_force_xyz` combines TacSL shear and normal as `[Fx, Fy, Fz]`.
- `assemble_patches` checks patch names/counts and returns `[B,368,3]` in encoder
  taxel order. Missing patches, bad shapes and nonfinite values fail explicitly.
- `TactileHistory` checks the 100 Hz sample interval and produces causal
  `[B,10,368,3]` histories. A readiness mask stays false until ten samples exist.
  Per-environment resets clear the history and invalidate its window.

`MagneticCalibration` is a separate, optional per-taxel affine mapping from
local forces to **baseline-subtracted magnetic readings**. Without fitted
parameters it raises an error. Encoder normalization buffers are not used to
invent a force-to-magnetic calibration, and the ADC outlier filter is not applied
to forces. The encoder applies its own saved normalization to magnetic residuals.

No measured calibration data are available. Affine fitting has been tested only
with synthetic paired data and held-out samples; this verifies the fitting code,
not transfer to the pretrained Xela encoder. Actual calibration would need
measured paired excitation and held-out validation, and might require a more
expressive response model.

## Validation and its limits

The CPU validation checks sourced counts, numbering, rotations, patch order,
channel order, history/reset behavior, and calibration failure modes.

The GPU validation moves **all 16 joints** and compares every taxel's world pose
with independently computed URDF forward kinematics using measured joint states.
It probes all 18 patches, verifies compression sign and nonzero shear, verifies
zero force on release, and checks that forces occur only inside the probe geometry.
It records synchronized local forces, joint positions/velocities, position targets,
world taxel positions and timestamps at 100 Hz. Numerical results are in
`logs/xela-sim-validation.json`; recordings are in `logs/xela-hand-trajectories.npz`.
The independent CAD audit checks every imported visual mesh and mesh collider,
including its placement in the rigid-body frame: 43 visuals and 26 mesh colliders
are present, with maximum vertex-set error below 1.1e-8 m against source CAD.
This is numerical agreement with the source description, not physical sensor accuracy.

The contact probe deliberately imposes geometric penetration, with probe/hand
collision response filtered out. This isolates geometry and sensor plumbing.
It is **not** a validation of compliant skin mechanics, passive grasp dynamics,
absolute force accuracy or real-to-sim transfer. The diagnostic trajectories
should not be treated as a manipulation training dataset. TacSL stiffness and
friction settings in the test are specified simulation parameters, not measured
Xela material parameters.

## Standalone renderer fix

Standalone RTX rendering uses **Isaac Sim 6.0.0**, with its own Python 3.12
container and caches. The original 5.1 standalone renderer is not patched and
still has the recorded compatibility failure. NVIDIA confirms the 5.1 scenedb
crash is fixed in 6.0 in [issue 677](https://github.com/isaac-sim/IsaacSim/issues/677).

The Lab 2.3.2 force simulation remains on its verified Sim 5.1 / Python 3.11
stack. The renderer opens an exported USD snapshot; Python 3.11 Lab packages are
not injected into it. Unifying both environments would require a separately
validated Lab migration.

Rendering is verified using actual offscreen RGB output, not just application
startup. The test uses 16 worker threads, explicit near/far clipping suitable for
a small hand, and Replicator capture steps. Initial shader compilation can take
several minutes. GUI display forwarding and WebRTC streaming are not configured.

## Commands

From the project root:

```bash
.venv/bin/python scripts/validate_xela.py
```

On an allocated A4000:

```bash
bash scripts/sim_python.sh scripts/validate_xela_sim.py
.venv/bin/python scripts/audit_hand_meshes.py --render-only
bash scripts/render_python.sh scripts/validate_rendering.py
bash scripts/render_python.sh scripts/validate_rendering.py \
  --scene /workspace/assets/generated/xela-hand-display.usd
```

The hand snapshot freezes measured body poses into USD before adding taxel
markers, because the physics engine normally updates Fabric rather than USD.
`--render-only` creates a separate static display scene, expands mesh instances,
and removes physics APIs/joints from the visualization copy. The CAD audit checks
that this preparation preserves all mesh geometry and placement. The force
simulation snapshot is preserved independently.
The visual check is `logs/xela-hand-render.png`; quantitative geometry checks
use URDF/FK comparisons, not the screenshot.
