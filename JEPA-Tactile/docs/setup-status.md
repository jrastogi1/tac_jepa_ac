# Setup status

Started October 27, 2026. No existing jobs or environments were modified.

| Check | Result |
| --- | --- |
| Login host | `nexuscml00.umiacs.umd.edu`, RHEL 9.8, glibc 2.34 |
| Python environment | Project-local Python 3.11.11 environment created |
| Source checkout | Isaac Lab v2.3.2 and Tactile-JEPA commits pinned in `configs/dependencies.json` |
| Encoder downloads | Safetensors and training config verified against published SHA256SUMS |
| Sensor ordering | 18 patches / 368 taxels exported to `configs/xela-taxel-order.json` |
| A4000 allocation | `tron`, account `nexus`, QoS `default`, `gpu:rtxa4000:1` |
| GPU tested | RTX A4000, 16,376 MiB, NVIDIA driver 595.91.07 |
| Host graphics | Headless Vulkan enumerated the NVIDIA A4000 |
| Container GPU access | Ubuntu 22.04 / glibc 2.35 container successfully ran `nvidia-smi` |
| Encoder forward pass | PASS: strict load; input `[2,10,368,3]`, output `[2,368,192]`; finite and deterministic |
| Encoder environment dependencies | PASS: `pip check`; resolved packages in `requirements-encoder.lock.txt` |
| Full simulator image | PASS: 7.1 GB SIF, checksum in `logs/simulator-sif.sha256` |
| Simulator startup / physics | PASS: CUDA PyTorch 2.7.0+cu128, ten headless physics steps; `logs/simulator-smoke.json` |
| Standalone RTX rendering | PASS on Sim 6.0: nonblank 640x480 offscreen RGB output; Sim 5.1 renderer remains incompatible |
| Allegro articulation | PASS: 16 joints, 100 steps, maximum joint motion 0.1537 radians |
| TacSL force-field computation | PASS: 100 steps, 500 demo taxels; finite and nonzero normal/shear outputs; recordings in `logs/tacsl-forces.npz` |
| Final hand/tactile process exits | PASS: both commands exited successfully with assertions enabled and Kit fast shutdown |
| Xela-equipped hand | PASS: imported reference URDF with all 16 articulated joints and attached 18 patches / 368 taxels |
| Taxel poses | PASS: all-joint motion; maximum world-position error 1.75e-7 m and normal component error 1.52e-6 against URDF FK |
| Force adapter | PASS: order, XYZ frames, compression sign, shear, locality, release, 100 Hz history and reset |
| Force-to-magnetic conversion | Unavailable: no measured calibration data; adapter explicitly rejects uncalibrated conversion |
| Integrated hand rendering | PASS: Sim 6.0 rendered the posed Xela hand with 368 taxel markers to `logs/xela-hand-render.png`; successful exit |
| CAD import audit | PASS: 43/43 visual meshes and 26/26 mesh colliders, no missing/duplicated geometry, max vertex-set error 1.07e-8 m |
| UR5e–Xela articulation | PASS: one fixed-base articulation, 22 moving joints, hand attached at wrist; all joints exercised under gravity |
| Mounted taxel geometry | PASS: max position error 4.66e-7 m, normal component error 1.85e-6 under arm and finger motion |
| Passive hand contact | PASS: freely falling 349 g YCB can supported on palm; impact force peak 39.43 N, nominal TacSL component peak 5.614 |
| One-object task | PASS: YCB soup can, randomized resets, table settling, separate observations/evaluation, history reset and timeout checks |
| Scripted pickup/transport | PASS: existing 28 g foam brick, seed 0, standard reset and unchanged criteria; physical joint-PD grasp reaches held goal in 16.1 s, goal error 0.04922 m; video `logs/scripted-pick.mp4` |
| Reference scene | Ground-mounted arm beside white shelf (top 0.65 m), checker floor and below-shelf red goal; arrangement checked against public video, dimensions inferred |
| Shelf tactile sensing | PASS: nominal Xela shelf signal peak 2.687, target-only signal zero in shelf test; binary mechanical contacts activate |
| Taxel contact surfaces | PASS: 368 CAD-derived surface projections; physical taxel anchors and normals unchanged |
| Baseline observation interface | PASS: 69 proprioceptive + 16 binary contact + 5 task values; FSR regions are approximated |
| Object variants | PASS: 12 textured source assets audited and physically settled; three cup identities unresolved |
| Timing | PASS: 120 Hz physics, 10 Hz actions, 50 timestamped tactile samples per 0.5 s through 100 Hz resampling |
| Door protocol | PASS: 60° handle threshold, 50° opening threshold, ±0.55 m horizontal / ±0.20 m vertical randomization, staged reward and reset checks |
| Door mechanics | PASS: passive two-joint SDF door; latched leaf blocked under load, releases at 60.6°, opens beyond 51°, handle returns horizontally |
| Door robot contact | PASS: scripted finger contact turns lever to 85° with zero door-joint torque commands; 12.25 N contact peak, Xela and binary contacts active |
| Door actor interface | PASS: 87-value baseline (69 proprioception + 16 contact + 2 ranges); privileged door/handle state excluded |
| Door visual layout | Rendered and checked against authors' video: dark frame, grey leaf, red lever, grounded arm and checker floor; dimensions/dynamics inferred |
| Valve protocol | PASS: >135° clockwise from randomized initial yaw, ±0.30 m placement in both horizontal axes, signed progress and best-progress reward |
| Valve passive mechanics | PASS: continuous spindle turns beyond one full revolution; counterclockwise motion rejected; clockwise diagnostic-load success at 135.5° |
| Valve robot contact | PASS: joint-PD finger stroke turns the handle about 66° clockwise with zero direct spindle torque; physical contact peak 39.44 N, Xela and binary contacts active |
| Valve collision geometry | PASS: two closed SDF meshes; cooked PhysX SDF confirms empty gaps between rounded cross lobes |
| Valve recordings/interfaces | PASS: 300 finite synchronized samples in a three-second rollout; direct 87-value baseline run and reset/timing/timeout checks |
| Official V-JEPA 2-AC source | PASS: unmodified `facebookresearch/vjepa2` commit `204698b45b3712590f06245fbfba32d3be539812`, verified file hashes, direct predictor/attention/scheduler imports |
| Proposal representation/model training | PASS: staged InfoNCE fusion, frozen-target teacher-forcing + autoregressive L1, observable heads, finite gradients and checkpoint reload; bounded development tests only |
| Released encoder + AC on CUDA | PASS: strict frozen Xela loading, 368×192 tokens, 128-D fusion and official AC prediction on synthetic magnetic inputs; uncalibrated forces rejected |
| Live pipeline | PASS: 12 causal replay episodes across three tasks, CEM control in each task, and alternating online replay/predictor updates |
| Research performance | Not established: short smoke training, sparse contact coverage and zero task successes; primary force/magnetic calibration remains unavailable |

The `.venv` environment is for CPU encoder validation. It is not a CUDA training
environment. Simulator Python and CUDA packages come from the NVIDIA container.

The small Ubuntu test confirms GPU device passthrough and a compatible userspace
glibc; it is not evidence of successful RTX rendering in the full simulator.

The simulator physics test uses the official Isaac Sim image, whose userspace is
Ubuntu 24.04.2. Writable Kit data/cache/log mounts are required. The standalone
application still crashed in `librtx.scenedb.plugin.so` after fixing its write
paths. The no-viewport headless physics experience starts and exits cleanly.
Similar driver-595/Isaac-Sim-5.1 failures are reported in
[Isaac Lab issue 6785](https://github.com/isaac-sim/IsaacLab/issues/6785).
Driver incompatibility is a hypothesis here, not a confirmed root cause.

The headless smoke scripts unsubscribe Isaac Lab's STOP callback before closing
the stage (otherwise it waits for GUI resume). Successful runs enable Kit fast
shutdown to avoid a post-unload PhysX Python garbage-collection crash. Failure
paths print tracebacks and preserve normal exception propagation.

The original baseline demonstrations remain available. The integrated Xela
hand is now attached to a UR5e and the single-object development task supplies
synchronized force/proprioceptive sequences. Passive can-on-palm contact works
with nominal compliance; hardware calibration, successful pick-and-transport
policy training and pretrained encoder transfer remain pending. See
[grasp-and-transport](grasp-transport.md) for the new task and
[Xela integration](xela-integration.md) for the original sensor diagnostics.
The [door task guide](door-task.md) documents the new reconstruction. Full door
opening is verified with diagnostic joint loads; finger-driven handle turning
is verified separately. No learned door-opening policy has been trained.
The [valve task guide](valve-task.md) covers the third task. Clockwise success is
validated under diagnostic spindle loads; contact-driven rotation is checked
separately. All three task APIs are implemented, with large-scale vectorization,
policy training and hardware calibration still pending.
See the [pipeline guide](pipeline.md) and [source ledger](pipeline-provenance.md)
for exact official reuse, adaptations, commands and current limitations.

Important correction to the suggested demo command: the v2.3.2 TacSL demo
**disables force-field sensing for `--contact_object_type cube`**. Its primitive
cube cannot supply the required SDF collision mesh. The finite tactile smoke
test uses the supplied nut asset, with cameras disabled.

## Remaining before manipulation training

- Calibrate the assumed arm-to-hand mount, actuator gains and compliant material against hardware.
- Demonstrate successful grasp-and-transport control and expand/vectorize the development task.
- Obtain measured force/magnetic calibration or explicitly adapt/pretrain an encoder for simulated force inputs.
- Collect varied manipulation trajectories with known observation/action timing and held-out objects.

No real Xela dataset sample has been downloaded yet. Synthetic encoder smoke
tests must not be reported as real-data or sensor-transfer validation.
