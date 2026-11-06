# DexTouch-style valve rotation

`ValveEnv` completes the project's three development tasks: grasp/transport,
door opening and valve rotation. It uses the shared UR5e/Allegro articulation,
Xela layout, physical contact adapter and Gymnasium API. This is a reconstruction
of the published task and public video, not the authors' original Isaac Gym asset.

## Published protocol

- Locate the valve without visual observations and rotate it **clockwise by more
  than 135°**. Clockwise means viewed from above the horizontal handle.
- Uniform placement over ±0.30 m on each plane axis and a starting Z angle
  uniformly sampled in `[-pi, pi]` (Table I).
- Twenty-two normalized robot joint-position actions, issued at 10 Hz.
- Baseline observations: 22 joint positions, 22 velocities, 13 palm-state values,
  12 relative fingertip coordinates, 16 binary contacts and two range values:
  87 values total. The contact threshold is 0.01 N.
- Fingertip-to-valve-center best-distance approach reward (Eq. 1), best clockwise
  angular progress plus a success bonus (Eq. 4), and an L1 joint-speed penalty.

Rotation is measured relative to the sampled starting angle, with signed
increments tracked at physics frequency. Crossing `-pi` does not reset progress;
counterclockwise motion subtracts progress. Oscillation cannot accumulate turns
or repeatedly collect angular rewards. There is no position drive turning the
valve toward the goal: robot contacts move a passive continuous spindle.

The default Xela profile exposes 368 taxels and ten-frame tactile/proprioceptive
histories. Valve position, angle, angular progress and success are confined to
reward/evaluation and diagnostic metadata, not actor observations. The task
vector contains only the two placement ranges. Physics runs at 120 Hz, actions
at 10 Hz, and the shared adapter resamples force/q/dq to 100 Hz.

## Visual reconstruction and assumptions

The authors' simulation video shows a rounded cross handle on a vertical spindle
above a white cube, a floor-mounted arm beside it, and a checker floor. This
scene reproduces that arrangement. The cross retains the empty regions between
its four rounded lobes; it is not a wheel or a convex disk. Both the cross and
the connected cube/spindle mount have closed SDF meshes, so hand contacts with
the handle and support both contribute tactile signals.

The inferred cube is 0.32 m wide and 0.44 m tall. The stem is 0.064 m tall,
with radius 0.012 m. The handle is about 0.162 m across, with a 0.016 m grip
radius; its center is 0.52 m above the floor. The nominal center is world
XY=(0.60, 0) m. Translation is sampled in world XY on the horizontal support
plane; this differs from the door's YZ placement plane. The cube and spindle
translate together so all sampled valves remain mounted. Initial Z-angle
randomization is assigned to the moving handle joint; the square cube remains
axis aligned, consistent with the simulation video.

Dimensions, mass (0.12 kg), damping (0.02 N m s/rad), nominal friction, robot
initial pose, exact mounting, reward coefficients and 20 s timeout are local
assumptions. The original dynamics, CAD and reset code are unavailable. These
choices and the asset checksum are recorded in `configs/valve-provenance.json`.
The continuous joint and viscous resistance are also assumptions: the original
joint limits and resistance model are unspecified.
The 16 baseline FSR regions are approximations; Xela force-to-magnetic calibration
is still unavailable, so simulated forces must not be passed directly to the
released magnetic-domain encoder.

## Build, run and validate

From the project root:

```bash
.venv/bin/python scripts/build_valve_asset.py
.venv/bin/python scripts/validate_valve_contract.py
# On an allocated GPU:
bash scripts/sim_python.sh scripts/validate_valve_sim.py
bash scripts/sim_python.sh scripts/validate_valve_touch.py
bash scripts/sim_python.sh scripts/run_valve.py --steps 30
bash scripts/sim_python.sh scripts/run_valve.py --config configs/valve-dextouch.json --steps 5 --output logs/valve-baseline.npz
```

Or submit `sbatch scripts/valve_task.sbatch` from the project root. Build assets
with `--config YOUR_CONFIG.json` after changing geometry/mass; startup rejects
stale asset parameters. Runtime damping, placement and reward settings can be
changed in the profile without rebuilding geometry.

`logs/valve-rollout.npz` contains synchronized force/q/dq, actions, episode IDs,
and separately labelled diagnostic angles; JSON metadata records all settings
and the absence of calibration/training. The runner exports measured poses to
`assets/generated/valve-scene.usd`. `hold` and `random` are diagnostic behaviors,
not learned manipulation policies.

The CPU checks cover reset-relative signed rotation, wraparound, wrong-direction
and oscillation rejection, reward maxima/bonuses, and closed mesh topology. GPU
checks cover reproducible randomized resets, stationary hold, timing, observation
boundaries, timeout, counterclockwise rejection and clockwise success under
explicitly labelled spindle test loads, including rotation beyond a full turn.
A separate robot joint-PD stroke test requires actual handle contact, nonzero
Xela forces, binary contact and clockwise rotation with **zero direct spindle
torque commands**. Full success under diagnostic spindle load is not evidence
of a trained robot completing a 135° turn.

The preview is `logs/valve-preview.png`, with a reference comparison at
`logs/valve-reference-comparison.png`. `logs/valve-handle-preview.png` shows the
rounded cross in close-up. The comparison includes a scripted robot-contact
pose, not a learned policy. To render a new checked scene:

```bash
.venv/bin/python scripts/prepare_render_scene.py assets/generated/valve-closed-scene.usd assets/generated/valve-closed-display.usd
bash scripts/render_python.sh scripts/validate_rendering.py --scene /workspace/assets/generated/valve-closed-display.usd --root-prim /World/Robot --name valve-preview --eye -1.2 -1.8 1.3 --target .3 0 .4 --light-intensity 350
```

## Sources

- [DexTouch paper: task, reward and Table I](https://arxiv.org/html/2401.12496v2)
- [Authors' simulation video](https://lee-kangwon.github.io/dextouch/videos/training_rotating.mp4)
- [Real valve demonstration](https://lee-kangwon.github.io/dextouch/videos/valve_rotating_1.mp4)

Cached frames and clips are in `logs/dextouch-reference/`. Exact benchmark
comparisons still require the authors' assets, parameters and training protocol.
