# DexTouch-style door opening

`DoorEnv` implements a single-scene Gymnasium development environment with the
existing UR5e and Xela-equipped Allegro hand. It follows the published task
protocol and the public training video's arrangement. It is a reconstruction;
the authors' original assets and environment code are not available here.

## What matches the public description

- Six arm and sixteen hand joints, with 22 robot position-control actions.
- Door placement sampled uniformly over ±0.55 m horizontally and ±0.20 m
  vertically; no door yaw randomization. Horizontal is world Y, vertical is Z.
- Turn the lever 60° before pulling the leaf open 50° to succeed.
- Reward structure follows the paper's fingertip approach progress, staged
  handle/door angular progress, milestone bonuses and joint-speed penalty.
- The baseline profile contains 69 proprioceptive values, 16 binary mechanical
  contacts using the 0.01 N threshold, and two task-range values: 87 total.
- The scene has a grounded arm beside a freestanding dark door frame, grey leaf,
  red horizontal lever and checker floor, as in the training video.

Handle angle, door angle, handle position and latch state are diagnostic/reward
state. They are excluded from policy observations. The default Xela profile
uses 368 taxels and ten-sample histories instead of the baseline contact vector.
It retains the previously validated taxel ordering and CAD contact surfaces.
There is no table or grasp-task shelf in this scene.

## Explicit reconstruction assumptions

The paper/video do not specify asset dimensions, masses, friction, actuator
gains, exact initial robot pose, reward coefficients or latch implementation.
Those values are configurable local assumptions, recorded in
`configs/door-provenance.json`, rather than measured DexTouch parameters.
The leaf is 0.68 × 0.90 × 0.035 m; its nominal bottom is 0.25 m above the floor.
The hinge plane is X=0.65 m. The nominal hinge Y=-0.485 m places the lever near
the robot's working region. The frame moves with the randomized door.

The door has two passive joints. The handle rotates about its spindle; the
leaf swings toward the robot. A narrow physical hinge limit prevents opening
until the lever reaches 60°. The limit then releases, allowing contact-driven
opening. A 5° hysteresis and 0.5° closed-angle tolerance let the latch re-engage
on closing. This approximates the required turn-then-pull sequence; it is not a
claim about the authors' latch code. A preloaded return spring holds the lever
horizontal against gravity. Frame, leaf and lever are separate closed SDF
collision meshes; the frame opening and the handle's L shape remain concave.

Physics runs at 120 Hz, robot actions at 10 Hz and synchronized force/q/dq
history at 100 Hz. These inherit the project's development controls and sensor
adapter. The 16 baseline contact regions approximate the paper's FSR locations.
Nominal simulated force is not calibrated magnetic Xela data and must not be
passed directly to the released magnetic-domain JEPA encoder.

## Run and validate

From the project root, build/check assets with the CPU environment:

```bash
.venv/bin/python scripts/build_door_asset.py
.venv/bin/python scripts/validate_door_contract.py
```

On an allocated GPU:

```bash
bash scripts/sim_python.sh scripts/validate_door_sim.py
bash scripts/sim_python.sh scripts/validate_door_touch.py
bash scripts/sim_python.sh scripts/run_door.py --steps 30
# The DexTouch-like observation profile:
bash scripts/sim_python.sh scripts/run_door.py --config configs/door-dextouch.json --steps 5 --output logs/door-baseline.npz
```

Alternatively, submit `sbatch scripts/door_task.sbatch` from the project root.
The runner saves force/proprioception recordings, diagnostic angles and JSON
metadata to `logs/door-rollout.*`, and a measured-pose USD scene to
`assets/generated/door-scene.usd`. `hold` and `random` are diagnostic actions;
neither is a trained opening policy. To change geometry/masses, rebuild with
`scripts/build_door_asset.py --config YOUR_CONFIG.json`; stale asset parameters
are rejected at startup.

The checked preview is `logs/door-closed-preview.png`. To render a fresh snapshot
after running the physics validator:

```bash
.venv/bin/python scripts/prepare_render_scene.py assets/generated/door-closed-scene.usd assets/generated/door-closed-display.usd
bash scripts/render_python.sh scripts/validate_rendering.py --scene /workspace/assets/generated/door-closed-display.usd --root-prim /World/Robot --name door-closed-preview --eye -1.7 2.2 1.7 --target .3 -.1 .55
```

Validation covers randomized/reproducible resets, timing, history clearing,
actor observation boundaries, timeout, blocked pulls, threshold release and
opening beyond 50°. The full opening mechanics test uses explicitly labelled
diagnostic torques on the door joints. A separate test uses robot-finger
contact, with zero door-joint torque commands, to turn the lever past 60° and
verify both Xela and baseline contact signals. Neither proves a learned robot
can complete the task. The existing grasp environment has a regression smoke
test after the shared sensor/lifecycle refactor.

## Sources

- [DexTouch paper, task definitions and rewards](https://arxiv.org/html/2401.12496v2)
- [Authors' project page](https://lee-kangwon.github.io/dextouch/)
- [Door training video used for scene layout](https://lee-kangwon.github.io/dextouch/videos/training_opening.mp4)

Cached references are under `logs/dextouch-reference/`. Exact benchmark
comparisons still require the authors' assets, parameter settings and training
protocol; this environment supports development while those are being obtained.
