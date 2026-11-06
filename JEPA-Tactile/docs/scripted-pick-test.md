# Scripted physical pickup check

`scripts/run_scripted_pick.py` tests the existing grasp-and-transport environment
with an object-aware, non-learning controller. It does not use the JEPA model or
CEM. A top-down finger/thumb pinch, arm IK waypoints and joint PD control lift
the object, move sideways to clear the shelf, and lower it toward the goal.

The verified case uses the existing `061_foam_brick` asset (28 g), seed 0, its
normal randomized reset, and the original configuration. Physics, friction,
actuator gains, collision geometry, goal, tolerance, lift threshold and episode
time limit are unchanged. Object poses are read by this diagnostic controller;
it is not a tactile-only research policy. There are no object pose/velocity
writes, grasp attachments or artificial holding forces after reset.

The successful run completed in 16.1 simulated seconds. The environment reported
`success=True`, `ever_lifted=True`, `hand_contact=True`, `fallen=False`, with goal
distance 0.04922 m against the original 0.05 m tolerance. Maximum object-center
height was 0.13055 m above the shelf. This is one scripted case, not a claim of
robust performance across objects and reset seeds.

On an allocated GPU, from the project root:

```bash
bash scripts/sim_python.sh scripts/run_scripted_pick.py
.venv/bin/python scripts/prepare_render_scene.py assets/generated/scripted-pick-scene.usd assets/generated/scripted-pick-display.usd
bash scripts/render_python.sh scripts/record_scripted_pick.py
.venv/bin/python scripts/record_scripted_pick.py --encode
```

Outputs:

- `logs/scripted-pick.mp4`: 20 fps measured-pose playback, with a two-second final
  freeze so the success result remains readable.
- `logs/scripted-pick.json`: original configuration and environment result.
- `logs/scripted-pick-trajectory.npz`: actual world poses sampled every six
  120 Hz physics steps, with object positions and phase labels.
- `logs/scripted-pick-dev-4.log`: the verified full-task run.

Rendering uses a separate physics-disabled scene copy. It replays measured poses
from the successful simulation rather than animating an invented pickup.
