# Scripted door and valve controllers

These are local, object-aware diagnostic teachers, implemented in
`jepa_tactile/scripted_tasks.py` and launched by `scripts/run_scripted_task.py`.
They are hand-written, use simulator object poses and hinge angles, and have
no learned weights. They are not the proposal's tactile-only JEPA/CEM policy
and contain no code obtained from the official V-JEPA 2 AC repository.

Only the robot's 22 normalized joint-position targets are commanded. The
controller does not reset object states after the ordinary randomized reset,
apply object torques, attach objects, or change task physics or thresholds.
Joint PD control and physical robot/object contact produce the motion.

## Valve

An open middle fingertip approaches the sampled valve, presses its crossbar,
and follows a clockwise circular stroke. The script chooses an equivalent
crossbar from the sampled initial angle without changing the valve state.
It permits a bounded extension of the stroke to account for contact slip.

Verified on normal randomized resets:

| Seed | Clockwise rotation | Simulation time | Report |
| --- | --- | --- | --- |
| 2 | 135.11 degrees | 11.4 s | `logs/scripted-valve-dev.json` |
| 30 | 136.87 degrees | 11.1 s | `logs/scripted-valve-seed30.json` |

The original success criterion is greater than 135 degrees clockwise from the
sampled initial angle. These selected reachable cases establish successful
contact-driven operation; they do not establish reliability across the full
randomized workspace. Other tested placements can exceed the arm's IK reach
before completing the stroke.

On an allocated GPU node, from the project directory:

```bash
bash scripts/sim_python.sh scripts/run_scripted_task.py --task valve --seed 2
bash scripts/sim_python.sh scripts/run_scripted_task.py --task valve --seed 30 --name scripted-valve-seed30-repeat
```

## Outputs and training boundary

Each run writes `logs/<name>.json`, a measured-body-pose trajectory
`logs/<name>-trajectory.npz`, and `assets/generated/<name>-scene.usd`.
Failures exit nonzero and retain diagnostics, but do not save a successful
learning episode. Success saves an episode under `data/scripted/`.

The learning episode uses the existing replay schema: T actions and T+1
causal force histories, proprioception and contact labels, plus joint bounds
and terminal flags. It has `domain=force` and
`teacher_uses_privileged_state=true`. Object poses and hinge angles stay in
the separate diagnostic trajectory, not actor inputs. No Xela magnetic
calibration is claimed. These few successful episodes are smoke-test data;
collect diverse trajectories before using them to train the pipeline.
