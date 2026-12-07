# Precision stock Allegro PPO

This experiment uses the original stock Allegro simulation and RSL-RL PPO to test whether one privileged policy can acquire arbitrary orientations and stabilize them. The environment registers as `Isaac-Repose-Cube-Allegro-Precision-Direct-v0`. The reference stock experiment remains in [the November 24 report](../../docs/november-24-reorientation-results.md).

## Implementation

- `environment.py` subclasses the stock environment. It inherits the articulation, cube, collision, reset, actuator and absolute action mapping. The actor and critic see the 124 stock observation values, 16 normalized current command targets and six task-state values. Stock clipping occurs on the physical joint targets. The upstream RSL-RL action wrapper has no extra action clamp, and the original squared-action penalty still uses the raw actions.
- `task_math.py` implements world-frame quaternion goals, shortest-arc error, per-lane dwell and reward components. Sampling keeps the four-category mixture by rejection within the sampled category. Successive goals reject targets inside tolerance plus 0.5°. About a third of large-category samples are exactly 180°. A tenth of small-category fixed goals are exactly 0°.
- Each reset samples the 50/50 fixed and successive mixture. Fixed goals keep their awarded flag through reentry and curriculum changes. Successive goals resample upon verified dwell with the hand, object and timer untouched. The near-goal angular-speed penalty vanishes at 20° and beyond.
- `train.py` uses the upstream runner and optimizer. A checkpoint labelled `update-02500.pt` has 2,500 completed updates. The first rollout after that checkpoint uses stage 2. The simulator retains its live state at curriculum boundaries within a job. Resume restores the model, both normalizers, optimizer, adaptive learning rate and cumulative counts. A new simulator process starts with fresh physical and random state.
- `bootstrap.py` distinguishes task termination from external truncation. The finite task deadline is 300 control steps and does not bootstrap. The runner bootstraps across a live rollout boundary. An external truncation producer must supply pre-reset `final_observation` alongside its timeout mask so the wrapper can add the correct value before RSL-RL cuts the GAE trace.
- `evaluate.py` sets fixed targets inside the reset path. It saves pre-reset metrics, paired strict and terminal outcomes, and actuator traces. Native mode uses the stock sampler, 0.2 rad and one-decision verification. Fixed stock mode reports ticks 50, 160 and 298. Extended runs normalize remaining time over 600 ticks and are a separate horizon from training. The project criterion adds a 10 cm excursion limit. Stock observations do not enable fingertip-force signals.
- `plot.py` reads completed evaluations, plots the checkpoint curves and publishes model references. `watch_checkpoints.sh` submits available interim evaluations while the training job runs. Final jobs depend on successful completion of training and require the published final checkpoint.

## Commands

Run from the JEPA-Tactile repository root.

```bash
# User-facing production launcher. Checks the completed GPU smoke artifacts and sizes
# wall time from measured throughput before submitting one 20,000-update job.
.venv/bin/python scripts/precision_stock_ppo/launch_production.py

# Resume into a new directory from a verified checkpoint.
sbatch --time=12:00:00 scripts/precision_stock_ppo/train.sbatch \
  --output runs/precision-resume --num-envs 8192 --seed 2501 \
  --resume PATH_TO_CHECKPOINT --end-update 20000

# Evaluate one checkpoint on the comparable stock panel.
sbatch scripts/precision_stock_ppo/evaluate.sbatch \
  --checkpoint PATH_TO_CHECKPOINT --protocol fixed --repeats 16 \
  --output runs/precision-fixed-evaluation

# Dense 20-second project condition on the stock cube.
sbatch scripts/precision_stock_ppo/evaluate.sbatch \
  --checkpoint PATH_TO_CHECKPOINT --protocol dense --repeats 16 \
  --max-ticks 600 --drop-criterion project --output runs/precision-dense-20s
```

The production launcher queues the corresponding native, fixed, dense and random-axis evaluations at the final checkpoint. It records the exact arguments, Slurm IDs, throughput, normalized resource request and resolved configurations under the production run directory.
