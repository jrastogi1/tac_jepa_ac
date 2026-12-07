# Current-teacher tactile precision distillation

This run uses the published 25,000-update privileged teacher on the **stock cube**, as requested. Its dense development results support using it as a demonstration source. Formal locked per-angle qualification and transfer to the asymmetric cuboid remain separate questions.

## Observations and data

The tactile input is a 16-link by 3-axis matrix of object-to-link normal-force resultants in Newtons, sampled after each four-substep physics decision. The fixed wrist frame aligns with the simulator world. The actor also receives joint positions and velocities, previous actions, actual commanded joint targets, the goal, remaining time, episode mode and the one-time reset orientation calibration. Ongoing cube pose, velocity, error, reward and outcomes are auxiliary labels in a separate archive. There are no taxels, shear measurements or measured slip in this pipeline.

The first pre-action force sample is zero at physical reset. All subsequent actor features use only information available before the next command. Post-action teacher data is captured before simulator auto-reset can overwrite a terminal state. Imitation predicts clipped normalized commands because the stock actuator saturates physical commands. The physical joint-target loss is independently computed in rad².

Eight fixed-goal shards collect 1,024 episodes and four successive-goal shards collect 512. The fixed-goal panel is evenly split between signed world-Y goals and randomly oriented axes, with exact 180° goals included. The successive panel samples the precision goal distribution and changes goals without a physical reset. The learning split is by physical reset hash. Closed-loop development and test rollouts use disjoint seeds from the demonstration bank.

## Measurements and jobs

The direct arms are proprioception, raw tactile, recurrent proprioception, recurrent raw tactile, a random tactile encoder, a reconstruction encoder, frozen observation-only JEPA, action-conditioned JEPA, and fine-tuned observation-only JEPA. All use the same demonstrations, clipped command targets and split. JEPA uses an EMA target and variance penalty, and compares 1-, 5-, 10- and 20-decision prediction against persistence. The action-conditioned comparison includes a one-step run and shuffled-action evaluation. Matched offline probes use link-normal history and reserve simulator state for labels.

The Slurm controller verifies artifact completeness before each dependent stage. It selects models using autonomous development success, schedules matched seed replications and initiates up to five DAgger rounds when offline imitation is below 80% terminal success. Teacher queries and interventions are counted separately. Test evaluations execute student actions alone. A pilot online threshold of 10% terminal success and 25% strict reach schedules conservative asymmetric PPO comparisons at about 10 million online decisions. The critic can observe privileged state and the actor remains sensor-only with proprioception. There is a direct PPO arm and a critic-calibration arm. Further online scale and physical perturbations depend on the measured results.

Example launch from the JEPA-Tactile root, after the sensor and collector smoke publishes its completion manifest:

```bash
.venv/bin/python scripts/tactile_precision_distillation/pipeline.py \
  runs/tactile-precision-current-teacher-20261126 collection
```

Use `jobs.json` for submitted commands, job IDs and stage dependencies. Refresh `progress.json` from completed artifacts with:

```bash
.venv/bin/python scripts/tactile_precision_distillation/status.py \
  runs/tactile-precision-current-teacher-20261126
```
