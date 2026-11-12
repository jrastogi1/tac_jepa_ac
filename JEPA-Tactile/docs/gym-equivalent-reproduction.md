# Complete native reproduction of the PPO+JEPA policy lineage

This run regenerates the inputs to the previously successful PPO+JEPA lineage in Jai's pinned native TacSL Isaac Gym runtime. Encoder weights, normalization, interaction data, imitation labels, initial grasps, and policy checkpoints from the Isaac Lab experiments are not reused. The original robot geometry and task definition remain source inputs to the port.

## Original recipe and native counterpart

| Stage | Reproduced procedure |
| --- | --- |
| Physics and stable resets | Seed 1101, 1,024 candidate grasps, 90 settling steps; contact, retention and velocity gates; repeated 15-degree feasibility probe |
| Shared interactions | Seed 1200, 128 environments, 20,000 train / 4,000 validation / 4,000 test transitions; original five action styles and 50-step episodes |
| Split | Same seeded 70%/15%/remainder procedure over the newly generated independent grasps |
| Temporal indexing | Original observable history/action alignment and masked 1/3/5-step horizons; episode and split boundaries checked |
| Encoder pretraining | Fresh terminal-residual JEPA, seed 1, 1,500 updates, batch 256, learning rate 3e-4; normalization computed from native training forces |
| Imitation data | Newly simulated teacher paths for every train/validation grasp and signed 15/30-degree goal; 10 five-step decisions, 32 candidates, one search round, seed 9200, action scale 0.15 |
| Imitation warm-start | 2,000 updates, batch 32, all four goal relabelings; action/previous-command rescaling 0.15/0.30 |
| Anchored PPO | Fresh policy and critic, 128 environments, five-step held actions, scale 0.30, JEPA weight 0.1, imitation anchor weight 1.0, 16 replay prefixes per PPO minibatch, initial log standard deviation -1.8 |
| Initial and continued training | First 200 iterations, then exact model/optimizer/RNG continuation to 1,000 total iterations; no repeated cloning during continuation |
| Successful checkpoint's fork lineage | Preserve native iteration 550; fork actor/critic/teacher/predictor weights with fresh optimizer/RNG for 200 additional iterations, same native imitation anchor, no additional cloning |
| Selection and scoring | Initial and every-25-iteration validation traces, best-validation checkpoints, final held-out evaluation, saved actions/forces/states, grasp-cluster uncertainty |

The PPO reward, critic inputs, GAE, clipping, sequence minibatches, optimizer, JEPA prediction/EMA/regularization, curriculum, BC labels and replay are retained from the original scripts. Changes adapt simulator startup, state/contact access, CPU/GPU tensor transfers, input paths, native provenance checks, and checkpoint archival. [Original source hashes](gym-equivalent-source-provenance.json) identify the source implementations.

## Collision mismatch found and corrected

The first native search yielded one stable grasp and failed rotation feasibility. It is preserved locally in `runs/gym-equivalent-v1/bootstrap-before-collision-audit/`, with job 8365025's log. The imported native hand shapes used **20 mm contact offsets and 1 mm rest offsets**. The USD explicitly authors **2 mm contact offsets and zero rest offsets** on every hand collision mesh. The native adapter now applies those source settings. It also uses zero asset thickness and preserves loader collision filters through actor filter `-1`, consistent with Jai's native Allegro tasks. The loaded shape filter values were all zero; this is not evidence for a separate collision-filter effect.

Repeating the identical 1,024-candidate search after these corrections produced **85 stable grasps** and passed the repeated rotation feasibility gate, with selected Y-axis error 1.63 degrees. See [bootstrap evidence](gym-equivalent-bootstrap-validation.json). This is a physics/reset gate, not a trained-policy success rate. It also means the earlier 3.8% frozen-policy and 6.1% retraining results used a different port configuration and cannot be attributed solely to missing imitation supervision.

Mass-property inference, collision cooking and solver behavior can still differ across PhysX versions. Identical seeds and recipes do not imply bitwise physical equivalence. The new bank has 85 grasps, versus 67 before; collection follows the same split procedure, yielding 59 train, 12 validation and 14 test grasps. Teacher data therefore contain 2,360 train and 480 validation prefixes, versus 1,840 and 400 previously. These are consequences of the same per-grasp recipe, not copies of the old data.

## Scheduled stages

| Stage | Job | Dependency |
| --- | ---: | --- |
| Corrected native bootstrap | 8365268 | Completed |
| Shared data, encoder, teacher data and audits | 8365073 | Successful bootstrap |
| Native BC/anchor/resume/fork integration preflight | 8365307 | Successful data/pretraining stage |
| Full BC + anchored PPO + exact continuation + evaluation | 8365075 | Running after successful integration preflight |
| Native iteration-550 fork + evaluation | 8365105 | Successful continued training |

The bootstrap, shared-data collection, fresh 1,500-update encoder pretraining, and both teacher-data collections have completed. All 2,360 train and 480 validation imitation prefixes passed the causal audits. See [data validation](gym-equivalent-data-validation.json) and [locked native protocol](gym-equivalent-locked-protocol.json). The short [native integration preflight](gym-equivalent-integration-validation.json) also passed: cloning, nonzero anchor loss, optimizer/model/RNG resume, inherited model-weight forking and subsequent actor updates were verified. Full anchored-training completion and policy success are not yet established. The preflight uses a separate short run and does not initialize or train the full policy. Each stage is conditional on successful completion of its predecessor. The preparation stage audits genuine causal prefix histories, padding, held commands, split membership and dataset hashes. Native training checks that the new bank, encoder dataset and imitation dataset agree with the locked native protocol. Nonfinite losses/gradients stop training.

## Local artifacts

All new artifacts live in `runs/gym-equivalent-v1/`:

- `bootstrap/`: new grasp snapshots, calibration traces and feasibility report.
- `shared/`, `temporal/`, `protocol.json`: new shared data, verified chronological index, locked split and recipe hashes.
- `pretraining/seed-1/terminal-residual/`: newly trained encoder and diagnostics.
- `rotation-paths/{train,validation}/`: new teacher data and causal audits.
- `preflight/`: short integration checks, excluded from full-model initialization.
- `anchored/`, `continued/`: full warm-start/anchored PPO, exact continuation, native iteration-550 archive, histories and checkpoints.
- `frozen-students/`, `fork550-jepa-seed-1/`: native checkpoint lineage and 200-iteration fork.
- `continued/evaluation/`, `fork550-jepa-seed-1/evaluation/`: separately reported selected-policy evaluations.

Logs are `logs/gym-equivalent-{bootstrap,prepare,preflight,train,fork}-JOBID.log`. Each training directory receives a `completion.json` only after its declared budget finishes. The presence of a queued job is not evidence of completion.

```bash
squeue -j 8365073,8365307,8365075,8365105
tail -f logs/gym-equivalent-prepare-8365073.log
```

The larger historical research effort also contains unrelated control and ablation experiments. This reproduction follows all ancestors of the selected seed-1 PPO+JEPA policy rather than using their unrelated checkpoints or conclusions as training inputs.

## Completed run and deeper diagnosis

The full 1,000-iteration continuation and 200-iteration fork completed. Their selected checkpoints scored 35.1% (59/168) and 46.4% (78/168) on the new native test bank, both with zero displacement drops. These are results for a regenerated cohort. A [controlled cross-simulator audit](physics-cause-audit.md) subsequently reproduced the old 71.9% reference, isolated validation-distribution drift and backend-dependent transfer loss, and corrected an invalid comparison of shared retained-label definitions. The 54.7% and 99.3% shared-data retained fractions describe different label semantics and must not be interpreted as a change in drop rate.
