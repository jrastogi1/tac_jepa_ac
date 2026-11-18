# Frozen PPO+JEPA evaluation in native Isaac Gym

> Historical setup: the first native port used 20 mm hand contact offsets and 1 mm rest offsets. The source USD authors 2 mm and zero. These were corrected during the [complete native reproduction](gym-equivalent-reproduction.md). Results on this page describe the earlier port; use its recorded commit for exact reproduction. Current scripts use the corrected physics.

The selected policy achieved **3.8% success (5/132 held-out episodes)** in the native TacSL Isaac Gym port of the fixed-wrist reorientation task. The grasp-cluster bootstrap 95% interval is 0–8.3%. There are 11 independent test grasps; repeated episodes are not independent samples. Drop rate was 2.3% (3/132), and mean final angular error was 20.2 degrees.

| Split | Successes | Success rate | Drops |
| --- | ---: | ---: | ---: |
| Held-out test | 5/132 | 3.8% | 3/132 |
| Matched validation | 13/128 | 10.2% | 1/128 |
| Previously recorded validation in Isaac Lab | 92/128 | 71.9% | — |

## Policy and protocol

The checkpoint was selected before native evaluation by highest recorded validation success among PPO checkpoints with positive JEPA auxiliary weight. It is `fork550-jepa-seed-1/best.pt`, with auxiliary weight 0.1. This fork's best checkpoint is its iteration-zero inherited 550-iteration PPO+JEPA actor. No retraining, weight updates, or checkpoint selection on native results occurred.

Checkpoint SHA-256: `6ca864579b3a392e3d3585e740f49d829a9a1fc55f69d488f4600722b5077c98`.

The actor receives ten frames of 16-link object-filtered normal contact forces, its previous executed four-dimensional synergy command, and an explicit relative orientation goal. Inference uses the deterministic mean, updates recurrent state each control step, and holds each command for five steps. Physics runs at 120 Hz with four physics steps per control step. Evaluation lasts 50 control steps, with goals +15, -15, +30, and -30 degrees about world Y. Success requires final orientation error at most five degrees and object displacement below 0.1 m throughout the rollout.

The 11 held-out saved grasps receive four goals and three repeats each. The separate 128-episode validation assignment matches the original saved trace exactly. Reset transfers joint positions, velocities, and object state, then collects ten fresh force-history frames. All reset transfer errors were zero; all 260 initial histories had contact force. Warmup displacement reached 7.6 cm, below the drop threshold, but contributes to the transfer limitations below.

## Checks and interpretation

Independent SciPy rescoring reproduced every success and drop decision and verified the world-Y targets. Replaying the original observation trace through the frozen actor reproduced saved actions within a maximum absolute error of `5.75e-6`. Actor weights, checkpoint bytes, and the saved grasp bank remained unchanged. A known-weight resting-box probe verified contact normal sign and Newton units with relative error below `1e-6`. Parallel reset coordinates were checked explicitly.

The native task preserves the 16 moving joints, original USD convex collision geometry, and authored masses and diagonal inertias. Moving-joint transforms agree within `1.83e-9` m and `1.23e-7` in rotation-matrix entries. Automatic centers of mass and principal axes were resolved from convex geometry with uniform density where the USD left them unset. Collision cooking, mass-property inference, solver behavior, and reset warmup can differ across engines. Initial grasps originated in Isaac Lab.

**This policy does not retain its recorded success in this native port.** The comparison includes task-port and physics differences; it does not isolate simulator version as the sole cause. It covers one training seed and this fixed-wrist policy only.

## Artifacts and reproduction

From `JEPA-Tactile`, the local output directory is `runs/gym-ppo-evaluation/final-1/`. It contains `results.json`, `manifest.json`, `trajectories.npz`, and `independent-audit.json`. The committed [evaluation summary](ppo-jepa-isaacgym-evaluation.json) preserves scores and audit evidence. Large checkpoints, generated assets, and trajectories remain local.

Prepare the geometry from the original cached USD:

```bash
bash scripts/jai_python.sh scripts/prepare_gym_reorientation_asset.py \
  --usd /cmlscratch/shane10j/WorldModels/JEPA-Tactile/assets/vendor/isaac/Robots/WonikRobotics/AllegroHand/allegro_hand_instanceable.usd
```

On an allocated GPU, calibrate contacts, then evaluate into a new output directory:

```bash
bash scripts/jai_gpu_python.sh scripts/validate_gym_contact_forces.py
bash scripts/jai_gpu_python.sh scripts/evaluate_gym_reorientation_ppo.py \
  --checkpoint runs/gym-ppo-evaluation/inputs/selected-ppo-jepa.pt \
  --bank /cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/reorientation-bootstrap-v2/stable-grasps.pt \
  --protocol /cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/reorientation-progress-v1/protocol.json \
  --output runs/gym-ppo-evaluation/reproduction
bash scripts/jai_python.sh scripts/audit_gym_reorientation_ppo.py \
  --evaluation runs/gym-ppo-evaluation/reproduction \
  --old-validation /cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/autoresearch-v1/tactile-ppo/fork550-jepa-seed-1/validation-0.npz
```

The launcher enforces Jai's pinned runtime and submodule sources. Generated asset and contact calibration manifests record the exact native inputs. The broader Isaac Lab training, grasp, door, valve, and rendering pipelines remain outside this evaluation.
