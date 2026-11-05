# Force-JEPA failure diagnosis and corrective pilot

The original online trials had no finger contact. Full-length reruns also failed all three tasks: grasp did not lift, door did not rotate the handle, and valve did not establish contact.

In the full-length grasp baseline the controller spent 164 actions in its transport phase although the evaluator never detected an object lift. Its phase switch used palm height without confirming a grasp. The corrective guard requires sustained thumb-plus-finger contact and closure, and recovers when that opposition is lost.

Changes: explicit workspace search, closing and opposing-finger confirmation, contact-loss recovery, task-specific geometric reference paths, train-only servo fitting plus robot forward kinematics, a persistence-initialized latent residual, finger-contact heads, and event/task-balanced replay. The trained force-JEPA/fusion representation remains frozen so this experiment isolates dynamics and control changes.

Four additional physical simulation rollouts were recorded from an object-aware scripted pick teacher. They include successful and failed attempts; canonical episode-group splits keep the independent validation rollout out of training. Teacher success does not establish learned control success.

## Matched eight-step latent prediction

| Split | v1 L1 | v2 L1 | Persistence L1 |
| --- | ---: | ---: | ---: |
| validation | 0.2479 | 0.2637 | 0.2482 |
| unseen_objects | 0.2519 | 0.2709 | 0.2621 |
| progress_validation | 0.0436 | 0.2502 | 0.0319 |

## Observable robot prediction

Mean palm-position error over the same eight imagined steps. The revised result includes the explicit robot model; any improvement here cannot be attributed solely to JEPA.

| Split | v1 error (m) | v2 error (m) | Persistence (m) |
| --- | ---: | ---: | ---: |
| validation | 0.2844 | 0.0301 | 0.0650 |
| unseen_objects | 0.2493 | 0.0278 | 0.0596 |
| progress_validation | 0.1789 | 0.0584 | 0.0354 |

## Full-length control

| Task | Original CEM | Revised CEM + prior | Prior only |
| --- | --- | --- | --- |
| grasp | 0/1 | 0/1 | 0/1 |
| door | 0/1 | 0/1 | 0/1 |
| valve | 0/1 | 0/1 | 0/1 |

Measured progress on the diagnostic reset (seed 10000):

| Controller | Object lifted | Door latch released | Door opening | Valve clockwise |
| --- | --- | --- | ---: | ---: |
| Original | False | False | 0.0° | 0.0° |
| Revised CEM + prior | False | True | 7.0° | 68.2° |
| Prior only | False | False | -0.0° | -32.2° |

Door opening must reach 50° and valve rotation 135°; releasing the latch or making a partial turn is not full task success.

The revised valve trial remained in acquisition for the whole episode. Its partial rotation was produced during search, not sustained tracking of the intended turning trajectory. Phase labels and actual task progress must be assessed separately.


## Follow-up: separate auxiliary gradients

The first revision improved robot-state prediction but worsened held-out latent prediction. A second model therefore starts again from the original checkpoint with a zero residual and trains 1,000 updates with observable-head gradients stopped at the predicted latents. Latent dynamics receives teacher-forced and autoregressive latent losses only.

| Split | Follow-up latent L1 | Persistence |
| --- | ---: | ---: |
| validation | 0.2363 | 0.2482 |
| unseen_objects | 0.2388 | 0.2621 |
| progress_validation | 0.0221 | 0.0319 |

Follow-up full-length grasp: **0/1**. Door and valve have not been rerun with this second checkpoint. Artifacts: `runs/force-jepa-v3/`.

The gradient-separated **v3 checkpoint is preferred for prediction**: it beats persistence on the validation comparison, unlike v2. The v2 control outcomes above remain a diagnostic of that earlier checkpoint. The encoder and fusion tensors are exactly unchanged in both revisions.


The prior-only comparison uses the same tactile/proprioceptive inputs and geometric reference paths without learned model selection. Door and valve paths encode nominal task geometry. No actor receives simulator object poses, actual hinge/valve angles, reward, or success flags. Evaluator-only diagnostics are stored after control. Physics, reset distributions and success thresholds are unchanged.

These are single-seed diagnostic trials, not success-rate estimates or proof that JEPA is necessary. The original tactile JEPA had low pooled rank on its small diagnostic set; representation improvement and broader held-out-seed evaluation remain separate follow-up experiments.

Report complete: **True**. Full metrics: `runs/force-jepa-v2/improvement-results.json`.

Reproduce: `sbatch scripts/train_force_improvements.sbatch`, then submit `scripts/evaluate_force_improvements.sbatch` with an `afterok` dependency on that training job. Regenerate this report with `.venv/bin/python scripts/summarize_force_improvements.py`.

The follow-up training/evaluation command is `sbatch scripts/train_force_separated.sbatch`. Its grasp evaluation uses the resulting `runs/force-jepa-v3/world.pt` with `scripts/pipeline.py evaluate --task grasp --episodes 1 --steps 200 --seed 10000` and the matching `runs/force-jepa-v3/config.json`.
