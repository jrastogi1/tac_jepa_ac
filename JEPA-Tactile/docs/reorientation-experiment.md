# Controlled force-domain reorientation experiment

This is a fixed-wrist development variant based on Isaac Lab **2.3.2**'s Allegro robot configuration and physics, rather than the original full-state RL benchmark. It uses a 45 × 35 × 55 mm asymmetric cuboid (34.65 g), gravity, the original 0.5 Nm finger torque limit, 1/120 s physics, and four position synergies at 30 Hz. Actions move ordinary joint targets; there are no object attachments or object-state writes during a trajectory.

The observations are **ten frames of object-filtered XYZ resultant contact forces on sixteen finger links**. They are coarse virtual tactile measurements, not 368 calibrated Xela taxels or magnetic readings. No pretrained magnetic-domain weights are used. All compared encoders are trained on the same simulated-force domain.

## Physical gates and shared data

The scripted training-only calibration found 67 stable grasp configurations from 1,024 hand poses. One 15° world-Y rotation reached 1.45° error on its first run and 3.10° on replay. Snapshot restoration rebuilds ten frames of genuine contact history; it does not restore PhysX solver caches bitwise. Some unstable perturbations vary substantially on replay. The counterfactual benchmark measures and reports this noise floor.

`data/reorientation-shared-v1/transitions.npz` contains **20,000 training, 4,000 validation, and 4,000 test transitions**, grouped by **46/10/11 disjoint grasp configurations**. They include stable holds, random persistent actions, constant micro-rotation perturbations, contact-loss attempts, and recovery attempts. No failures are filtered from dynamics training. Of all transitions, 96.7% contain contact and 54.7% satisfy the defined two-finger retention check. The audit verifies finite values, action limits, causal history alignment, and split isolation. The corrected 2.5k/5k/10k budgets select nested sets of 50/100/200 complete 50-step episodes, rather than random overlapping history windows from all 400 training episodes. Each episode adds ten genuine warmup force frames, giving 3k/6k/12k/24k observed frames including warmup. Shared stable-reset and goal-reference calibration is separate from these learning-data budgets. The same episode membership is used for every encoder and training seed.

Object poses are stored separately as evaluation labels. Neither representation pretraining nor action-conditioned dynamics receives pose, orientation, joint positions, or privileged task state. Separate orientation probes and the optional goal-cost ablation explicitly use orientation supervision.

Goal references are recorded offline from valid physical target configurations. The reference gate requires target error ≤3° on the selected trajectory in two replays, median error ≤3° over replicas, and ≥90% retention. There are 28 valid nominal references, including six independently held-out test grasps. Reference-search actions are never provided to the controller. This is a benchmark conditional on valid initial grasps and available tactile goals, not an unknown-object search task.

## Matched comparison

Each 32D encoder has the same MLP architecture, initialization for a given seed, normalization, and training subset. The systems are raw tactile dynamics, frozen random encoder, AE, 50%-masked AE, JEPA, and JEPA with shuffled dynamics-training actions. AE/MAE/JEPA receive 1,500 pretraining updates, batch 256, AdamW at 3e-4. JEPA predicts an EMA teacher's next-history representation from masked current history, with variance/covariance regularization against collapse. No orientation labels enter these objectives.

Encoders are frozen before 2,500 dynamics updates. All systems use the same two-hidden-layer, width-256 action-conditioned residual predictor and contact head. Raw tactile retains all 480 inputs and therefore has more input/output parameters; it is an additional practical baseline. The shuffled-action ablation **copies the exact frozen JEPA encoder and normalization**, then permutes actions within training batches. Dynamics minibatches use a common seed independent of pretraining. Contact-head targets come from observed force contacts, not orientation labels.

Each system is trained at 2.5k, 5k, 10k, and 20k transitions with three seeds: **72 final models**. Validation selects checkpoints. Training wall time, GPU model, parameters, data hashes, and encoder hashes are recorded. Timing comparisons should account for GPU differences between allocations. Earlier `runs/reorientation-v1` models are exploratory. `runs/reorientation-v2` supplies the full-data models and physical robustness/goal-ablation results. `runs/reorientation-v3` corrects the smaller data budgets to complete episodes and reuses the unchanged 20k models, with explicit reuse provenance.

## Experiments

**A: Physical action ranking.** At each eligible held-out grasp, 32 common actions are actually executed from restored matched states, with three replay measurements. The common physical cost is target angular error in degrees plus a 45° physical-object-loss penalty (center moves beyond 0.10 m from its initial in-hand position). Report Spearman action-ranking correlation, best-action regret, contact-retention accuracy, and replay variation. Primary ranking uses one actual control step and the corresponding one-step prediction.

**B: Closed-loop control.** The same one-step CEM uses population 64, three iterations, eight elites, and 50 control steps. Every final model receives 50 matched evaluation episodes. The objective is normalized predicted latent distance to the recorded tactile goal plus a common predicted-contact penalty. Distance normalization and supervised goal-head calibration use the same complete-episode selection as the respective model, with no extra training observations. Success requires final orientation error ≤5° and physical object retention throughout. A change in finger-contact count is not itself an object drop. Contact-head accuracy is reported separately against the two-finger contact check. Report success, final angular error, and drop rate. Ground-truth object angle is used only by the scorer.

**C: Data efficiency and generalization.** Success and action-ranking regret are compared across the four shared data budgets. At 20k, all systems and training seeds are evaluated with a larger unseen 50 × 38 × 60 mm cuboid at **fixed 34.65 g mass**, friction 0.6, 0.05 N sensor noise, and 25% missing tactile links. Size and friction have independently recorded goal references. Eligibility is intersected with nominal reference availability, and all models use the same initial grasp IDs within each condition. Report eligible grasp counts; nominal tests use six, size four, and friction three. Noise is consistent across overlapping history windows; missing links stay fixed within an episode. Goal references remain clean.

**Explicit supervised goal-cost ablation.** Weak frozen orientation probes motivate a separate angular goal-cost head trained on orientation-labeled, same-grasp pairs. Encoder and dynamics weights stay frozen. All systems use identical head architecture, data, optimizer, and validation protocol. The shuffled-action model reuses JEPA's exact goal head. This ablation must be reported separately from unsupervised tactile-goal planning.

## Reproduce

```bash
.venv/bin/python scripts/download_reorientation_assets.py
sbatch scripts/reorientation_physics.sbatch bootstrap --output runs/NEW-bootstrap --num-envs 1024 --seed 1101
sbatch scripts/reorientation_physics.sbatch collect --snapshots runs/NEW-bootstrap/stable-grasps.pt --output data/NEW-shared --transitions 20000 --num-envs 128 --seed 1200
sbatch scripts/reorientation_references.sbatch --bank runs/NEW-bootstrap/stable-grasps.pt --output data/NEW-goals --candidates 32 --rounds 5
.venv/bin/python scripts/validate_reorientation.py
```

After collection and reference recording finish, run training with a new output root:

```bash
REORIENT_DATA=data/NEW-shared/transitions.npz REORIENT_OUTPUT=runs/NEW-models \
  sbatch --array=0-11%3 scripts/train_reorientation.sbatch
```

After all training jobs finish, run physical ranking, followed by control:

```bash
sbatch scripts/reorientation_evaluate.sbatch rank --models runs/NEW-models \
  --references data/NEW-goals --dataset data/NEW-shared/transitions.npz --output runs/NEW-ranking
# Wait for ranking to complete before the control benchmark.
sbatch scripts/reorientation_evaluate.sbatch control --models runs/NEW-models \
  --references data/NEW-goals --dataset data/NEW-shared/transitions.npz --output runs/NEW-control --episodes 50
```

The final measured [results and figures](reorientation-results.md) are saved separately from this protocol. The workflow job manifest and per-stage results under `runs/reorientation-v3/` record the current run. Use new output paths for a new run: writers deliberately refuse to overwrite existing results. Read the final report and recorded metrics rather than treating submitted jobs as completed experiments. No claim that JEPA is superior is warranted without the physical comparisons supporting it.
