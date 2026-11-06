# Physically grounded tactile-progress experiment: reproduction

This run adds supervised physical-progress heads on frozen tactile encoders, recurrent memory diagnostics, matched continuous control, and training-only behavior cloning. It does not pretrain encoders again. The completed outputs are in `runs/reorientation-progress-v1`; results and limitations are in [the report](reorientation-progress-results.md).

## Inputs and preservation

Use the existing project checkout and its Isaac Sim 5.1.0 container, Isaac Lab source checkout, `.sim-site` dependencies, and original 20,000-transition dataset. `protocol.json` records the original commit, pre-existing dirty working tree, environment configuration, original train/validation/test grasp groups, and SHA256s of protected simulator/data/model files. Fifteen original model checkpoints are read-only inputs. This is an additive experiment; do not reset the dirty checkout or overwrite earlier runs.

`source/` archives the final reproduction implementation; `source-manifest.json` hashes its working-tree sources, new datasets, model checkpoints and metadata. The configurable output-root helper and final reporting scripts were added after the experiments. This archive is the final implementation, not a claim that every historical job ran byte-identical script text. Historical Slurm logs remain in `logs/`.

The machine runtime is recorded in `environment.json`: Python 3.11.13, PyTorch 2.7.0+cu128, CUDA 12.8, RTX 2080 Ti, two Torch threads. Bitwise replay across simulator/GPU versions is not promised; repeated branch outcomes quantify physical replay noise.

## Fresh output root and execution

Run from the project root. The root must be fresh. Both variables below are necessary because `sim_python.sh` uses Apptainer `--cleanenv`; `APPTAINERENV_` forwards the value into the container.

```bash
export REORIENTATION_PROGRESS_RUN=runs/reorientation-progress-repro
export APPTAINERENV_REORIENTATION_PROGRESS_RUN="$REORIENTATION_PROGRESS_RUN"
.venv/bin/python scripts/prepare_progress_experiment.py --dry-run
.venv/bin/python scripts/prepare_progress_experiment.py
mkdir -p logs
```

Use an allocated NVIDIA RTX GPU node for every `bash scripts/sim_python.sh ...` command below. Existing batch wrappers request partition `tron`, account `nexus`, one RTX 2080 Ti, four CPUs and 24 GB. They use `SLURM_SUBMIT_DIR`; submit from the project root. For unwrapped commands use an interactive allocation or a batch job with the same resources. Arrays within a phase can run concurrently, but wait for completion and inspect the phase gate before starting the next phase. Summaries and pure CPU validators may run with `.venv/bin/python`. Record the actual GPU/container runtime:

```bash
bash scripts/sim_python.sh scripts/record_progress_environment.py
.venv/bin/python scripts/validate_progress_core.py
.venv/bin/python scripts/validate_progress_models.py
```

## Phase 1: collect and audit counterfactuals

First collect a four-state smoke sample under a distinct output folder and inspect its audit. Then collect the 100-state pilot and stop if the action-effect gate fails.

```bash
bash scripts/sim_python.sh scripts/collect_progress_counterfactuals.py --output "$REORIENTATION_PROGRESS_RUN/smoke-data" --split train --states 4 --repeats 2
.venv/bin/python scripts/audit_progress_counterfactuals.py "$REORIENTATION_PROGRESS_RUN/smoke-data"
bash scripts/sim_python.sh scripts/collect_progress_counterfactuals.py --output "$REORIENTATION_PROGRESS_RUN/data/train" --split train --states 100 --repeats 2
.venv/bin/python scripts/audit_progress_counterfactuals.py "$REORIENTATION_PROGRESS_RUN/data/train"
sbatch --array=1-4 scripts/collect_progress_splits.sbatch
```

The held-out array creates validation (20 states), nominal test (22), unseen-large (22), and unseen-aspect (22). The last two use the existing diagnostic configuration files and original test grasp IDs; these are geometry changes in the same object family. Audit every cohort and require its action-effect gate. Training includes all 46 training grasp IDs; validation/test groups remain disjoint. There are 16 commands, two physical repeats and horizons 1/3/5. Constant action prefixes produce nested endpoints, not independent horizon trajectories. The ±15° goals are labels on the same physical transitions. Previous commands and histories come from real chronological prefixes of at most 12 executed steps. Reference actions are inserted into training candidates only. Negatives, ties and failures are retained.

The collector calls `restore_causal` to restore genuine tactile history after snapshot restoration. Pose and history assertions execute before branches; see [the history erratum](branch-history-erratum.md). Held-out reference histories are used later only as goals for legacy/oracle diagnostics, never as progress-head training targets or test expert action labels.

## Phase 2: frozen feature comparison

```bash
sbatch --array=1-3 scripts/train_progress_features.sbatch
# Wait for all three jobs, then:
bash scripts/sim_python.sh scripts/evaluate_progress_predictors.py --phase features --output "$REORIENTATION_PROGRESS_RUN/evaluation-features"
.venv/bin/python scripts/summarize_progress_ranking.py --phase features
```

Each seed trains raw, MAE, original JEPA, action-k1 JEPA, random encoder, and an action/goal-only baseline, each with regression alone and regression plus ranking: 36 heads. Budget: 3,000 AdamW updates, 3e-4, 32 state/goal/horizon groups ×16 candidates per batch. Inputs: current frozen representation, explicit goal, candidate action prefix and horizon. Training target: physical angular error before minus after. The ranking term ignores near ties below the train-derived replay-noise threshold. A 64D projection feeds the same initialized 256-wide two-hidden-layer core. Raw observations require more projection parameters; parameter counts and training times are in each `metrics.json`.

The objective is selected by validation rank correlation averaged across three seeds for each representation; test results do not select objectives or checkpoints. `ranking-features.json` contains per-horizon paired intervals and a control gate requiring positive lower bounds for regret reduction versus zero and random action and correlation versus a constant predictor. Inspect it before proceeding. A low prediction loss alone is insufficient.

## Phase 3: memory and privileged diagnostic

```bash
sbatch --array=1-3 scripts/train_progress_memory.sbatch
# Wait for all three jobs, then:
bash scripts/sim_python.sh scripts/evaluate_progress_predictors.py --phase memory --output "$REORIENTATION_PROGRESS_RUN/evaluation-memory"
.venv/bin/python scripts/summarize_progress_ranking.py --phase memory
.venv/bin/python scripts/validate_progress_actor.py
```

An additional 24 heads use frozen action-k1 features: force-only GRU, current force with previous-command GRU, full force/command GRU, and a separately marked current-joint-state diagnostic, each with two objectives and three seeds. Same optimizer/targets/candidates/core. The proprioceptive diagnostic is never deployed as a tactile-only controller. GRU hidden state resets between episodes and online inference is checked against complete-prefix inference. The relative-Y linear readout is an auxiliary reset-relative diagnostic, not an absolute 3D orientation estimator.

## Phase 4: matched physical control and corrected oracles

```bash
sbatch --array=1-3 scripts/progress_control.sbatch
sbatch --array=1-3 scripts/progress_control_extra.sbatch
bash scripts/sim_python.sh scripts/evaluate_progress_oracles.py --output "$REORIENTATION_PROGRESS_RUN/oracles"
# Wait for both control arrays, then:
.venv/bin/python scripts/summarize_progress_control.py
```

All ordinary methods receive the same explicit +15° reset-relative goal, use six held-out grasps with valid goal references, 50 matched episodes per model, and exactly 50 executed physical actions per episode. Seeds 1/2/3 identify learned models, not 150 independent grasps. CEM uses 64 candidates, three iterations and eight elites. Macro horizons 1/3/5 optimize a constant command; every executed step still supplies real tactile feedback to the GRU. A horizon-3 run ends with two horizon-1 decisions to respect the budget. Horizon comparisons combine forecast horizon and action persistence; they are not pure planning-depth interventions.

Risk weights are zero and five degrees, using the same existing frozen action-k1 retention model for every representation. Therefore risk-enabled MAE/raw/random methods also have a common JEPA-derived auxiliary risk signal; the no-risk runs isolate the progress backbone. Physical drops are measured from displacement at every executed step. Success requires ≤5° final error and no physical drop during the full episode. No privileged pose, contact flags or joint state enters the ordinary policy or its stopping criterion. These quantities are scorer-only.

The oracle script uses simulator lookahead with corrected causal history. Actual physical angular progress, actual future tactile embeddings and predicted future embeddings are separate diagnostics. Oracle lookahead costs additional virtual simulator queries, excluded from ordinary 50-action control. The measured-future objective uses hard measured contact whereas the predicted-future objective uses soft predicted contact; their difference is not an embedding-only causal comparison. Full-state trajectory archives support independent recomputation for ordinary controls; oracle logs do not contain that full independent archive.

## Phase 5: behavior cloning and corrective data

```bash
bash scripts/sim_python.sh scripts/collect_progress_bc_references.py --output "$REORIENTATION_PROGRESS_RUN/bc-data"
.venv/bin/python scripts/validate_progress_bc_data.py
sbatch --array=1-3 scripts/train_progress_bc.sbatch
# Wait, then:
bash scripts/sim_python.sh scripts/evaluate_progress_bc.py --output "$REORIENTATION_PROGRESS_RUN/bc-control" --episodes 50
```

The old reference archive contains final histories and validated constant commands rather than full action-labelled episodes. This collector replays only training-grasp reference commands, accepts physically successful 25-step trajectories, and records tactile history before each action. The run yielded 19 unique trajectories (475 labels). BC inputs are frozen tactile features plus goal only. Budget: 2,000 AdamW updates, 3e-4, batch 128, same initialized two-layer 128-wide core, fixed final checkpoint. Compare action-k1, MAE and raw at 4/8/19 whole demonstrations. The initial fixed-subset pilot remains reported.

After observing subset sensitivity, use the following explicitly exploratory checks rather than selecting the most favorable subset. The small subsets are nested within each seed and shared by all backbones. The constant-action policy uses the exact same demonstration subsets.

```bash
sbatch --array=1-3 scripts/train_progress_bc_subsets.sbatch
# Wait, then:
bash scripts/sim_python.sh scripts/evaluate_progress_bc.py --subset-replicates --output "$REORIENTATION_PROGRESS_RUN/bc-subset-control" --episodes 50
bash scripts/sim_python.sh scripts/evaluate_progress_bc_constant.py --output "$REORIENTATION_PROGRESS_RUN/bc-constant-control" --episodes 50
```

For optional corrective data, the fixed seed-1 full-pool JEPA student visits only training grasps. A 32-candidate physical one-step angular teacher labels steps 5/10/15/20; it does not intervene in the student trajectory. Continuation is preferred within the training-derived physical replay-noise tolerance. These are local oracle labels, not certified successful trajectories or test demonstrations. The run yielded 76 states and 18 changed actions.

```bash
bash scripts/sim_python.sh scripts/collect_progress_corrections.py --output "$REORIENTATION_PROGRESS_RUN/bc-corrections"
sbatch --array=1-3 scripts/train_progress_bc_corrected.sbatch
# Wait, then:
bash scripts/sim_python.sh scripts/evaluate_progress_bc.py --corrected --output "$REORIENTATION_PROGRESS_RUN/bc-corrected-control" --episodes 50
.venv/bin/python scripts/summarize_progress_bc.py
```

Corrected policies train on the same 475 original plus 76 corrective labels for all backbones, with a half-reference/half-corrective batch at the unchanged update budget. Small-demo data efficiency aggregates subset and optimization variability; the fixed full pool has no subset randomness. BC versus progress control is not a matched label/grasp-budget comparison (19 versus 46 training grasps).

## Final validation and reporting

```bash
.venv/bin/python scripts/validate_progress_core.py
.venv/bin/python scripts/validate_progress_models.py
.venv/bin/python scripts/validate_progress_actor.py
.venv/bin/python scripts/validate_progress_bc_data.py
.venv/bin/python scripts/summarize_progress_experiment.py
.venv/bin/python scripts/audit_progress_experiment.py
```

The final audit verifies protected hashes, all 114 learned heads and their budgets, core initializations, frozen source identity, candidate identity, training-only BC/correction IDs, disjoint splits and 9,150 saved ordinary trajectories. It independently recomputes final geodesic error, every-step displacement/drop, endpoint success, action limits, exact 50-step budget and macro action holds. Ninety privileged oracle episodes are reported separately. Outputs include `report.md`, `report.json`, CSV tables, PNG/PDF figures, `final-audit.json`, `source-manifest.json` and `workflow.json`.

Bootstrap intervals resample matched training seeds and independent grasp clusters; repeated episodes and goal/horizon labels are not treated as independent grasps. Only six independent closed-loop test grasps are available, so uncertainty is substantial. Reporting scripts write the standard documentation report/figure paths even when a different run root is selected; archive those docs before comparing another reproduction. Model/data collectors refuse to overwrite their experiment output folders.
