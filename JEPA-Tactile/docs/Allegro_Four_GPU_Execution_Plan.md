# Allegro tactile reorientation — mandatory four-GPU execution specification

**Audience:** Codex with access to the existing research repository and Nexus Slurm cluster  
**Basis:** December 2, 2026, 02:24 EST four-workstream results snapshot and the subsequent experimental analysis  
**Deliverable:** Implement, submit, execute, evaluate, and publish four independent workstreams A–D. Each workstream uses exactly one GPU and executes every required stage serially within that allocation.

## 0. Non-negotiable instructions

Do not produce another plan in lieu of executing the experiments. Implement the code, run engineering tests, submit actual Slurm jobs, inspect their results, and publish the measured outcomes. The previous campaign reported that A, B and C finished their submitted inventories, but omitted several of the most important requested stages. This campaign must prevent that failure.

- Submit four separately named, single-GPU logical jobs: `allegro-A-info`, `allegro-B-ppo`, `allegro-C-jepa`, and `allegro-D-geometry`. Prefer one RTX A4000 per job. If unavailable, request one RTX 2080 Ti per job. Never request both models or more than one GPU for a stream. Verify the actual resource syntax, allocation, and GPU model on Nexus; do not guess the GRES or feature names.
- Run every stage and every required arm listed in the canonical inventory in §9. No hidden stage-list reduction, `--smoke-only` production run, or silent replacement of a learning experiment by an accounting check. A completed smoke is an engineering prerequisite, not a performance result.
- The budgets specified below are mandatory initial budgets unless a genuine correctness, safety-of-compute, or resource failure prevents a valid experiment. Run the mandatory floor of each adaptive stage even if preliminary performance is poor, where its inputs remain valid. Larger extensions are conditional and must have a documented decision and measurements. Do not waste resources on an invalid checkpoint or corrupt observations. Repair failures and rerun the affected stage; a blocked stage remains outstanding, not complete.
- Jobs may run concurrently with one another, but stages within each job must run serially. Do not launch subprocesses that acquire extra GPUs. Keep data preparation and evaluation inside the same allocation. Cross-workstream artifacts are optional enhancements, not dependencies that prevent another job from running its mandatory baseline stages.
- If scheduler wall time is insufficient, checkpoint and requeue the same logical workstream using supported cluster mechanisms. If requeue is unavailable, submit a documented single-GPU continuation for the same stream after its previous allocation ends. Never have two active GPU allocations for one stream. Do not pretend a single 22-hour allocation can guarantee every stage regardless of measured throughput. Report physical Slurm IDs, restart counts, elapsed time, and outstanding stages. Preserve the inventory across resumes.
- Do not modify or overwrite archived qualified checkpoints, previous evaluation banks, or earlier reports. Create new output roots. Resolve paths and checkpoint hashes from repository manifests; do not fabricate file names, results, scheduler IDs, or GPU availability.
- No multi-billion-decision speculative sweeps. The purpose is to identify the limiting information, diagnose motor regression, establish a controlled JEPA comparison, and qualify the target motor teacher.

## 1. Starting evidence and research contract

### 1.1 Known results (do not confuse with new evaluations)

| Reference | Measured result in earlier reports |
|---|---|
| Archived privileged precision PPO | 513/528 terminal at 600 decisions; stock retention definition; worst sampled angle 87.5% |
| Archived R87, latest matched A original | 434/512 terminal, 499 strict, 16 drops with oracle orientation |
| Latest B checkpoint bank | original 116/128 terminal; update 382: 88/128; update 763: 11/128 |
| Earlier B audit, different bank | original 101/128; update 382: 95/128; update 763: 11/128; update 1526: 0/128 |
| R87 clean PPO continuation | 2048 lanes × 16 decisions; 1526 updates; 50,003,968 decisions; final 0/512 |
| Strict touch offline fits | 4 treatments × 3 downstream seeds × 384 locked trials; 0/4608 terminal with touch |
| Acted seed 0 online | 0/384 terminal, 1 strict, 34 drops (350 retained), vs 341 drops before adaptation |
| Masked seed 0 online | 0/384 terminal, 1 strict, 68 drops (316 retained), vs 233 drops before adaptation |
| Latest shared online fit | 1,572,864 expert queries, 303,953 teacher-executed, 1,268,911 learner-executed |
| Initialization | original readiness 241/512; fixed 244/512; settle 3, ramp 7, latch 8, probe 8; oracle takeover afterward |
| Reset information audit | first force median 2 decisions/3.6°; two distinct force directions median 8 decisions/37.3°; not proof of observability |
| Frozen R87 size screen, oracle | stock 219/256 terminal; 62 mm 195; 52 mm 50; volume-matched cube 5; target cuboid 9 |
| Target teacher at snapshot | 25M and 50M training complete, evaluations failed during setup; 100M segment running at 70,713,344 cumulative decisions; later progress unknown |
| Target curriculum discrepancy | manifest 5°/30 decisions vs runtime 0.200 rad (11.46°)/3 decisions |

Consult `runs/four-workstreams/{A,B,C,D}/summary.json`, `runs/four-workstreams/jobs.json`, `runs/four-workstreams/combined.md`, `scripts/four_workstreams/README.md`, `scripts/relative_touch/{evaluate,fit,online,policy,motor_audit,reset_information}.py`, `runs/relative-touch-so3/`, `runs/tactile-literature-followup/`, and the archived precision-PPO and R87 manifests. These are report-referenced paths, not independently verified in this specification. Discover actual locations if moved. Check the *live* status of the existing target job 8686275 before using its outputs. Never cancel or duplicate an active allocation without checking ownership, status, and output integrity.

### 1.2 Task and observation contract

- Stock simulated Allegro, fixed wrist, stock nominal 72 mm cube unless the stage explicitly changes geometry. Physics 120 Hz, control 30 Hz, decimation 4, 16 absolute physical joint targets, original verified action mapping. Final evaluation: 600 decisions/20 seconds, stock termination plus maximum excursion limit 0.10 m as defined in the current evaluator. Keep stock-only retention separately if reproducing historical results.
- Strict deployed actor inputs: link-local F6 tactile features, last actually issued command (including previous-action reset convention), requested world-frame rotation relative to task reset, elapsed time. Its own causally maintained hidden state is allowed. **No measured joints, true object pose/velocity, true goal error, ground-truth dwell, success flags, or object-frame privileged contact features.** All four strict representation treatments use the same contract. Measured joints and/or true relative orientation may be exposed only in named oracle diagnostics A3 and D, never counted as strict results.
- Low-level actuator simulation may use internal joint feedback to execute the physical command; it must not expose that feedback to the strict actor. Audit sensor coordinate transforms and contact-buffer timing. F6 is an idealized simulation tactile interface; do not claim hardware feasibility without a separate sensor model.
- Let D_t = R_t R_0^T and G = requested world-frame rotation. The target in world coordinates is R_goal = G R_0. For archived R87 convention (verify actual code), the relative error is R_t R_goal^T = D_t G^T. Goal is an endpoint, not a prescribed physical trajectory. Use sign-invariant quaternion or rotation-matrix features and full SO(3) geodesic error. ±180° about the same axis represents one endpoint.
- Ground truth is allowed as labels, rewards, critic input, teacher input, and evaluator input. It must never leak through observation normalization, goal generation, task metadata, reset routines, hidden-state anchors, or tactile transforms. Run output-invariance tests by perturbing privileged fields while holding all permitted inputs fixed.
- Do not reproduce a discrete 24-orientation task. For the main stock and target learning experiments retain broad arbitrary SO(3), including exact random-axis half-turns. Workstream C intentionally holds out commanded axes and magnitudes for its representation study; never confuse those exclusions with excluding actual physical motion or pretraining exposure.

### 1.3 Common scoring and data publication

Every physical evaluation must store one record per initiated episode, including reset ID, goal quaternion, axis, angle, geometry, seed, model/normalizer hash, observation contract, actions, true relative rotation trajectory (evaluation only), minimum and final goal error, drop reason, maximum excursion, contact counts and timing. For early physical failure, terminal success is false; do not exclude drops or count timeouts as drops. Keep last valid state error and a separate failure mask rather than inventing a post-drop physical trajectory.

- Terminal success: retained and full orientation error ≤ threshold at deadline; strict reach: three consecutive valid decisions within threshold; also report longest dwell and 30-decision/1-second dwell. A later drop invalidates terminal success, but record whether strict reach occurred before it. Report thresholds 5°, 7.5°, 10°, 15°, 20°, 30°, 45°, 90° and, for target training, 0.200 rad.
- Report min/final errors, cumulative geodesic path length sum_t d(D_t,D_{t-1}), net displacement d(D_T,I), peak displacement, signed axis-projected increments (diagnostic only, not an endpoint metric), off-axis increments, time to first acquisition, angular speed near goal, joint-target variation, contact persistence, and drop timing. For nonzero initial goal angle θ0, compute best and final progress `1 - θ/θ0`; separate exact zero and near-zero goals, use ≥5° for normalized progress summaries. Provide survivor-only error summaries alongside all-episode failure-inclusive threshold counts; do not compare active-frame averages without describing censoring.
- Use matched reset/goal banks and report paired differences where possible. Preserve physical reset seeds and model training seeds separately. For same-reset interventions, restore the simulator state, actuator target, contact history, observation history and hidden states consistently; verify replay parity rather than assume a partial state snapshot is sufficient.
- Development panels: 128 trials where frequent, 256 for screening, 512 for major controls. Existing C development bank seed 912631 (32 per cohort), locked bank seed 902631 (96 per cohort, 384 total). Reuse locked bank only for predeclared final comparisons; do not choose hyperparameters on it. The previously inspected locked results are historical/descriptive; create a fresh, hash-locked final bank for new confirmatory claims, with matching cohort definitions. Keep geometry and reset splits independent. Report seed-level estimates and paired reset intervals; three training seeds are not 1152 independent policy training replicates.
- Store per-episode arrays/Parquet or compressed tensor shards and summary JSON, not just aggregate percentages. Check shard counts and validate JSON serialization atomically. Explicitly label absent or failed evaluations as unmeasured, not zero.

## 2. Job orchestration and resource enforcement

Create a new root, e.g. `runs/four-workstreams-v2/`, with immutable `required-stages.json`, job registry, stage ledgers, and `combined.md`. Suggested code root `scripts/four_workstreams_v2/`; reuse validated existing code via adapters rather than rewrite the simulator. Names here are proposed new files.

### 2.1 Preflight

1. Inspect existing Slurm scripts, account, partition, GPU request syntax and actual availability using `sinfo`, `squeue`, `scontrol` and site documentation. Previous run used Nexus `tron`, one A4000, 4 CPUs, 28 GB RAM, 22 h, Isaac Sim 5.1.0 image. Treat these as historical, not a guaranteed current configuration. Verify the Apptainer invocation and bind mounts, shared scratch capacity, quota, checkpoint readability, and Python executable.
2. Hash R87, clean update-382/763 checkpoints, precision PPO 20k/20,001, the twelve offline C checkpoints, seed-0 adapted acted/masked checkpoints, encoder initializations, banks and target checkpoint manifests. Reproduce original deterministic outputs and matched physical baseline before trusting an adapter.
3. Benchmark 32, 256, 512 and (only where needed) 2048/8192 lanes for memory and speed on the actual allocated GPU. A4000 has 16 GB and 2080 Ti typically 11 GB; measure usable memory. For 2080 Ti use FP32 (no TF32/BF16 assumption); use smaller batches and documented accumulation. If changing environment count, keep exact decision totals, explain differences in rollout/GAE, and use the same configuration across compared arms. Do not change actual interaction accounting to compensate for optimizer accumulation.
4. Validate `torch.cuda.device_count()==1` inside the job/container with the Slurm visibility mapping preserved. No nested GPU job launches. For example, use the existing site-approved `srun apptainer exec --nv ...` pattern. Avoid nested `srun` if the allocation already owns a step and would deadlock. Keep at least enough wall time for checkpointing and evaluation; install scheduler preemption/time-limit signal handling as supported.

### 2.2 Stage runner contract

Implement `run_stream.py --stream {A,B,C,D} --resume --root ...` and `audit_inventory.py`. The runner loads the **same canonical inventory** used to generate the submission manifest; do not maintain a shorter hard-coded list. Expand all matrix arms and seeds into substage IDs before submission. Print the expanded inventory and total budgets in each job log. Run each stage in a fresh subprocess when necessary to free simulator GPU memory; retain one GPU allocation.

Example launcher shape (placeholders must be resolved from existing infrastructure):

```bash
#!/usr/bin/env bash
set -euo pipefail
# SBATCH directives generated using verified site resource syntax:
# one GPU, existing account/partition, suitable CPU/RAM/time, preemption signal
STREAM="${1:?A, B, C or D}"
ROOT="${2:?absolute shared run root}"
# Existing site-specific container invocation goes here; pass STREAM and ROOT.
# python scripts/four_workstreams_v2/run_stream.py --stream "$STREAM" --root "$ROOT" --resume
```

The stage runner must checkpoint after every milestone, atomically update a ledger, and stop gracefully before wall-time exhaustion. Stages are idempotent: if an output exists, verify schema, model hash, expected trial/step counts and successful completion before skipping. Use separate log directories from evaluation output directories (the previous 25M evaluation failed because a coordinator log made its output directory nonempty).

Required ledger fields: `stage_id`, `arm`, `seed`, `required`, `planned_budget`, `actual_budget`, `unit`, `state`, `start/end`, `slurm_job_id`, `gpu`, `config_hash`, `input_hashes`, `output_paths`, `expected/published_shards`, `exit_code`, `blocker`, `next_action`. States: `pending`, `running`, `engineering_validated`, `training_only`, `evaluated`, `failed_retryable`, `blocked`, `conditional_not_triggered`. A required experiment is complete only when required fitting and physical/held-out scoring exist and pass integrity checks. An accounting smoke cannot be labeled evaluated. A conditional branch not triggered must have its predeclared predicate and measured values in the ledger; a missing required arm fails the audit. Retry engineering failures with actual fixes; if still blocked, publish why and retain the stage for resubmission. Continue independent stages instead of aborting the entire stream.

### 2.3 Budgeting and submission

Generate four launch scripts, submit four one-GPU jobs after preflight, and record their actual IDs. Use A4000 first, 2080 Ti fallback only when site availability/resource constraints warrant it. Do not submit a duplicate D training job while the existing target teacher is active: either adopt its allocation if it can validly run the remaining D stages, or wait for its checkpoint completion and run D on a new single GPU, recording the old job as an inherited artifact. A/B/C must not wait for D. Requeue/continue when necessary rather than truncate required stages; no concurrent extra GPU per stream. Budget values below count policy decisions, expert queries, or optimizer updates explicitly, not aggregate physics substeps (each decision has four physics steps).

## 3. GPU A — Information and goal-directed control

**Question:** Are the adapted strict-touch students holding, moving without regard to goals, or approaching goals imprecisely? Is missing joint state, missing relative object orientation, or their interaction responsible? Can a truly stable initial grasp make the hidden state easier to infer?

### A1. Recover motion and goal-progress curves

Load the adapted seed-0 acted and masked checkpoints from `runs/four-workstreams/C/online/seed-0/complete.json` and their corresponding offline ancestors. Include archived R87 as an oracle reference. Verify all hashes and deterministic replay. For each of the five models retrieve complete trajectory records if they exist, otherwise rerun the historical 384-trial locked bank (96 per cohort). Never substitute training rollout statistics for autonomous evaluation.

Implement a trajectory analyzer that computes every metric in §1.3. In particular, do not infer absence of movement from zero success. Report distributions of net displacement and cumulative path length separately: a spinning object can finish near its initial orientation. Compute minimum error and progress over all episodes, terminal error for retained episodes, and joint outcomes for all trials. Group by initial magnitude [0], (0,30], (30,60], (60,90], (90,120], (120,150], (150,180), and exact 180°, as well as axis/cohort. Add a zero-goal holding panel of 128 matched development resets if the historical bank lacks holding tasks. Compare initial 30 decisions, middle phase and last 30 decisions. Plot error-versus-time with numbers still at risk, and cumulative fraction reaching each tolerance. Save time-series/episode arrays, not just charts.

Classify behavior descriptively using predeclared diagnostics: stationary-like if net and maximum displacement <10° and cumulative path <30°; moving but non-goal-directed if substantial movement and final progress ≤0; approaching if best progress ≥0.5 on goals ≥30°; terminal stabilization failures if strict reach occurred but final error exceeds threshold or object drops. These labels may overlap where specified; do not force a causal explanation. Inspect 12 representative traces per model with the same target magnitude and show commanded actions, contacts and orientation; select cases on development data rather than cherry-pick successful runs.

**Required:** A1 for all five checkpoints, plus holding diagnostics, threshold and progress curves, and a short conclusion distinguishing acquisition and retention.

### A2. Same-reset, different-goal intervention

Generate 256 development physical reset IDs (separate from any final test bank). For each reset, run each adapted student, its offline ancestor and oracle R87 under 0°, ±45°, ±90°, and 180° about world Y, plus +90° about X and Z (8 conditions; 2,048 episodes/model). ±180° is one endpoint. Batch lanes on one GPU, reuse reset bank rather than independently sample each condition. Fix action sampling deterministic, reset recurrent state, restore previous command, actuator state, contact buffers, RNG state and physical state. Verify identical initial state hashes and repeat one goal twice to quantify simulator nondeterminism. If exact restoration is unavailable, regenerate deterministic resets and report measured matching rather than claim exact counterfactuals.

Compare first action differences, early (1–10 steps) commanded-target differences, and trajectory differences over 600 decisions. For a nonzero goal pair G_i/G_j compute endpoint separation d(D_i,D_j) relative to d(G_i,G_j), paired target-directed preference `d(D_i,G_j)-d(D_i,G_i)` and its symmetric counterpart, and the fraction of cases where correctly assigned goal errors are smaller than swapped assignments. Calculate signed-axis motion for ±Y commands as a supporting diagnostic, not a success criterion. Repeat the first 10 decisions on a common recorded permitted history with goal-only substitution to measure direct action sensitivity independently of divergence of physical state; the common-history test is offline, not a valid alternative rollout. Report confidence intervals by reset, not by individual frames. Retention alone must not count as goal sensitivity.

**Required:** complete physical goal intervention for all five models and common-history action test. Report whether the goal changes motor commands, actual movement, and endpoint orientation separately.

### A3. Factorial observation experiment

Do not simply zero fields of R87 and call this a reduced-information trained policy. Use four newly adapted recurrent students of the same capacity with a common latent width and identical motor-head treatment. To avoid confounding the strict interface with a frozen decoder, use an identical trainable latent adapter before the frozen R87 head in every primary arm, with a fixed-head/no-adapter reproduction as an additional control if compatible. Initialize from the same adapted seed-0 acted checkpoint, but keep the representation initialization identical across arms. Add zero-initialized optional-input projections and fixed masks, with no schema-specific parameter-count advantage. All arms receive F6, previous issued command, goal and time. The optional slots are:

| Arm | Measured joint position and velocity | True relative error rotation |
|---|---|---|
| O0 | yes | yes |
| O1 | no | yes |
| O2 | yes | no |
| O3 | no | no |

Use archived normalization and units for measured joints, sign-invariant 6D features for true error; optional slots must be constant zero *after* normalizing when disabled. No hidden-state targets may be computed from a different physical sequence. Replay the frozen R87 teacher in shadow on each exact learner-visited observation history using executed previous actions, not its hypothetical actions. Keep teacher recurrence per lane across rollouts and reset only on actual physical resets. Verify oracle convention `D_t G^T` with synthetic rotations and source policy.

1. Train each arm on the same existing permitted/privileged labeled episodes for 5,000 optimizer steps (AdamW 3e-4, clip 1, 24 contiguous decisions, up to 48 lanes, mask resets; use burn-in 24 when segment begins mid-episode). Use same teacher hidden-target/action loss implementation as the previously validated offline fit, log each component and action RMSE. If the archived corpus lacks joint or quaternion labels, collect a common 512-episode qualified R87 dataset with all diagnostic fields; do not manufacture missing labels.
2. Run shared online imitation with driver assigned uniformly across four arms at reset. Query teacher exactly once per physical decision and train all four on identical sequences and labels. First 5M shared queries mandatory (512×32×306 rounds = 5,013,504; count shared collection once and per-arm label exposure separately). Continue to 10M only if any arm has ≥5-point absolute improvement in development 20° terminal, ≥10-point improvement in 30° strict reach, or a clear positive progress trend from 2.5M to 5M without worse retention by >10 pp. Record selection; if all arms fail, do not skip the primary 5M comparison.
3. Use pure learner 50%, teacher prefix 35% (1–120 decisions), full teacher 15% for initial rounds, matching latest C. For additional extension use same prespecified schedule across arms; label teacher mixture separately. Preserve the common data distribution. Use online minibatch 128 lanes, 32 decisions, two current passes, one replay pass, depth 3, AdamW 3e-4, gradient clipping 1.0. Store exact teacher pre-action labels and actual executed action, never mix them. For each arm evaluate fully unassisted in its declared observation mode. Development at 0/0.5/1/2.5/5M and conditional 10M, using 128 then 512 matched mixed trials; fresh final four-cohort bank of 384 each. No oracle assists for O3.
4. For an interpretable control, also run original oracle R87 and input-removal sensitivity with its existing schema; distinguish this zero-shot ablation from O0–O3 adapted results. If adapted O0 cannot acquire goals under exact state, investigate teacher/history/head interface before attributing O1–O3 failure to information scarcity. Report O0–O3 effects and interaction, rather than assuming that either observation source alone is sufficient.

### A4. Genuine stable-grasp reset bank

The previous fixed-noise reset, nominal closure, ramp, latch and probe are NOT a stable-grasp test. Construct a new physical reset distribution from settled grasps, without claiming that it solves original randomized-reset control. Preserve original benchmark separately.

Generate 512 candidate seeds independently of the test bank. For each, generate a grasp by qualified privileged teacher or a known stable hold trajectory. Search a fixed bounded generation window (up to 120 decisions); select a stable window using simulator diagnostics: at least 3 distinct fingers or a verified stable alternative 2-finger support, valid object retention, orientation change <2° over last 15 decisions, low object angular speed (initial target 0.1 rad/s), and sustained contact. Use common-frame contact geometry only as a diagnostic (link-local directions must be transformed consistently using joint kinematics; do not expose those joints to deployed strict policies). Record candidate rejection rates; do not silently keep sampling until 512 successes and hide difficulty. If insufficient candidates, expand once with a new explicitly recorded seed pool and report the acceptance rate; the accepted-state benchmark is conditional on stable grasp.

Save full state (hand/object pose, velocities, actuator state, previous issued command, contact/sensor buffer and required simulator snapshot fields). Recreate the state with simulator APIs and rebuild contact observations by a controlled settling substep if needed. Measure rotation during restoration; invalidate state if restore drift >2° or contact history cannot be reproduced; never claim physical contact caches were restored if simulator does not support it. For each accepted grasp define task time zero only *after* preparation in the new contact-relative benchmark, initialize memory with permitted history only, and set D_0=I. No true pose supplied. Also run original reset-relative benchmark with initialization time counted within original 600 decisions; retain original R_0 and original goal throughout. Use a fixed, nominal command initialization with no privileged selection as third comparison; the privileged-prepared stable bank is explicitly a changed reset distribution, not deployable active initialization.

Evaluate 512 stock-reset trials and up to 512 valid pre-grasp trials per adapted acted/masked student and oracle R87 (same goal bank; physical start states intentionally differ). Log first force, two-contact and geometric readiness proxies, rotation at event and unconditional `ready AND retained AND rotation≤{1,2,5,10}°` proportions; no-readiness cases remain failures for this measure. Record orientation relative to original physical reset and separately contact-relative. Audit force frame and threshold implementation. Repeat first-action ambiguity group-mean RMSE from identical goal/observation groups (or a controlled nearest-history analysis for nonidentical observations; do not call that a theoretical irreducible bound).

Also implement an information-establishing diagnostic policy as a short follow-up: use a small learned sequence of ≤30 commands selected by offline supervised or black-box search on training resets for contact persistence, retention and minimum rotation, with fixed initial command and causal tactile stopping. Optimize on training-only seeds, evaluate 512 held-out stock resets. A fixed open-loop sequence and a tactile-triggered version are controls. Privileged pose only for optimizing score offline, never a deployed input. The objective may use `+1 retained +0.2 per contacting finger − rotation_rad/0.0873 − 1 drop` with normalization and explicit time cost; record realized outcomes rather than claim this surrogate guarantees observability. Run actual search/fitting and physical evaluation, even if readiness gate fails. Do not make A5 dependent on success of this initializer.

### A5. Relative hand-state and object-motion estimation

Use existing corrected spatial trajectories, A3 shared traces, and A4 original/pre-grasp traces. Split by complete physical reset and trajectory (80/10/10 train/dev/test); ensure no A4 held-out reset enters training. Maintain original-reset and contact-relative labels separately. Supervised labels: q, dq, D_t=R_t R_0^T, world increment ΔR_t=R_t R_{t-1}^T. Strict inputs are touch, previous issued command and elapsed time; omit goal in primary state estimator. Compare on identical split:

- Hand state baselines: last command mapped to radians; first-order actuator target tracking with time constant fitted on train; action-only recurrent model; touch+action recurrent model.
- Rotation baselines: D=I; predicted incremental rotation integrated recursively; direct persistent relative-state residual estimator; matched touch+joints estimator as a diagnostic only. No absolute pose required in relative-state primary.

Implement per-frame 256/256 ELU embedding, GRU 256, 128 ELU heads for 16 q, 16 dq, 3 rotation-vector increment, optional 32D recurrent belief. Predict `D_hat_t = Exp(delta_t) @ D_hat_prev`; normalize quaternion or use SO(3) matrix composition, robust near π; use stable differentiable chordal loss for rotation training if geodesic gradients unstable. Initialize D_hat_0=I on physical reset; initialize hand-state estimates from nominal training prior or permitted pre-grasp history, never current true q. Loss `Lq=mean(((qhat-q)/0.2 rad)^2)`, `Ldq=mean(((dqhat-dq)/1 rad/s)^2)`, `Lrot=mean(||Dhat-D||_F^2)`, `Linc=mean(||Exp(delta)-ΔR||_F^2)`; initial weights 1,0.1,1,0.25 (proposed, log gradient balance). Train on causal sequences of 32 decisions with 16 burn-in and actual reset masks; add a 64-decision/32-burn-in comparison for the strongest persistent touch model. Explicit required fits: action-only hand GRU; touch+action hand GRU; strict increment model; strict recursive model with per-step teacher forcing; strict recursive model with sequence-start anchors; strict persistent recursive model; joint-assisted persistent recursive control. Compare one-step teacher forcing, truth only at sequence start, and persistent predicted start from rollout/burn-in; no midsequence truth in the anchored recursive arm. Use AdamW 3e-4, 32 sequences/batch, clip 1, 10k optimizer updates per learned arm, evaluate at 1k/5k/10k, extend strongest persistent touch arm to 25k. Mandatory short training for every learned arm even if poor. Evaluate complete 600-step replay with no truth reinitialization; errors by contact count, speed, horizon, geometry and initialization; q RMSE rad and degrees, dq rad/s, full relative geodesic error, best/worst/percentile, identity slips, and uncertainty of differences. Do not report short anchored error as deployment performance.

Finally substitute estimated q and D into compatible adapted O0/R87 interface with appropriate units and no true placeholders. Run 384 trials each for true-q/estimated-D, estimated-q/true-D, both estimated and original oracle. If R87 requires additional privileged inputs, use validated A3 adapted O0 and label exact interface; never leave unavailable fields silently true. This separates perception from closed-loop control. No estimator-accuracy prerequisite for this diagnostic; fail honestly if estimates are poor.

**A output:** `A/summary.json`, contact/reset bank manifests, goal-swap tables, O0–O3 checkpoints and physical results, A5 models, trajectory/metric files and `A/conclusions.md`.

## 4. GPU B — Complete the motor regression investigation

**Question:** Which part of continued optimization destroys a proven oracle controller? The previous B job evaluated archived checkpoints and one native optimizer update but omitted the causal controls. Run all five stages below; none is a large tactile EcRL experiment.

### B1. Evaluate the native 20,001 checkpoint

Find `runs/four-workstreams/B/B-native-resume/training/complete.json`. Restore original precision PPO at update 20,000 and newly saved 20,001 with its actual 146-field interface (not legacy 124). Use original configuration and action mapping. Evaluate both on 512 matched fixed-goal trials/600 decisions and report original stock and stricter 10 cm definitions separately. Include mean deterministic action disagreement on 10k matched archived observations and compare normalizers, parameters, optimizer counters, LR, exploration std and task curriculum. If checkpoint missing, reproduce one native update from original, record new provenance. The one-step save check is not a performance evaluation.

### B2. Native continuation positive control

Resume archived precision PPO under exact original trainer (e.g. `scripts/precision_stock_ppo` and vendored RSL-RL; discover actual entry point). Restore actor, critic, optimizer, normalization, scheduler and original precision stage. Do not reset curriculum or change reward. Preserve 8192×16 if feasible on A4000; fallback memory sizing must be measured and labeled as a different batch configuration. Run to +250 updates (32,768,000 decisions at original batch). Save/evaluate +0,+1,+5,+10,+25,+50,+100,+150,+200,+250. Use 128 matched dev trials at each, 512 at +0,+1,+50,+250 and at significant drop. Keep complete logs including returns, exact reward component definitions (raw vs clipped action penalty), GAE/timeout bootstrapping, KL, clip fraction, entropy/std, actor/critic gradient norms, value fit and learning-rate changes. If performance degrades, still run the short valid continuation to characterize it unless numerical corruption occurs. Compare original native trainer to wrapper with no estimator/no noise, on same source checkpoint: run wrapper for +50 updates (mandatory) with as many identical hyperparameters as implementation supports. This controls trainer differences without presuming a bug.

### B3. Restart R87 update 382 and localize collapse

Find archived clean R87 update-382 and update-763 checkpoints, restore actor embedding, recurrent memory, motor head, critic, optimizer, action std, LR schedule, normalizer, counters as available. Original run 2048×16, actor LR 3e-5, initial std 0.03, 10 critic calibration updates. Do not re-run calibration or reset std when resuming a complete checkpoint; if optimizer unavailable explicitly label weights-only restart. Reset simulator and hidden state consistently when physical state cannot be restored. No claim of exact replay unless RNG, physical and recurrent state were restored. Run 400 additional PPO updates (13,107,200 decisions). Save at +0,+1,+5,+10,+25 and every 10–25 thereafter, including absolute update 763 equivalent. Evaluate 128 matched dev resets at each checkpoint; 512 at start, first collapse and end. Reevaluate archived 763 and compare against reproduced curve. Track first checkpoint crossing a 10/20/40 percentage-point drop from start, not merely final success.

Before B3 updates, perform frozen R87 wrapper parity under deterministic actions and stochastic std {0,0.01,0.03,0.05,0.1} in the actual policy coordinate, 256 episodes each; evaluate before and after critic-only calibration. Compare original normalized features and executed action tensors; freeze normalizer unless original configuration requires updates, then log change. Evaluate value fit on held-out complete-rollout returns, separately by successful/failed episodes. Critic-only calibration at 10,50,100 updates on a fixed source checkpoint (actor and actor normalizer hashes invariant). Audit rollout lengths, state/reset masks, padding, truncated BPTT, previous-command timing, valid log probability and transformed/clipped actions. Verify PPO ratio ~1 for *all* valid pre-update timesteps and correct advantage sign on a toy known-return problem; test terminal vs timeout bootstrap on hand-constructed transitions. Recurrent modules must be in a cuDNN-compatible training mode for backward. No detached encoder on trainable branches. Log action means/std and physical-target change distribution; measure policy KL on fixed histories across updates, and parameter drift per component.

### B4. Matched optimizer-isolation arms

Use update 382 as shared start (even if new bank performance already declined); same actual physical reset seed, environment count, rollout length, optimizer where compatible and LR. Run 400 updates per arm, or 13.1M decisions at 2048×16. For the control, reuse B3 only if config and budget identical. Freeze parameters with `requires_grad=False`, remove from optimizer groups, freeze affected normalization; assert byte hashes unchanged at checkpoint. Preserve optimizer state for trainable components when possible, document dropped state. Critic may train in all arms. Explicit mandatory arms:

| ID | Treatment |
|---|---|
| B4-base | B3 ordinary clean continuation |
| B4-std | Freeze exploration std at update-382 value; leave actor otherwise trainable |
| B4-enc | Freeze embedding and recurrent memory; train motor head only |
| B4-norm | Freeze actor observation normalizer; train remaining actor |
| B4-critic | Freeze whole actor, exploration and preprocessing; critic-only |
| B4-memory | Freeze motor head and embedding; recurrent memory trainable |

Use the same evaluation schedule (+0/+25/+50/+100/+200/+300/+400, 128 dev, 512 end). If B4-base is not exactly comparable, rerun it. Compare exploration variance, action disagreement, return/advantage traces, and actual terminal success. Also run component swaps at archived 382, 763 and final 1526 (embedding, memory, head singly, with correct normalization), 128 trials each; archived final swaps may be reused only if identical bank and hashes. Treat swaps as incompatibility tests, not causal proof of origin of collapse.

### B5. Policy-preserving continuation and residual adaptation

Start from **original qualified R87**, not failed 1526. Use clean oracle orientation during all B experiments; do not entangle perception with optimizer diagnosis. Implement:

- B5-unreg: ordinary continuation control, same start and budget.
- B5-ref: PPO + frozen reference physical-action regression on a fixed replay bank of original R87 histories. Sample equal number of valid reference timesteps per minibatch; replay correct recurrent state. `L_ref = mean((clip/map(a_mean)-a_ref_physical)^2)` in normalized executed-action coordinates (or a differentiable compatible mapping). Compare λ=0.1 and 1.0, report gradient scale relative to PPO. If original outputs clipped raw values, use differentiable bounded physical mapping with documented gradients or compatible raw KL control; do not calculate KL on deterministic values alone.
- B5-res: frozen R87 plus zero-initialized residual network (128/128 ELU, 16 outputs; input original permitted/oracle observation or detached R87 latent), `a=clip(a_R87 + β*tanh(u),-1,1)` in actual normalized executed target space. β=0.05 and 0.10 mandatory. Freeze full original weights, memory transition, normalizer. At deterministic zero residual verify exact target parity. Sample u from trainable Gaussian; store u and its log probability, PPO over u, not clipped final action. Fixed small initial std 0.03 in u-space; log actual physical variance. Critic uses privileged state; check that all teacher inputs are the clean diagnostic contract. Initialize critic on frozen reference trajectories with calibration based on measured return fit; same procedure across arms.

Use actor LR 3e-5, critic 3e-4 as starting settings from prior analysis (audit original actual values); use original reward and action semantics. Mandatory 1M decisions per arm (31×32768=1,015,808), then extend all valid arms to 3M (92×32768=3,014,656) to distinguish transient performance. Extend to 10M (306×32768=10,027,008) if clean retention and terminal performance stay within 5 pp of matched starting rate or improve versus unreg on dev. Compare 128 resets at 1/3/5M milestones as applicable and 512 at final. Proposed advancement floor: at least 95% of baseline terminal count on matched bank, with no >5pp drop increase; descriptive engineering gate, not statistical equivalence. Save reference behavior drift curves. Do not start a new 524M EcRL run. Conclude whether preservation is demonstrated and which control has evidence, not whether a particular bug is proven.

**B output:** optimizer-audit traces, checkpoints, fixed-bank parity tests, failure window, matched control comparisons and `B/conclusions.md`.

## 5. GPU C — Complete the controlled JEPA online comparison

**Question:** Does action-conditioned pretraining improve adaptation efficiency, goal progress, retention or final accuracy under identical strict-touch information and data? Is the frozen motor head preventing useful behavior? The latest one-seed online retention difference (350 vs 316 retained/384) is descriptive, not a proven JEPA advantage.

### C0. Mandatory engineering and dataset checks

Use `scripts/relative_touch/{fit,online,policy,evaluate}.py` and the actual previous C stage manifests. The offline numerical discrepancy was resolved by disabling TF32 and comparing recurrence over a matching prefix. Preserve those fixes. Test streamed/batched outputs for full recurrent prefixes including reset masks; check actual physical command parity and float64/FP32 reference on small batches. Use FP32 for recurrence parity, not relaxed tolerance without justification. Verify exact F6 feature schema and sign-invariant goal encoding, no measured joints in student. Hash encoder initializations and twelve 5000-update offline checkpoints. If valid reuse them, otherwise reproduce the corresponding fits with original AdamW 1e-3, max 48 lanes, 24-step sequence blocks, clip 1 and original sampling/loss weights. Dataset: archived 1243 train/80 dev/156 test trajectories after filtering (verify from manifests). Audit teacher hidden target generation from executed actions and actual physical observation history. Record pretraining data support separately from downstream goal exclusions; goal holdouts do not imply physical transition holdouts. Reject any train/dev/test physical-reset overlap. Preserve archived locked bank for historical comparison; use a new locked final bank for confirmatory claims.

### C1–C2. Four-arm shared online comparison, all three seeds

Run the complete experiment for downstream seeds 0,1,2 serially on C's one GPU. Do not reuse the two-arm seed-0 online result as the four-arm result. Each seed starts all four students from its corresponding offline checkpoint:

| Treatment | Initialization | Online trainability |
|---|---|---|
| acted | correctly action-conditioned JEPA | encoder and recurrent student trainable |
| shuffled | shuffled-action JEPA | same |
| masked | masked reconstruction | same |
| scratch | random-encoder-derived fitted student | same |

All arms retain the frozen qualified R87 motor head, same permitted inputs, latent width, recurrent architecture, loss weights, batch size, teacher labels, optimizer and interaction budget. No teacher pose or measured joints enter strict actor. On reset assign one driver uniformly among the four treatments; log driver-specific outcomes and number of episodes. Sample 50% pure learner, 35% teacher prefix uniform integer 1–120 decisions, 15% full teacher. Driver remains the same for entire physical episode. Use one frozen teacher shadow policy per environment, updating its recurrent state on the actual physical observations and previous executed command. At pre-action state query the teacher once, compute all students' state consistently, execute designated driver's action or teacher prefix, record executed and target actions separately, then step physics. Do not query a label after executing the action. Preserve physical and recurrent state across rounds; reset masks apply exactly at actual resets.

For each seed, 512 lanes × 32 decisions × 96 rounds = **1,572,864 shared expert queries**. If memory requires 256 lanes, run 192 rounds and keep all arms and actual query budget matched. Train each arm on identical trajectory slices with same sampling IDs, AdamW 3e-4, 128-lane minibatches, two current passes, one replay pass, replay depth 3, gradient clipping 1.0. Preserve actual sequence-start hidden state or reconstruct with causal burn-in; do not reset an arbitrary segment. Use original validated hidden-state and physical bounded-target loss coefficients; record them from manifests. Keep raw task rotation separate from teacher's current true relative error. If four recurrent models cannot fit simultaneously, keep frozen/idle optimizer and model states on CPU as needed, stream one arm at a time, preserve identical sample order and labels, and never change which physical driver generated data. Only one simulation collection per seed; four label exposures per query must be counted separately from unique physical queries.

Pseudocode:

```python
for seed in (0, 1, 2):
    students = load_four_offline_students(seed)
    for round in range(96):  # adjust if lane count changes
        # physical state and each recurrent state persist between rounds
        for t in range(32):
            obs = read_strict_observations()
            teacher_obs = read_teacher_training_observations()
            target, teacher_hidden = frozen_teacher_shadow(teacher_obs, executed_previous_action)
            outputs = infer_students_causally(students, obs)
            executed = select_driver_or_teacher(outputs, target, episode_mixture)
            storage.add(obs, target, teacher_hidden, executed, reset_masks, sequence_start_state)
            step_physics(executed)
            handle_physical_resets()
        common_batches = make_shared_contiguous_batches(storage, replay)
        for student in students:
            optimize_on_identical_batches(student, common_batches)
        save_if_milestone()
        evaluate_if_milestone_without_teacher()
```

C1 is seed 0; C2 is seeds 1 and 2, mandatory. Save actual counts per arm, physical resets, prefix lengths, learner/teacher-executed commands, number of unique expert labels and consumed predictions. Do not report collected teacher-assisted successes as autonomous performance. Validate independence of evaluation from training simulator state; if necessary evaluate in fresh simulator subprocess with saved checkpoints.

### C4. Learning curves (integrate into every training stage, not a post-hoc optional task)

At rounds 0,16,32,64,96 for 512 lanes (~0,0.262M,0.524M,1.049M,1.573M queries), evaluate each student on common 128-trial development panels. Save 384-trial fresh locked evaluation for all four arms × three seeds at the prespecified 96-round endpoint. No early selection using locked outcomes. Include a 128-trial holding panel and same-reset goal swaps on a fixed 64-reset subset (0,±90°,180° world Y), in addition to every progress/retention metric from §1.3. At endpoint evaluate with touch intact and zeroed; distinguish out-of-distribution input removal from matched no-touch training. Include command-only trained control in C3 below. Report all 5°,20°,30°,45° curves and area under *development* learning curves versus unique queries and consumed updates, with seed-level variability. Paired terminal/strict/retention contrasts by reset, but show separate training-seed estimates; do not pool three trained policies as if they were independent policy replicates. An improvement in retention with lower goal progress is a trade-off, not necessarily superior manipulation.

### C3. Motor-head treatment and matched no-touch control

The frozen head may be an information/interface bottleneck. Start from C1–C2 endpoint models and frozen common dataset of shared learner-visited trajectories. Run for all four encoder treatments and all three seeds on the same corresponding seed-specific dataset:

| ID | Treatment |
|---|---|
| H0 | Keep head frozen, ordinary continued fit |
| H1 | Residual latent adapter before frozen head, 2-layer 128 ELU, zero-init last layer, identity at initialization |
| H2 | Bounded physical joint-target residual, `a=clip(a_base+0.10*tanh(f(z)), -1,1)`, 128/128 ELU, zero-init last layer |

Also run on acted and masked for all three seeds: H3 final motor layer trainable; H4 entire motor head trainable (LR 1e-4 on head, 3e-4 on recurrent learner); H5 newly initialized same-capacity motor head. The H5 comparison starts from the same representation but fresh head; it tests compatibility rather than equal initialization. Train a command/time/goal-only recurrent control with same architecture and training budget, zero touch throughout training, for each seed; no arbitrary current joint state. For H2 test residual limits .05 and .20 additionally on seed 0; choose by development only. In every head arm the physical action mapping must match the actual source target; do not apply tanh twice to already bounded actions. Verify H1/H2 deterministic equivalence before training and frozen weights hashes.

Mandatory 5,000 supervised optimizer steps per head/control arm on matched replay, sequence length 32, 32–128 lanes according to memory, same sampling IDs, clip 1.0, AdamW 3e-4 except head-specific group. Use executed-action MSE and compare hidden-target supervision retained versus annealed for H4/H5 (the latter on seed 0 only as a named ablation; shared reference H0 retains original loss). Evaluate at 0/1k/2.5k/5k on dev 128, then 384 physical trials on a separate prespecified held-out bank. Compare all primary head treatments at matched data and optimizer steps. For newly initialized head use equivalent update count and report extra initialization training explicitly. No PPO here; B's unresolved optimizer regression must not block C. If H0 performs poorly, still execute H1/H2/H3/H4/H5. A negative frozen-head result does not justify skipping the alternative interface tests.

### C5. Independent collection and conditional extension

Every treatment must receive a mandatory independent DAgger pilot (seed 0, 1.57M expert queries **per arm**, not shared), using common H0 and the C1 endpoint checkpoint before C3 head adaptation. To separate representation from head selection, do not use different head treatments in this primary comparison. If H1/H2 clearly improves goal progress, add a separate best-head independent pilot for the qualifying treatment and a matched baseline, recording the dev-only head selection and the added interactions. Use the same mixture schedule and per-arm budgets; student executes its own actions on its own episodes. Evaluate every ~0.25–1M, no teacher intervention in evaluation. This mandatory pilot establishes actual policy-induced data distributions even if all treatments have zero 5° success.

Select extensions based on dev improvement, not test performance. Advance to cumulative 3M and 5M per selected independent arm if at least one of the following is observed across two adjacent milestones: +5 pp 20° terminal, +10 pp 30° strict reach, or median best progress improvement ≥0.10 on goals ≥30° with retention ≥70% and no increase in drop rate >10 pp. If only retention improves, extend once to 3M as a retention-only mechanism test, not a terminal-generalization claim. Extend to 10M only if goal progress improves beyond the 3M/5M milestone. At every selected extension retain a matched scratch or masked comparison at same query budget. If no arm improves, record `conditional_not_triggered` with exact dev values for 3–10M extension, not for the mandatory independent pilot. Report teacher/learner counts and total physical interaction cost; a shared dataset and independent datasets answer different questions.

### C6. Low-label study, all five fractions

Run 1%,5%,10%,25%,100% labeled trajectories for acted/shuffled/masked/scratch × seeds 0,1,2 (60 required fits). Use nested deterministic trajectory subsets of the downstream training partition (e.g. ceil of 1243×fraction; record exact counts/valid frames). Keep unlabeled pretraining support constant and separate; audit target/axis exposure. Use existing encoder pretraining initializations, same fresh recurrent learner initialization and common frozen head, not an already supervised 100%-label checkpoint. Train 5,000 optimizer steps each using same architecture and sequence sampler, equivalent downstream compute; 100% existing offline fit may be reused only if all details match. Log repeated consumption of small label subsets, number of distinct trajectories and labels, and report separate matched unique-data versus matched optimizer-time interpretation. Development and offline test banks are unchanged and excluded from subset selection. Evaluate action RMSE, hidden alignment, hand-state and relative-motion diagnostic probes (same head fitting budgets), local and long-horizon tracking, and autonomous 128-trial development panels at every tier. Use fresh 384-trial final panel per treatment/seed/tier (or preregister a smaller 128-trial held-out panel with exact same bank for all 60 if runtime is constrained; never omit closed-loop evaluation). No label access from dev or locked test. Plot sample-efficiency curves; zero terminal success does not invalidate an offline label-efficiency measurement, but prohibits a terminal-control advantage claim. Low-label tiers must run even if the 100% arms fail to achieve precise rotation.

**C output:** four-arm, three-seed online curves; actual query accounting; head ablation; independent pilot and extension ledger; 60 label-tier fits plus scores; `C/conclusions.md` distinguishing goal generalization, motion support, retention and precision.

## 6. GPU D — Qualify target motor competence

**Question:** Can the existing native privileged PPO recipe produce a competent teacher for the 45×35×55 mm cuboid? Which effects are size, shape, reset or dynamics? Do not draw tactile/JEPA conclusions from a failed oracle motor reference.

### D1. Recover 25M and 50M milestone evaluations

Check live job 8686275, existing checkpoint integrity, stage ledger and logs before launch. Report actual current status rather than assume snapshot is current. Locate target-specific 25,001,984 and 50,003,968 decision checkpoints from `runs/four-workstreams/D/`. First failure was evaluation directory nonempty because coordinator log was inside; create unique empty evaluation subdirs and logs elsewhere. Second failure was 124-field legacy actor request for 146-field precision model; load actual 146-field precision schema, architecture, normalizer, action path, task metadata and runtime config. Unit test observation dimension, quaternion convention and deterministic checkpoint outputs on recorded observations. Verify physical target geometry and fixed wrist. Do not change trained weights to satisfy evaluator. Run 512 trials each, 128 per cohort (in-band, held-out axis, random-axis exact half-turn, Haar), 600 decisions, fixed goal, 10 cm and stock retention metrics. Use common reset/goal bank for all D teacher checkpoints; store actual geometry state and reset hash. Score multi-tolerance and dwell curves. If a checkpoint is corrupt or absent, report it; rerun the corresponding training segment if necessary, not a zero-result placeholder.

### D2. Resolve curriculum discrepancy before additional training

Inspect manifest and effective runtime configuration of the existing target run. The previous log printed 0.200 rad and 3 decisions despite manifest 0.0873 rad and 30 decisions. Identify exact assignment/override site and whether curriculum is indexed by cumulative updates, segment-local updates, restored checkpoint counter, or environment steps. Log both initial and effective every update. Write unit tests for curriculum transitions, resume after segment boundaries, and observation metadata (training tolerance/dwell must match actual reward). Preserve historical checkpoints as trained; do not retroactively label them 5°/30.

For new target training use an explicit proposed curriculum: 0.200 rad/3 decisions initially only if needed; 10°/10, 7.5°/15, 5°/30. Use oracle development panel with current tolerance and full arbitrary targets. Advance stage if at least 80% terminal at current tolerance, 90% strict reach and ≥70% terminal on exact half-turn development cohort in two independent dev banks. If the original target training already uses a different intentional schedule, keep it for D3 historical comparison, log it, and apply the explicit schedule only in D6/progressive D4. No angular magnitude restriction. Verify reward uses true goal state for supervised/oracle training. Fix goal-specific dwell at scheduled/resampled boundaries; for diagnostic oracle teacher, success-triggered successive goals are permitted but final evaluation is fixed. Do not conflate task horizon 10s training with 20s physical diagnostic.

### D3. Evaluate 100M/250M/500M and complete missing target training

If completed checkpoints exist, reuse after hash validation; if old job still running, avoid duplicating it. Otherwise continue from most recent valid target checkpoint with native precision PPO, preserve optimizer and counters. Original target segment used seed2501, 2048×16=32768 decisions/update, 10-second episodes, nominal 50% fixed/50% successive, initial weights from stock and fresh optimizer on first segment. Restore exact actual settings, use corrected runtime-config logging. Budget milestones cumulative:

| Nominal | Ceiling updates at 32768/iteration | Actual decisions |
|---|---:|---:|
| 25M | 763 | 25,001,984 |
| 50M | 1526 | 50,003,968 |
| 100M | 3052 | 100,007,936 |
| 250M | 7630 | 250,019,840 |
| 500M | 15259 | 500,006,912 |

Use actual saved milestone counters if slightly different. Each milestone must be physically evaluated on the same 512-trial bank as D1; evaluate immediately at checkpoint or after remaining training in fresh subprocess. Save checkpoints at every milestone and 25M intervals so later audit can recover the curve. If the active run has already reached 500M, do not repeat it. For any training resumed after D2 correction, explicitly separate before/after reward/curriculum regimes; don't call them one unchanged training condition. Record per-update reward breakdown, effective tolerance, dwell, retention, true angular progress and GPU throughput. A valid checkpoint with zero success still counts as a completed negative result only after physical evaluation. D3 mandatory through 500M absent irreparable correctness failure; do not terminate solely because 25M/50M results are poor.

### D5. Matched mass, scale, geometry and reset controls (execute before selecting D4)

Reproduce six prior frozen R87 scale screens on common 256 resets if archived per-episode data/hash valid use it. Add intermediate 57 mm and 48 mm cubes (256 each) to localize observed 62→52 mm degradation. Actual target volume = 86,625 mm³; equal-volume cube side ~44.25 mm. Audit collision dimensions, mass, density, COM, inertia tensor, contact offsets, friction and actuator gains from actual simulator, not filename assumptions. Use a physically valid uniform-box inertia tensor for a controlled mass `m`: diagonal `m/12 * (b²+c², a²+c², a²+b²)` in object principal frame. Do not independently overwrite arbitrary moments to nonphysical values; verify positive-definite and triangle inequalities. Separate natural asset scaling from fixed mass and density assumptions.

Run 256 episodes/condition, increase to 512 for key comparisons (stock, volume-matched cube, target and matched-mass arms). All use frozen R87 with original true orientation and measured joint interface. Keep goal draws identical, record actual reset feasibility, penetration and contact geometry. Required new arms:

| ID | Geometry | Dynamics/reset treatment |
|---|---|---|
| M0 | 72 mm cube | original stock |
| M1 | 52 mm cube | natural asset properties |
| M2 | 52 mm cube | stock mass, recompute valid geometry-specific inertia |
| M3 | equal-volume cube | natural asset properties |
| M4 | equal-volume cube | stock mass, geometry-specific inertia |
| M5 | target cuboid | natural asset properties |
| M6 | target cuboid | stock mass, geometry-specific inertia |
| M7 | 72 mm cube | reduced mass equal to natural target mass, consistent inertia |
| M8 | volume-matched cube | same mass as target, geometry-specific inertia |
| M9 | target cuboid | same mass as M8; matched reset-generation algorithm |

Also run M0/M3/M5 with stable geometry-specific grasp reset (256 per condition) and original reset, recording candidate acceptance and explicitly labeling changed task distribution. For a symmetry diagnostic create a stock-scale object with a small tactile-detectable asymmetric feature only if collision/measurement APIs support a validated geometry; compare baseline vs feature on 256 qualified/retained teacher trajectories, verify mass and inertia, use actual contact feature not an unobservable color/ID. Use a frozen or supervised matched pose tracker on held-out trajectories to measure symmetry-aware vs full error and identity loss; this is not a new geometry-transfer success claim. If feature unsupported, execute a documented feasibility test and keep this diagnostic blocked rather than fabricate data. Do not provide geometric tags as strict actor inputs. Avoid treating differences in frozen policy evaluation as proof of achievable performance after retraining.

### D4. Scale-conditioned motor curriculum — mandatory pilot, conditional full extension

Run an actual progressive adaptation pilot even if direct target teacher succeeds, so the selected workstream includes the alternative. Use native PPO, original qualified stock checkpoint and original physical action mapping; initially train separate fixed-geometry checkpoints to avoid changing actor schema. Sequence 72→62→57→52→48→equal-volume cube→target cuboid. Use 5M decisions minimum on each of the six transitions (153 updates at 32768 = 5,013,504 each); evaluate 256 matched fixed-goal dev trials at each stage, with exact half-turn included. Continue from previous stage's checkpoint only if it remains physically valid and produces useful oracle acquisition; otherwise use best earlier qualified checkpoint and log fallback. A failed intermediate training result does not justify skipping all later geometry pilot stages. Record retention, acquisition at 30°/20°/10° and terminal at 5°. Use same goal distribution, explicit curriculum D2 and unchanged action semantics. Compare to direct target adaptation using additional equal-decision checkpoint or run matched direct budget pilot if no archived checkpoint exists. Account for inherited stock training and all intermediate interactions.

If D3 direct teacher has <80% terminal at 20° or <70% at 5° on development, or progressive pilot shows better acquisition than direct at matched budget, extend progressive sequence up to 25M per difficult geometry; advance on ≥80% current-tolerance terminal and ≥90% strict reach or after max budget with explicit failure label. Extend final target stage to 100M, then 250M only if learning curves improve. If direct teacher already meets proposed motor floor and progressive does not improve it, mark only the *extension* not triggered. Run a shape-conditioned multi-geometry pilot (mandatory 10M decisions) using known object dimensions, mass/inertia if necessary, and shape-conditioned resets; initialize extra input projection to zero so original stock outputs reproduce exactly. Sample geometry per reset if simulator supports it or use fixed lane geometry groups balanced by episode counts. Include stock, intermediate sizes and target in training, hold out a separately chosen shape for generalization evaluation (target is not held out in this teacher-training pilot). Use native privileged observation contract with explicit additional fields, correct actor/critic input schema and normalizer, report all per-shape scores. Conditional extend to 100M if learning improves. Do not confuse geometry-conditioned privileged control with deployable strict touch.

### D6. Target precision fine-tuning

Choose best valid target motor checkpoint using development (prioritize acquisition, retention, then 5° terminal) from D3/D4; do not choose on locked final bank. Continue native PPO with full privileged state; preserve actor, critic, normalizers, action distribution and optimizer where compatible. If checkpoint still coarse, implement explicit D2 progression with 10°/10, 7.5°/15, 5°/30. Mandatory initial 25M additional decisions total, evaluate at 5M/10M/25M, 256 dev per milestone; use stage advancement criteria from D2. If already at 5°/30, fine-tune at that setting and compare frozen checkpoint as control. If coarse acquisition is poor, spend initial budget at the valid current stage and record lack of progress; do not force 5° schedule without rationale. Extend up to 100M only if improving acquisition/terminal performance; keep actual tolerance/dwell trace and reward consistent. Preserve a frozen checkpoint control and stock competence reference. Final fresh locked 512 mixed/axis cohort trials, 256 exact half-turns, 512 Haar, and dense 72 world-Y ×16 panel if 5° terminal reaches ≥80% on dev. Proposed motor qualification: ≥80% pooled terminal at 5°, ≥90% strict reach, ≥70% 5° terminal exact arbitrary half-turn on locked cohorts. This is a research motor floor, not final 95%-each-angle goal. If not met, publish best measured teacher and unmet criteria. No tactile/JEPA target generalization claim until a valid motor reference exists. At final research qualification use fresh per-angle banks with sufficient independent resets and simultaneous uncertainty, not pooled success.

**D output:** repaired 25/50/100/250/500M evaluations, curriculum audit/tests, actual physics properties and matched controls, progressive and multi-geometry pilots, target precision checkpoints and motor qualification report.

## 7. Common implementation checks and failure recovery

Before any expensive stage, run smoke tests on the actual trainer: 32 lanes × 10 updates or a suitable small fit, forward/backward, finite loss/gradients, reset masks, data labels, saved model reload, deterministic physical evaluation. These tests do not replace any required production stage. Fail immediately on hidden privileged inputs or invalid rotations. Use tiny controlled reproductions for failures; preserve exact exception trace. Check SO(3) composition/sign invariance/half-turns, causal action alignment, sequence start vs per-step teacher forcing, normalization, gradient paths and physical drop vs timeout. For PPO verify old/new likelihood ratio at every valid replay timestep and hand-computed GAE cases. For imitation verify teacher shadow recurrent state follows executed history and not its own unexecuted outputs. For every freeze verify weights and preprocessing hashes. For reset restore verify actual action/state replay on both physical and hidden trajectories; the project previously found a tactile-history restoration bug. For numerical differences use FP32/FP64 baseline and report physical command tolerance; disable TF32 if needed. Avoid unnecessary CPU copies and keep actual memory measurements, especially on 2080 Ti. If OOM, reduce lanes or minibatches consistently across matched arms and adjust rounds/optimizer accumulation; do not silently skip arms.

## 8. Reporting and review

Write `combined.md` from published stage artifacts rather than manually asserting completion. Include:

1. Four job IDs, actual GPU model, elapsed GPU-hours, status, requeues, actual CPU/RAM and container version.
2. All required arms/stages and their planned vs actual budgets; number of physical decisions, substeps, unique expert queries, consumed labels and optimizer updates separately. Include inherited checkpoint provenance and offline pretraining cost when known.
3. A: goal responsiveness, measured-joint × oracle-orientation effects, stability/readiness joint outcomes and persistent estimated hand/rotation accuracy. State whether no-progress behavior is holding, wrong motion or failure to stabilize, with uncertainty.
4. B: native-vs-wrapper learning curves, failure window, freeze/regularization/residual controls and actual evidence for any suspected bug. No claim of causality from weight swapping alone.
5. C: four arms × three seeds, retention/progress/terminal curves, adapter/residual/head effects, independent DAgger and low-label tiers; no claim of JEPA endpoint advantage when terminal counts are zero.
6. D: actual curriculum, complete milestone scores, size/mass/reset effects, progressive training and precision result; distinguish failed evaluations from poor scores and current teacher status.
7. Each stage's exact artifacts, evaluation bank hashes, code/config changes, reproducible invocation and failure notes. Document fresh vs reused evaluation, selection on dev, and training-seed variability. Highlight unresolved limitations.

## 9. Canonical required inventory (must be expanded into machine-readable manifest)

The following table is the authoritative contract. Every listed required stage needs a ledger entry and evidence of execution. Expand all arms, seeds, tier levels and milestones at submission time, not after the job runs. Conditional extensions have mandatory pilot floors; do not omit the floor. The runtime orchestrator and completion checker must consume the same expanded file. Audit planned vs actual before releasing the allocation and again after collecting results.

| Stage | Required work | Minimum output/budget | Conditional extension |
|---|---|---|---|
| A1 | Five checkpoint trajectory analyses and hold panel | 384 each or verified archived traces; 128 hold | none |
| A2 | All five models, eight goal commands | 256 resets ×8/model | none |
| A3 | O0–O3 matched adapted factorial | 5k fit steps each; 5.013M shared queries; physical panels | 10M if progress criterion |
| A4 | Original/pre-grasp reset banks, nominal and active initialization | 512 candidate seeds and physical tests; active search and test | additional candidates if low acceptance |
| A5 | Hand state and relative rotation baseline/learned matrix + closed-loop substitutions | 10k updates/learned arm, full replay and physical diagnostics | strongest persistent arm 25k (required) |
| B1 | Native 20k/20,001 physical evaluation | 512 each | none |
| B2 | Native continuation and clean wrapper comparison | +250 native, +50 wrapper updates | none |
| B3 | Frozen/stochastic/critic tests and R87 382 restart | +400 updates with frequent physical scores | none |
| B4 | Six isolation arms and three component swap checkpoints | +400 per arm; 128/512 evaluations | none |
| B5 | Unregularized, reference λ=.1/1, residual β=.05/.1 | 1M then 3M per arm; physical evaluations | 10M per qualifying arm |
| C0 | Provenance, parity and twelve valid offline fits | 4×3 checkpoints | refit invalid/missing |
| C1 | Four shared online arms seed 0 | 1,572,864 shared queries | C5 |
| C2 | Four shared online arms seeds 1,2 | 1,572,864 shared queries per seed | C5 |
| C3 | H0/H1/H2 all 4×3, H3/H4/H5 acted/masked×3, residual bounds and no-touch control | 5k updates per arm and physical panels | none |
| C4 | All learning curves, locked and ablation tests | embedded milestones in C1/C2/C3/C5/C6 | none |
| C5 | Four independent H0 seed-0 pilots | 1.573M queries per arm | 3–10M only as specified; matched controls |
| C6 | 4 representations ×3 seeds ×5 label tiers | 60 fits ×5k updates and physical panels | none |
| D1 | Recover 25M/50M target physical scores | 512 each | rerun missing checkpoints |
| D2 | Effective curriculum audit and resume tests | executable tests and runtime trace | none |
| D3 | Target 100/250/500M training/evaluations | valid milestone checkpoints; 512 each | no duplicate prior training |
| D4 | Six progressive transitions and multi-geometry pilot | 5M/transition; 10M multi-geometry | 25M difficult stage, 100–250M target, 100M multi-geometry |
| D5 | M0–M9 and intermediate-size/reset/feature controls | 256–512 each; feasibility and tracking checks | none |
| D6 | Target precision continuation | 25M additional decisions; 512 final trials | up to 100M if progressing |

### Completion gate pseudocode

```python
required = expand_and_hash_canonical_inventory()
assert set(submitted_manifest.stage_ids) == set(required.stage_ids)
for stream in ('A','B','C','D'):
    for stage in required.for_stream(stream):
        result = ledger.get(stage.id)
        if stage.required:
            assert result is not None
            assert result.state == 'evaluated' or result.state == stage.expected_engineering_state
            assert validate_actual_budget_and_artifacts(stage, result)
        else:
            assert result.state == 'evaluated' or valid_measured_predicate(result)
# A failure of this check must produce an outstanding-stage list and nonzero
# completion status; resubmit/requeue affected stream, not mark it finished.
```

Do not run this assertion in a way that suppresses partial results: publish all valid measurements first, then explicitly flag remaining work. If a true blocker cannot be repaired, state what was attempted, exact error and remaining work; never mislabel it as a completed scientific test. All required experiments must be attempted and executed to their specified floor whenever feasible. Four single-GPU streams is a resource-concurrency constraint, not a promise that all planned workloads fit inside one physical allocation or that every algorithm succeeds.

## 10. Final directive to Codex

Implement and run the entire canonical inventory. Submit A, B, C and D as four independent single-GPU logical workstreams, prefer A4000 and fall back to 2080 Ti. Run every required stage sequentially inside its assigned GPU job. Where actual resource limits require a restart, resume exactly the unfinished stage using its stored configuration and counters. Do not reduce the submitted inventory or stop at smoke tests. Ensure all required physical evaluations are published and audited, including negative outcomes. Report real scheduler IDs and progress, not hypothetical launch commands. Preserve archived qualified motor policies and the strict information boundary. The ultimate task remains arbitrary-SO(3) tactile-only reorientation with 5° terminal precision and retention; these experiments are designed to isolate progress toward that objective, not to assume it is solved.
