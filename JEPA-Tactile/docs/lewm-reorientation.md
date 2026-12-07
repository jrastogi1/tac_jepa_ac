# In-hand reorientation with MPC and LeWM

## Status on November 20, 2026

The repaired LeWM reached **89/300 successes (29.7%)** in matched closed-loop validation, up from **4/300 (1.3%)** with the original LeWM. The simulator MPC teacher reached **274/300 (91.3%)** on the same grasp and angle grid. The repaired checkpoint succeeded on 35/40 trials at ±15° and 24/40 at ±30°. It succeeded on 0/60 at +150°, −150°, and 180°. Its five-command prediction error on recorded expert trajectories fell from 32.28° to 4.80°. Its five-command error from the opening state was still 13.45°. [Repaired training log](../runs/lewm-train-8493069/progress.jsonl) · [Original training log](../runs/lewm-train-8489968/progress.jsonl) · [Repaired replay diagnostics](../runs/lewm-train-8493069/offline-diagnostics.json)

The best repaired checkpoint is from round 16, after 9,600 minibatch updates. Training completed 22 rounds × 600 updates = 13,200 updates, with batch size 256 on one RTX A4000. It finished at 71/300 with 55 drops. The original run completed 30 × 1,500 = 45,000 updates at batch size 256. Its best round was 11 (16,500 updates), and its last round scored 2/300 with 46 drops. Each minibatch updates both the world model and the action proposal. Both runs finished offline with zero self-collected training episodes. A fresh simulator evaluation of the selected expert-only checkpoint scored 75/300. The later intervention-data pilot peaked at 87/300, also below the gate. All training and validation jobs reported here have finished. The final 5°-increment test sweep remains pending. [Selected checkpoint](../runs/lewm-train-8493069/best-lewm.pt) · [Repaired settings](../runs/lewm-train-8493069/settings.json) · [Original settings](../runs/lewm-train-8489968/settings.json)

## Success criterion and teacher

The task is to rotate a fixed-wrist Allegro hand's asymmetric cuboid about world Y. The trial lasts 50 control steps at 30 Hz, or 25 decisions at 15 Hz. Success requires at most 5° of final **full-quaternion** orientation error and no excursion of 0.10 m or more from the initial object center at any control step. The controller receives tracked pose, hand proprioception, contact forces and previous commands. All results below are from Isaac Sim. A target of +180° has the same final orientation as −180°. [Environment](../jepa_tactile/reorientation/env.py) · [Evaluator](../scripts/train_mpc_scaffold.py)

The teacher combines an actor proposal with online MPC in a separate physics simulator. The original four-goal benchmark reached 132/132, 33/33 each at ±15° and ±30°, in the broader A5000 search. Two 2080 Ti runs also reached 132/132. Two other configurations reached 131/132. The successful configuration expanded four synergies to 16 joint directions, replanned at 15 Hz, searched ten opening decisions, fitted local joint corrections and checked settling across physics replicas. These changes were evaluated together. The actor by itself later reached 126/132 on the original four goals and 0 successes at the evaluated angles of magnitude 90° and above. The paper used a different hardware task and protocol. [MPC development history, source paper and reproduction commands](mpc-scaffold-expert.md)

On the 11 additional angle targets from ±45° through 180°, the broader MPC achieved 320/363. It reached 33/33 in both directions at 90°, 21/33 at +150°, 29/33 at −150°, and 15/33 at 180° with nine drops. These tests used 11 grasps, three trials per angle and grasp. The original benchmark grasps were reused during earlier MPC development. The 300-trial LeWM validation below uses a separate set of ten grasps with two repeats per target. [Wider MPC sweep](mpc-scaffold-expert.md#y-axis-sweep-through-180)

## Matched simulator validation

Each cell counts successes out of 20 per target, from a single checkpoint per LeWM column. Checkpoint selection uses the lowest per-angle validation success rate and breaks ties with pooled success. The intervention pilot used the same selection rule. The same 300-case grid was evaluated repeatedly during fitting, so these are development results. The checkpoint hash, simulator settings and per-round results are retained. [MPC reference collection](../runs/lewm-expert-8489952/collection.json) · [Original LeWM log](../runs/lewm-train-8489968/progress.jsonl) · [Repaired LeWM log](../runs/lewm-train-8493069/progress.jsonl)

| Requested angle | MPC teacher | Original LeWM, round 11 | Repaired LeWM, round 16 | Intervention pilot, round 6 |
|---|---:|---:|---:|---:|
| +15° | 20 | 0 | 16 | 16 |
| −15° | 20 | 1 | 19 | 15 |
| +30° | 20 | 2 | 14 | 15 |
| −30° | 20 | 0 | 10 | 13 |
| +45° | 20 | 0 | 9 | 8 |
| −45° | 20 | 1 | 4 | 5 |
| +60° | 18 | 0 | 5 | 4 |
| −60° | 20 | 0 | 7 | 6 |
| +90° | 19 | 0 | 2 | 0 |
| −90° | 19 | 0 | 1 | 2 |
| +120° | 16 | 0 | 0 | 0 |
| −120° | 20 | 0 | 2 | 2 |
| +150° | 9 | 0 | 0 | 0 |
| −150° | 19 | 0 | 0 | 1 |
| 180° | 14 | 0 | 0 | 0 |
| **Total** | **274/300** | **4/300** | **89/300** | **87/300** |
| **Episodes with a drop** | **5** | **29** | **45** | **74** |

## Training data and experiments

| Job | Data and result |
|---|---|
| 8489951, 24 collection tasks | 3,840 MPC training episodes across 321 training grasps, 94,807 valid decisions, 3,422 successes and 111 drops. Each task recorded 160 episodes. Half of the episodes used exact target angles, and half used targets sampled uniformly from −180° to +180°. |
| 8489952 | Independent MPC reference, 300 episodes across 10 validation grasps, 7,438 valid decisions. Excluded from optimization and retrieval. |
| 8489953 and 8489967 | 12-episode collection and end-to-end smoke fit. Used to verify execution. |
| 8490185 and 8491016 | First seven-shard pilot used 1,120 expert episodes. A NumPy boolean prevented JSON reporting in the first attempt. The rerun completed 5,000 updates and reached 0/300. |
| 8489968 | Original full offline fit, 45,000 updates. |
| 8493069 | Pose-anchored repair using the same 3,840 expert episodes, 13,200 updates. |
| 8493045 | 12,288 additional simulator episodes on 317 training grasps, 264,352 valid decisions, 1,270 successes and 3,318 drops. After replaying an expert prefix, siblings applied different joint commands. These observations supply dynamics targets only. The expert count remains 3,840. |

The world model uses every valid transition, including transitions into a drop. A mask removes all subsequent transitions. The intervention loader checks the split, physics, control interval and training grasp IDs. Perturbed actions are excluded from the imitation loss. [Expert shard manifest](../runs/lewm-train-8489968/expert-manifest.json) · [Intervention collection metadata](../runs/lewm-interventions-8493045/collection.json) · [Intervention collector](../scripts/collect_lewm_interventions.py) · [Training code](../jepa_tactile/reorientation/lewm_training.py)

## Why the original model failed and what changed

| Finding | Repair used in job 8493069 |
|---|---|
| A detached readout reconstructed the measured starting pose with 33.25° mean error over valid decision starts. Pose errors supplied no gradients to the encoder. | Carry the measured quaternion and displacement directly in the state. Predict and compose local rotation and translation increments. Backpropagate task-scaled pose losses through five decisions, alongside latent prediction and SIGReg. |
| The old model trained for four decisions while the planner searched five. Uniform sampling gave most examples to the settled part of each episode. The first three expert commands moved the object by about 24°, 31° and 16° on average. | Match training to the five-decision horizon. Draw half of each minibatch from the first five valid decisions and the rest from all valid decisions. |
| The original proposal's mean absolute command error was 0.03806. Copying the previous command gave 0.03265. Original behavior cloning relabeled half of successful examples. | Condition the action proposal on the normalized measured observation, retain the requested goal on successes, and learn a residual around the previous command with a goal-dependent scale. Retained failures can supply hindsight goals. |
| The old planner used an initial search standard deviation of 0.25 even after reaching the goal. In training replay the 90th percentile of the expert's RMS command change was 0.023 within 5°, versus 0.505 above 90°. | Scale candidate perturbations with measured goal error. Include a hold, the learned proposal, the shifted previous plan and smaller local corrections. Score predicted angular drift and command changes and preserve a settled grasp using measured velocity. |

The command stored at each decision matches the previous-command slots in the next observation. The quaternion target and action timing audits found no label offset. The experiment changed representation, supervision, sampling and planning together, so 85 additional successes measure their combined effect. [Original frozen implementation](../runs/lewm-train-8489968/lewm.py) · [Repaired frozen implementation](../runs/lewm-train-8493069/lewm.py) · [Repaired training objective](../runs/lewm-train-8493069/lewm_training.py)

## What the repaired model learned

The replay diagnostic starts from a measured validation state, applies the recorded MPC commands to the learned dynamics and compares its forecast with the recorded endpoint. Means use 7,438 one-command transitions and 6,238 complete five-command windows. Pose persistence keeps the last measured orientation fixed. The first row of the repaired model is exact by construction. [Original measurements](../runs/lewm-train-8489968/offline-diagnostics.json) · [Repaired measurements](../runs/lewm-train-8493069/offline-diagnostics.json) · [Diagnostic code](../scripts/diagnose_lewm.py)

| Held-out replay measurement | Original LeWM | Repaired LeWM | Persistence |
|---|---:|---:|---:|
| Current orientation error | 33.25° | 0.00° | 0.00° |
| One-command orientation error | 33.02° | 2.54° | 4.36° |
| Five-command orientation error | 32.28° | 4.80° | 10.71° |
| Five-command error starting at reset | 31.66° | 13.45° | 73.82° |
| Five-command error starting at decision 8 or later | 32.56° | 2.79° | 1.60° |
| Five-command displacement error | 17.33 mm | 3.10 mm | — |
| Mean absolute action proposal error | 0.03806 | 0.03114 | 0.03265 |

Shuffling intact command sequences across episodes at the same decision time increased the repaired five-command orientation error to 37.60°. This establishes action dependence on recorded trajectories. Closed-loop planning also asks the model to score commands outside that distribution.

In a second diagnostic, each of 300 opening queries ranked 30 sequences that the teacher had executed on the same validation grasp. The best available five-command sequence ended 5.62° from the requested target on average. Random selection averaged 87.72°. The old model selected sequences averaging 30.72° and the repaired model 14.22°. The gap to the best available choice narrowed from 25.10° to 8.60°, still larger than the 5° success tolerance. Initial orientation differed by 0.45° on average and up to 4.97° across same-grasp reset pairs. This diagnostic measures ranking on recorded alternatives. Full simulator trials measure control under feedback. [Opening candidate measurements](../runs/lewm-train-8493069/offline-diagnostics.json)

## Follow-up simulator experiments

The round-16 checkpoint was evaluated in fresh simulator processes on the same 300 validation cases and seed. The ordinary learned planner scored **75/300** in this fresh evaluation, compared with **89/300** in its best training-round validation. Seeding it with diverse, successful expert training sequences gave **77/300**. The two additional successes came with five more drops. This single comparison gives little reason to promote retrieval alone. The proposal acting by itself finished closer on average and dropped fewer objects, while clearing the strict 5° success threshold less often. [Latent CEM evaluation](../runs/mpc-scaffold-8493223/evaluation.json) · [Retrieval evaluation](../runs/mpc-scaffold-8493188/evaluation.json) · [Proposal-only evaluation](../runs/mpc-scaffold-8493232/evaluation.json) · [Plan library](../jepa_tactile/reorientation/lewm_library.py)

| Frozen-controller evaluation | Successes | Successes at 90° and above in magnitude | Drops | Mean final error |
|---|---:|---:|---:|---:|
| CEM over learned dynamics | 75/300 | 4/140 | 45 | 61.20° |
| CEM with training demonstrations as candidate plans | 77/300 | 5/140 | 50 | 62.35° |
| Imitation proposal alone | 67/300 | 2/140 | 36 | 37.62° |

The saved retrieval trajectories expose two failure mechanisms. Below 90°, **39 episodes reached the target and then lost alignment while retaining the object**. At 90° and above, only 7/140 ever reached tolerance before a drop. At 180°, the 17 episodes that retained the object throughout also missed the target. Independent quaternion and displacement checks reproduced all 300 terminal labels. The last row below is a subset of the row above it. [Control-step trajectories](../runs/mpc-scaffold-8493188/rollouts.npz)

| Magnitude of requested rotation | Ever within 5° before a drop | Terminal success | Drops | Mean closest error while retained |
|---|---:|---:|---:|---:|
| Below 90° | 111/160 | 72/160 | 3 | 6.57° |
| 90° through 180° | 7/140 | 5/140 | 47 | 47.27° |
| 180° alone | 0/20 | 0/20 | 3 | 78.41° |

Job 8493200 completed a **3,600-update intervention pilot**, six rounds of 600 on one A4000. Within each batch of 256, 85 samples supplied dynamics-only supervision from the perturbation dataset. The remaining 171 samples came from expert trajectories. Validation successes over the six rounds were **66, 68, 72, 73, 86, 87**. With expert data alone at the same update counts, the results were **60, 51, 62, 71, 75, 61**. At update 3,600, the intervention model reached 87/300 with 74 drops and the expert-only model reached 61/300 with 51 drops. The extra data improved success in this short run, with a retention cost. The pilot recorded 0/20 at 180° in every round and collected zero self-training episodes. A planned 25,000-update submission timed out twice in automatic approval review. The completed pilot had a ten-minute job cap. [Intervention training log](../runs/lewm-train-8493200/progress.jsonl) · [Pilot settings](../runs/lewm-train-8493200/settings.json) · [Pilot checkpoint](../runs/lewm-train-8493200/best-lewm.pt)

On held-out expert commands, the intervention checkpoint had mean orientation errors of 2.40° at one command, 4.95° at five commands, and 13.04° at five commands from reset. Its five-command candidate choice averaged 7.94° above the best recorded candidate. These measurements give a baseline for testing targeted large-angle branches. [Intervention checkpoint diagnostics](../runs/lewm-train-8493200/offline-diagnostics.json)

## Next experiments and decision criteria

1. **Acquire large rotations.** Start with ±90°, ±120°, ±150° and 180°. From difficult training states, run alternative opening and regrasp sequences through the simulator MPC and store their measured endpoints, maximum displacement and drops. Compare a ten-decision opening horizon with the current five, with supervision covering the chosen horizon. Measure whether the supplied candidates include a successful maneuver and whether LeWM selects it. Give particular attention to +150° and 180°, where the teacher also misses.
2. **Keep the object aligned once it reaches the target.** Starting at the first 5° crossing on training trajectories, compare holding the joint targets, the learned planner's next command and the teacher's local correction. Measure terminal alignment, angular speed at crossing and subsequent drift. Validate the winning approach on complete episodes to ensure it still reaches larger targets.
3. **Select the offline controller on fresh validation repeats.** Compare the expert-only model and the model trained on interventions at equal update counts and planning budgets. Track angle acquisition, loss of alignment, drops and terminal success separately. Before investing in a longer fit, check whether training on additional failed branches reduces physical drops and whether the worst-angle success improves.
4. **Start self-training after reaching the MPC gate.** Require at least 259/300 matched successes overall and success within 15 percentage points of MPC on every angle. Upon passing, collect the LeWM planner's own training-grasp trajectories, mix them with expert replay, retain failed transitions for dynamics training, and keep measuring each target and drops.
5. **Verify the 180° objective.** Once a self-training round reaches 20/20 at every validation target, freeze that checkpoint. Run the held-out sweep from −175° through +180° at 5° intervals, including 0°, with 11 test grasps and three repeats per target by default. Report the full 72-angle table, all drops, worst final error and the frozen checkpoint hash. A perfect finite sweep establishes performance on those sampled angles and grasps.

## Reproduce from the repository root

The command below uses the existing expert manifest and recorded MPC reference. It reproduces the repaired expert-only **configuration** using the current trainer. Frozen source copies and exact settings for the reported run are in its output directory. To evaluate the intervention and retrieval changes independently, add only the corresponding option, `--lewm-interventions runs/lewm-interventions-8493045` or `--lewm-expert-plans`. [Repair settings](../runs/lewm-train-8493069/settings.json) · [Batch entry point](../scripts/fit_lewm.sbatch)

```bash
sbatch --gres=gpu:rtxa4000:1 scripts/fit_lewm.sbatch \
  runs/lewm-train-8489968/expert-manifest.json runs/lewm-expert-8489952 \
  --lewm-updates 600 --lewm-offline-rounds 22 \
  --lewm-population 64 --lewm-iterations 3

.venv/bin/python scripts/diagnose_lewm.py \
  runs/lewm-train-8493069/best-lewm.pt runs/lewm-expert-8489952
```

To rebuild the original expert corpus, submit the collection array and the validation collection separately, then pass their IDs to the trainer.

```bash
sbatch --array=1-24%3 scripts/collect_lewm.sbatch \
  --extra-grasps runs/mpc-scaffold-grasps-8485189/stable-grasps.pt
sbatch scripts/collect_lewm.sbatch --collection-split validation
sbatch --dependency=afterok:ARRAY_ID:VALIDATION_ID scripts/fit_lewm.sbatch \
  ARRAY_ID runs/lewm-expert-VALIDATION_ID
```
