# Long-horizon privileged rotation-skill PPO

## Outcome

The PPO policy learned to reach both signed 90° goals and qualified to train at 120°. At qualification, **39 of 40** validation episodes sustained ≤5° full-orientation error for at least three decisions, and **29 of 40** ended within 5° at tick 600. None of those 40 episodes dropped the object. The schedule stopped at the 120° frontier. At the final checkpoint, a hierarchy that reused the frozen 90° policy cut full-panel drops from **23 to 11** and changed 600-tick terminal successes from **101 to 102 out of 260**. Both controllers scored **0/20** at 180°. [90° qualification](../runs/rotation-skill-8530369/eval-02175-direct.json) · [Final direct evaluation](../runs/rotation-skill-8530369/eval-02400-direct.json) · [Final hierarchy evaluation](../runs/rotation-skill-8530369/eval-02400-hierarchy.json)

The follow-up isolated the difficulty at the 90° handoff. Physical MPC finished the second leg to 180° on **16/19 negative-route handoffs** and **4/17 positive-route handoffs**. The original PPO checkpoint scored zero from those saved states. Training a separate actor on actual handoffs raised terminal 180° success to **6/36**, entirely on the negative route. The audited reward already favored successful expert rotations over safe holding, and a separate fine-tune did not improve ±90° terminal success. [Second-leg oracle](../runs/rotation-followup-8544347/oracle.json) · [Continuation PPO](../runs/rotation-followup-8544349/evaluation.jsonl)

## Task and simulator

A fixed-wrist Allegro hand starts with an asymmetric cuboid already grasped in Isaac Lab. A goal is a signed rotation about **world Y**, applied relative to the object’s orientation after reset. The requested axis stays fixed even if the object tilts about other axes during execution. Scoring uses the full SO(3) orientation error. The object counts as dropped if its center ever moves 10 cm or more from its reset position.

The simulator uses 120 Hz physics, 30 Hz physical control ticks, and one policy decision per two ticks. Training samples a **300–600 physical tick budget** per episode, corresponding to 150–300 policy decisions or 10–20 seconds of simulated time. A live training episode ends at verified reach, first drop, or the sampled deadline. Validation instead runs the commanded rotation for the full evaluation horizon and records outcomes at ticks **50, 160, and 600**. That exposes whether an initially reached orientation is still held later. [Environment](../jepa_tactile/reorientation/env.py) · [Frozen trainer source](../runs/rotation-skill-8530369/train_rotation_skill.py)

## Policy and optimization

The actor and critic are separate ELU MLPs with hidden widths **256, 256, and 128**. Both receive privileged simulator measurements. The observation includes current and goal object quaternions, rotation error, object position and velocities, current joint positions and velocities, last joint targets, fingertip position relative to the object, fingertip orientation and velocities, and the previous command. A 16-component Gaussian action is passed through tanh. Each component increments the corresponding commanded joint target by up to **0.20 radians per decision**, and targets are clipped to the joint limits. Evaluation uses the deterministic mean command. This baseline uses no camera input, learned tactile encoder, JEPA, LeWM, world model, or online MPC.

The policy trained from scratch with clipped PPO and AdamW at a learning rate of **1e−4**. Each iteration collected **32 decisions per environment**. PPO used discount **0.99**, GAE **0.95**, ratio clipping at **0.2**, up to **four minibatch epochs**, a per-worker minibatch size of **2,048**, and a KL target of **0.02**. The initial Gaussian standard deviation was **0.35**. Four A4000s each simulated 512 environments and synchronized gradients for a single actor and critic. The smoke test verified identical parameters across workers after an update. The production run completed **2,400 iterations**, or **157,286,400 on-policy decisions**, in approximately **3 hours 36 minutes**. [Run settings](../runs/rotation-skill-8530369/settings.json) · [Shared PPO implementation](../jepa_tactile/reorientation/poise.py) · [Smoke test](../runs/rotation-skill-8530355/training.jsonl)

## Reward and curriculum

The reward emphasizes moving the object toward the requested orientation. With angular errors measured in degrees, each step earns **0.12 × (previous error − current error)**, minus a **0.02 time cost** and **0.12 × current error / 180**. A verified reach earns **+12**, and a first drop incurs **−16**. Holding a fixed orientation away from the goal earns negative reward. Training verifies a reach when the object stays within **8° for three consecutive policy decisions** without dropping. The tighter 5° threshold is used for strict evaluation and later promotions. The early termination at verified reach focuses training on acquisition and leaves post-acquisition stability to be measured separately. [Reward and curriculum source](../runs/rotation-skill-8530369/rotation_skill.py)

The schedule is **15° → 30° → 60° → 90° → 120° → 150° → 180°**. Seventy percent of sampled goals come from the active frontier. The remaining 30% are sampled uniformly from the exposed magnitudes, including the frontier. Signs are sampled evenly. Every 75 iterations a validation panel checks both directions separately. Before 90°, both directions need at least 70% of trials to reach within 10° before a drop. From 90° onward, the threshold is 90% per direction within 5° for at least three consecutive decisions before a drop. The +180° evaluation represents the final orientation shared by both signs. A reach is counted at the time it occurs. Terminal alignment and drops later in the episode are reported independently.

| Frontier passed | Iteration | Weaker direction on gate metric | New stable training restarts | Cumulative stable restarts |
|---|---:|---:|---:|---:|
| ±15° | 75 | 100% within 10° | 242 | 242 |
| ±30° | 150 | 100% within 10° | 205 | 447 |
| ±60° | 225 | 80% within 10° | 48 | 495 |
| ±90° | 2,175 | 95% with strict 5° dwell | 265 | 760 |

Once a stage qualified, the actor ran separately on training grasps. On entering the 5° region, the restart collector held the joint targets. It kept endpoints that stayed within the stability bounds for at least 30 further physical ticks, kept at least two finger contacts, and had final angular speed below 0.5 rad/s. The drift bounds were 15 mm and 8° from the captured state. Once available, the cache supplied 25% of training resets. No validation grasp entered the restart cache. Of the 2,400 iterations, **1,950** were spent training at 90° before promotion. Training spent its final **225** iterations at 120°. The best weaker-sign strict reach rate at 120° was **55%**, short of the 90% gate. The curriculum never opened the 150° or 180° training stages, although validation included those targets throughout. [Promotion and harvest log](../runs/rotation-skill-8530369/training.jsonl) · [Stable restart bank](../runs/rotation-skill-8530369/stable-rotation-bank.pt)

## Preserving and testing the 90° skill

The 90° checkpoint at iteration 2,175 was frozen. Reaching trajectories collected from training grasps provided state/action pairs for a **0.5-weight imitation rehearsal loss** during later PPO updates. The direct controller always uses the current PPO actor with the final goal. The hierarchical controller handles exact ±90° requests with the frozen actor. For targets larger than 90°, it sends the frozen actor a signed 90° intermediate goal, then switches to the current actor and final goal once the intermediate error is ≤10°. The two modes use the same total 600-tick budget. This is a fixed world-Y selector built around the learned skill. [Frozen 90° checkpoint](../runs/rotation-skill-8530369/qualified-90.pt) · [90° policy and rehearsal data](../runs/rotation-skill-8530369/skill-90.pt)

## Validation results

Each evaluation has **260 episodes** across 10 validation grasps, 13 targets, and two repeats. Targets are ±15°, ±30°, ±60°, ±90°, ±120°, ±150°, and +180°. A strict reach means the object stayed within 5° for three consecutive decisions before a drop. Terminal success at a reporting tick means ≤5° error at that tick and no drop up to that point.

| Final checkpoint, iteration 2,400 | Direct reached 5° / 260 | Hierarchy reached 5° / 260 | Direct terminal success / 260 | Hierarchy terminal success / 260 | Direct drops | Hierarchy drops |
|---|---:|---:|---:|---:|---:|---:|
| 50 ticks | 161 | 157 | 108 (41.5%) | 107 (41.2%) | 15 | 1 |
| 160 ticks | 170 | 171 | 109 (41.9%) | 104 (40.0%) | 19 | 7 |
| 600 ticks | 175 | 174 | 101 (38.8%) | 102 (39.2%) | 23 | 11 |

### Final per-angle results at 600 ticks

Each cell reports **strict reach / terminal success / drops**, out of 20 episodes. A trial may contribute to both reach and drops if it met the reach criterion before dropping later.

| World-Y target | Direct PPO | Hierarchy |
|---|---:|---:|
| -150° | 7 / 0 / 0 | 8 / 2 / 0 |
| -120° | 18 / 12 / 0 | 17 / 14 / 0 |
| -90° | 19 / 15 / 0 | 20 / 19 / 0 |
| -60° | 12 / 8 / 0 | 11 / 6 / 0 |
| -30° | 20 / 13 / 0 | 20 / 13 / 0 |
| -15° | 19 / 7 / 0 | 19 / 8 / 0 |
| +15° | 20 / 7 / 0 | 18 / 6 / 0 |
| +30° | 19 / 11 / 0 | 20 / 13 / 0 |
| +60° | 16 / 9 / 0 | 17 / 10 / 0 |
| +90° | 17 / 13 / 0 | 16 / 7 / 0 |
| +120° | 8 / 6 / 4 | 8 / 4 / 5 |
| +150° | 0 / 0 / 6 | 0 / 0 / 6 |
| +180° | 0 / 0 / 13 | 0 / 0 / 0 |

### Checkpoint selection and interpretation

The **90° qualification checkpoint at iteration 2,175** also had the best observed direct terminal performance on the full 260-trial validation panel, with **129/260 at tick 50**, **129/260 at tick 160**, and **132/260 at tick 600**. Its −90° and +90° terminal scores at tick 600 were **20/20** and **9/20**. That gap makes the distinction between reaching and holding concrete. Both signs met the reach criterion, while positive 90° was much less stable through the deadline. The best observed hierarchy scores at the three horizons were **130/260** at iteration 2,325, and **117/260** and **114/260** at iteration 2,250, respectively. These are maxima over repeated validation and may come from different checkpoints. [Per-checkpoint validation log](../runs/rotation-skill-8530369/evaluation.jsonl)

The hierarchy preserved the frozen policy as a reusable component and substantially improved retention at the final checkpoint. At 180°, it kept all 20 objects in hand, whereas direct PPO dropped 13. Both modes had zero strict reaches and zero terminal successes there. Negative 150° was more promising than positive 150°, with two hierarchy terminal successes at −150° and zero at +150°. At ±120°, final terminal successes totaled 18/40 for either mode, with different outcomes by sign. These results suggest that a safer first leg addresses retention while leaving the remaining large rotation and final settling as separate control problems.

The run establishes a privileged **90° reaching skill** under the specified validation criterion. It does not establish stable 90° terminal success in both directions or a reliable controller for 120°–180°. Validation was reused for promotion, and the experiment used one training seed. There was no separate held-out test or ablation isolating restart caching and rehearsal.

## Second-leg follow-up

### Actual handoffs from the frozen 90° policy

The follow-up restored the original training and validation grasp banks and executed the frozen iteration-2,175 policy toward signed ±90° goals. It saved the first state that sustained ≤5° error for three decisions without dropping. Each saved handoff includes the measured object and hand state, the joint targets and previous command, the original reset position and quaternion, and the signed route. These snapshots were acquired by physical rollouts. The training and validation grasps remained disjoint.

| First leg | Training handoffs / attempts | Validation handoffs / attempts |
|---|---:|---:|
| −90° | 171/192 | 19/20 |
| +90° | 140/192 | 17/20 |
| Total | 311/384 | 36/40 |

All second-leg rates below are conditional on reaching the handoff. The four validation attempts that never reached a handoff are excluded. Restoring a snapshot also restarts the simulation at that handoff, so the results characterize continuation from saved states rather than uninterrupted full-episode performance. The target remains relative to the **original** reset quaternion. The 10 cm drop radius also stays centered on the original object position. [Training handoff manifest](../runs/rotation-followup-8544338/train.json) · [Validation handoff manifest](../runs/rotation-followup-8544338/validation.json) · [Handoff collection and diagnostic code](../scripts/rotation_skill_diagnostics.py)

### Physical MPC oracle

The oracle used the same 36 validation handoffs as the frozen PPO reference. Both had **600 additional physical ticks** to reach the original 180° target. MPC used a separate PhysX worker, 128 candidates per search lane, six CEM refinements, robust rescoring, local fits and retention-aware costs. Its opening horizon was ten decisions for the first 12 physical ticks, then five decisions. Each plan applied its first command for two ticks before replanning. The search used an expanded joint action basis around the handoff’s joint targets. This measures what this physical search can recover from the saved grasps under a generous execution budget.

| Route to the same 180° pose | Frozen PPO strict reaches | MPC strict reaches | MPC terminal successes | MPC drops | Median first strict reach, among reaches |
|---|---:|---:|---:|---:|---:|
| −90° then −90° | 0/19 | 19/19 | 16/19 | 2/19 | 28 ticks |
| +90° then +90° | 0/17 | 5/17 | 4/17 | 13/17 | 56 ticks |
| Total | 0/36 | 24/36 | 20/36 | 15/36 | — |

A strict reach is ≤5° for three decisions, so a trial can count as a reach and still drop later. The negative route presents a clear learning gap because the oracle reached 180° from every saved handoff. The positive route mixes some feasible handoffs with frequent loss of the object. That makes endpoint quality a stronger concern for the positive first leg. A failed finite-budget MPC rollout establishes failure under this search budget. [Per-handoff oracle results](../runs/rotation-followup-8544347/oracle.json) · [Frozen PPO reference](../runs/rotation-followup-8544349/eval-02175-direct.json)

### Expert-trajectory reward audit

The reward audit sampled **240 successful MPC trajectories** from training grasps with target magnitudes from 120° through 180°. It used the archived object trajectories and the exact PPO reward, **0.99 discount per two-tick decision**, 8° training reach threshold with three-decision dwell, and first-reach and first-drop stopping rules. Regressive intermediate actions kept their negative progress term. The audit found at least one temporarily regressive decision in **143/240** expert trajectories before PPO termination.

The comparison held the restored initial joint targets from each expert reset. The object position and orientation matched the recorded reset to within approximately **0.00000027 m** and **0.04°**. Every expert outscored its 50-tick hold comparator. Of the 240 trials, **224** had an expert that verified completion within the archived 50 ticks and a 600-tick hold that remained unsuccessful without dropping. In those 224 comparable pairs, **zero holds outscored the expert**. The mean discounted returns were **+26.8 for the expert** and **−10.9 for the hold**. The long comparison ends the expert return at its PPO completion event and lets the unsuccessful hold run to its deadline. The remaining pairs were excluded from that comparison. The result provides no evidence of a safe-holding advantage on these successful expert trajectories. [Exact-state reward audit and per-trajectory returns](../runs/rotation-followup-8544352/reward-audit.json)

### Retention fine-tuning at 90°

The retention run resumed the qualified 90° actor and optimizer. It kept episodes alive after first reach, added **+0.35 per decision within 5°**, and used the full **600-tick** deadline. Cached rotation states supplied 25% of training resets with a small signed **3°–12°** target offset, exposing the actor to corrective and holding behavior near goal. Evaluation continued to use the original validation grasps and targets.

| Checkpoint | −90° terminal / 20 | +90° terminal / 20 | Pooled ±90° terminal / 40 |
|---|---:|---:|---:|
| Fresh pre-update reference | 19 | 12 | 31 |
| Best fine-tuned checkpoint on pooled ±90° | 18 | 12 | 30 |
| Final fine-tuned checkpoint | 20 | 5 | 25 |

The earlier promotion run’s **29/40** is distinct from the **31/40** fresh replay at the start of fine-tuning. The latter is the within-run comparator. The fine-tune did not close the ±90° reach-to-terminal gap. Its best overall 260-trial panel reached **133/260** at iteration 2,800 versus **127/260** at the fresh reference, while drops rose from 21 to 37 on that panel. The final checkpoint had **121/260** and 24 drops. [Retention evaluations](../runs/rotation-followup-8544348/evaluation.jsonl) · [Run settings](../runs/rotation-followup-8544348/settings.json)

### Continuation PPO versus full-episode PPO

Both learners forked the same qualified checkpoint and optimizer and ran **800 PPO iterations** on **512 environments**, with 32 decisions per environment per iteration. That is **13,107,200 additional decisions per learner**. Both sampled magnitudes of 150° and 180° and both signs. The continuation arm sampled real post-90° training states from both signed routes and issued the original absolute target. The full-episode control started from original training grasps and trained directly toward the same hard angles. The frozen first-leg actor stayed separate from the continuation network. Neither arm used MPC labels in the PPO update. Both were evaluated on the same 36 saved validation handoffs, once at 150° and once at 180° per handoff, for **72 cases**.

| Comparison at tick 600 | Continuation PPO | Full-episode PPO control |
|---|---:|---:|
| Final terminal successes across 150° and 180° | 10/72 | 1/72 |
| Best pooled terminal success across training validations | 15/72 at iteration 2,500 | 15/72 at iteration 2,800 |
| Final 180°, negative route | 6/19 | 0/19 |
| Final 180°, positive route | 0/17 | 0/17 |
| Best 180° terminal score across checkpoints | 6/36 | 4/36 |
| Final drops across all 72 cases | 1 | 2 |

At the equal-budget endpoint, learning on real handoffs improved both terminal completion and the 180° score. Peak pooled performance across the whole 72-case panel was tied, at different checkpoints. The positive route had zero 180° terminal successes at the final checkpoint in either arm. The result supports training on actual negative-route handoff states, with the limits of a single seed and a reused validation cohort. It does not measure the combined success rate of the frozen first leg and the trained continuation in an uninterrupted trial. [Continuation evaluations](../runs/rotation-followup-8544349/evaluation.jsonl) · [Matched full-episode control](../runs/rotation-followup-8544380/evaluation.jsonl)

## Reproduction and artifacts

Launch from the JEPA-Tactile repository root.

```bash
sbatch scripts/train_rotation_skill.sbatch \
  --envs 512 --iterations 2400 --evaluate-every 75 --eval-ticks 600 --repeats 2
```

The run folder contains the trainer and reward/curriculum snapshots, settings, logs, per-episode JSON evaluations, the frozen 90° actor and rehearsal data, and the stable restart bank. `latest.pt` contains the final policy and optimizer. The separately saved `qualified-90.pt` is the frozen milestone. The run’s `best.pt` is selected within its curriculum stage using the weaker frontier direction and pooled strict reaches, so the validation log is the reference for cross-stage terminal maxima. [Slurm launcher](../scripts/train_rotation_skill.sbatch) · [Experiment folder](../runs/rotation-skill-8530369)

The follow-up launcher takes a mode and passes the remaining arguments through to the trainer or diagnostic. For example, replay the oracle and extended reward audit with the recorded handoffs.

```bash
sbatch scripts/rotation_skill_followup.sbatch oracle \
  --handoffs runs/rotation-followup-8544338 --envs 40 --ticks 600

sbatch scripts/rotation_skill_followup.sbatch audit --envs 120 --ticks 600
```

The three follow-up training directories preserve their effective settings and source snapshots. [Launcher](../scripts/rotation_skill_followup.sbatch) · [Retention settings](../runs/rotation-followup-8544348/settings.json) · [Continuation settings](../runs/rotation-followup-8544349/settings.json) · [Full-episode control settings](../runs/rotation-followup-8544380/settings.json)
