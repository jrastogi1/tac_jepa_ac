# Contact-aware hierarchical reorientation

## Objective and current result

The target is at least 95% terminal success separately at every 5° world-Y goal from −175° through +180°. Each 600-tick trial succeeds if the cuboid ends within 5° full SO(3) error and its center never travels 10 cm from the reset position. The new validation sweep of the frozen ±90° policy scored **653/1,440 (45.3%)** at 600 ticks, with **zero terminal successes at 14 of 72 angles**. A training-only graph pilot found **842 replay-verified short transitions** and zero complete verified paths to 150° or 180° in either direction. Both results come from the fixed-wrist Allegro and asymmetric cuboid. [Validation data](../runs/contact-hierarchy-8546980/evaluation.json) · [Replay data](../runs/contact-hierarchy-8546995/graph.json) · [Per-angle and graph coverage plots](../runs/contact-hierarchy-8546980/validation-and-coverage.png)

## PPO and simulator audit

- The old policy samples a 16-component Gaussian, stores the raw sample and raw log probability, applies tanh and increments joint targets. For the same raw sample, the change-of-variables term cancels in the PPO old/new log-probability ratio. The CPU audit reproduced that equality including saturation cases. The implementation uses Gaussian entropy as its exploration proxy. [PPO source](../jepa_tactile/reorientation/poise.py) · [CPU audit](../runs/contact-hierarchy-audit/cpu.json)
- The old GAE treats all episode endings alike. A time limit external to the task should bootstrap from the final observation before the reset, and its trace should stop before the reset episode. On a controlled example the old implementation produced advantages of 1.0 for both endings. The separate timeout-aware helper produced 10.0 for the externally truncated sample and 1.0 for true termination, with no contribution from the next episode. The old trainer’s task-defined deadline, goal termination, and drops are distinct from external cutoffs. The helper is ready for the new trainer. [Audit and helper](../scripts/contact_hierarchy/audit.py) · [Frozen trainer source](../runs/rotation-skill-8530369/train_rotation_skill.py)
- Distributed PPO reduces advantage moments, gradients, and KL. The previous four-A4000 smoke test verified matching parameters after an update. The new results here use single-A4000 diagnostic jobs. [PPO implementation](../jepa_tactile/reorientation/poise.py) · [Distributed smoke test](../runs/rotation-skill-8530355/training.jsonl)
- Quaternions use scalar-first order. The target applies a world-frame rotation to the measured post-reset orientation. Flipping the sign of alternating quaternions changed the full-orientation distance by 0° in the CPU check. The distance from 179° to 181° was 2°, while tick-wise signed integration recovered +725° and −725° on synthetic trajectories. Physical tracking integrates the relative rotation projected onto world Y and records off-axis motion separately. [Quaternion implementation](../jepa_tactile/reorientation/tactile_ppo.py) · [CPU audit](../runs/contact-hierarchy-audit/cpu.json)
- The fixed-wrist snapshot saves object pose and twist, joint positions and velocities, joint targets, action basis offsets, and raw observation history. The graph also records previous actions, commanded actions, filtered contact points and forces, active fingers, and joint margins. PhysX solver caches are rebuilt on restore. Replay differences are measured before admitting an edge. [Environment and reset source](../jepa_tactile/reorientation/env.py) · [Graph pilot](../scripts/contact_hierarchy/graph.py)

## Locked dense validation

The unchanged iteration-2,175 checkpoint ran on 10 validation grasps with two repeats per angle. Training, validation, and the untouched test grasps have disjoint IDs. Physics runs at 120 Hz, physical control at 30 Hz, and policy decisions at 15 Hz. Strict reach requires three consecutive policy decisions within 5° before a drop. Terminal success is evaluated separately at the three reporting horizons. The repeats share starting grasps and do not represent 20 independent grasp draws per angle. [Frozen checkpoint](../runs/rotation-skill-8530369/qualified-90.pt) · [Evaluation source](../scripts/contact_hierarchy/evaluate.py)

| Physical ticks | Strict reach by tick | Terminal success | Drops by tick |
|---:|---:|---:|---:|
| 50 | 844/1,440 | 708/1,440 | 31/1,440 |
| 160 | 918/1,440 | 671/1,440 | 72/1,440 |
| 600 | 935/1,440 | 653/1,440 | 88/1,440 |

| World-Y goal | Strict reach by 600 | Terminal success | Drops |
|---:|---:|---:|---:|
| −150° | 4/20 | 1/20 | 0/20 |
| −120° | 20/20 | 16/20 | 0/20 |
| −90° | 20/20 | 19/20 | 0/20 |
| 0° | 20/20 | 11/20 | 0/20 |
| +90° | 17/20 | 11/20 | 0/20 |
| +120° | 6/20 | 3/20 | 10/20 |
| +150° | 0/20 | 0/20 | 1/20 |
| +180° | 0/20 | 0/20 | 14/20 |

The historical ±90° qualification observed 39/40 reaches and 29/40 terminal successes. The new sweep observed 37/40 and 30/40, respectively. The 72-angle sweep assigns trials to different simulation lanes than the qualification run. The close pooled results reproduce the main finding that the positive route loses more successes by the deadline. The two evaluations are separate panels. The new archive records per-episode first strict-reach tick, minimum full angular error, tolerance time, contacts, object motion and joint saturation. [Historical qualification](../runs/rotation-skill-8530369/eval-02175-direct.json) · [Full swept outcomes](../runs/contact-hierarchy-8546980/evaluation.json) · [Tick traces](../runs/contact-hierarchy-8546980/traces.npz)

## Physical MPC and replay graph

The original 600-additional-tick MPC audit started from actual frozen-policy handoffs and targeted the absolute final 180° orientation. It achieved 16/19 negative-route and 4/17 positive-route terminal successes. The frozen PPO actor achieved zero across those 36 handoffs. Existing continuation data therefore show physically feasible grasps for both routes, with much better coverage on the negative route. The result is conditional on obtaining a handoff and uses a fresh 600-tick budget beyond it. [Second-leg oracle](../runs/rotation-followup-8544347/oracle.json) · [Previous privileged PPO experiment](privileged-rotation-skill-ppo.md)

The graph pilot sampled 256 archived training episodes across signs and magnitudes. It executed the archived commands in uninterrupted physics and formed five-decision candidate edges. Each candidate was independently restored and replayed. Acceptance required a matching active-finger mask, object endpoint errors within 5° and 5 mm, joint error within 0.08 rad RMS, and no drop. It accepted 842/1,112 candidates, including 176/356 edges with changed endpoint contact masks. That is **49.4%** for contact-changing edges and **88.1%** for the other edges. This exposes a meaningful snapshot reliability problem around contact changes. The pilot validates endpoints, and it can miss contact changes that reverse within an edge. [Graph results](../runs/contact-hierarchy-8546995/graph.json) · [Saved snapshots and commands](../runs/contact-hierarchy-8546995/snapshots.pt)

Accepted endpoints span 58 five-degree bins under the 15° off-axis filter. The endpoint bins use the shortest relative rotation vector projected onto world Y. Near ±180° they do not resolve winding direction. An endpoint in a large-angle bin is weaker evidence than an accepted, uninterrupted prefix reaching the target within 5° full SO(3) error. The latter occurred twice at −90°, once at +90°, and once at −120°. No qualifying prefixes reached +120°, ±150°, or 180°. The pilot only connects successive transitions from the same archived trajectory. [Coverage plot](../runs/contact-hierarchy-8546980/validation-and-coverage.png) · [Per-edge records](../runs/contact-hierarchy-8546995/graph.json)

The matched comparison used the same eight training-only handoffs. Both budgets saved tick-by-tick states and contacts through 160 additional ticks. Both ended within 5° on five trials. The larger budget was more successful at tick 50 and on the negative route at tick 160. The lower budget had fewer positive-route drops at tick 160 in this small panel. [Lower-budget outcomes](../runs/contact-hierarchy-8547039/oracle.json) · [Higher-budget outcomes](../runs/contact-hierarchy-8547038/oracle.json)

| MPC search | Terminal at 50 | Terminal at 160, negative | Terminal at 160, positive | Drops by 160 |
|---|---:|---:|---:|---:|
| 32 candidates, 3 refinements | 3/8 | 3/4 | 2/4 | 2/8 |
| 128 candidates, 6 refinements | 5/8 | 4/4 | 1/4 | 3/8 |

Replaying full second legs from the saved ±90° handoff reproduced 5/8 lower-budget terminal successes and 0/8 higher-budget successes in the first check. Across both sets, 158/199 short segments passed verification. This included 8/31 segments with a contact switch anywhere in the window and 150/168 without one. The first check used batched restores and replayed the high-budget set after the low-budget set in the same world. A separate run used a fresh simulator and the original lane reset procedure. It reproduced all five higher-budget terminal successes and accepted 77/97 short segments, including 6/14 with contact switches. The retry changed both simulator freshness and the reset method, so the experiment does not isolate their individual effects. The accepted states form a pilot bank of contact-transition and near-goal candidates. They remain conditional on the original first leg and this limited training panel. [Replay check](../runs/contact-hierarchy-8547126/verification.json) · [Reset candidates](../runs/contact-hierarchy-8547126/reset-candidates.pt)

Side-by-side diagnostic videos show measured cuboid orientation and finger contact signals. The 90°, 120°, and 150° clips use frozen-policy validation traces. The 180° clip compares two positive-route MPC continuations after a saved +90° handoff. [90°](../runs/contact-hierarchy-8546980/videos/90-degrees.mp4) · [120°](../runs/contact-hierarchy-8546980/videos/120-degrees.mp4) · [150°](../runs/contact-hierarchy-8546980/videos/150-degrees.mp4) · [180°](../runs/contact-hierarchy-8546980/videos/180-degrees.mp4)

## Stock benchmark and training gates

The stock control uses the vendored Isaac Lab `Isaac-Repose-Cube-Allegro-Direct-v0` entry point and its supported RSL-RL 3.1.2 PPO configuration. The default uses 8,192 environments and 10,000 iterations. After adding the GitPython package and Git executable to the project-local runtime, the smoke test completed both learning iterations and saved both checkpoints with 32 environments. The job was released after Isaac Sim stalled during teardown. Its separate evaluation smoke test saved 20 fixed-goal trial results through tick 298. Stock uses its native episode length and fall criterion in that evaluation. The 250-iteration pilot retained the default 8,192 environments and completed 32,768,000 decisions in 569.06 seconds of reported training time. The final checkpoint was saved before simulator teardown stalled. Releasing the allocation made the queued large-angle evaluation eligible. The stock evaluator finished 160 fixed-target episodes. The full 10,000-update schedule and the one-change port ablations remain open. [Launcher](../scripts/contact_hierarchy/stock.py) · [Stock smoke log](../logs/contact-hierarchy-8547118.log) · [Learning-curve log](../logs/contact-hierarchy-8547127.log) · [Isaac Lab task catalog](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/overview/environments)

| Dimension | Stock task | Project reference |
|---|---|---|
| Object | DexCube asset scaled by 1.2 | 45 × 35 × 55 mm cuboid |
| Hand | Upstream Allegro articulation and actuator config | Same actuator config, local Allegro USD and fixed wrist |
| Reset | Noise on the object position and orientation and hand joint positions | Saved stable grasps, with disjoint grasp banks |
| Timing | 120 Hz physics, 30 Hz policy, 10 s nominal deadline | 120 Hz physics, 30 Hz physical commands, 15 Hz policy, 20 s evaluation |
| Actions | Absolute joint targets scaled to limits | 0.20-rad joint-target increments per policy decision |
| Native success | 0.2-radian target tolerance and automatic goal resampling, with fall threshold 0.24 m from stock in-hand position | 5° full SO(3) terminal error and 0.10 m excursion from the episode reset position |

The two tasks share physical time step, nominal friction and base actuator settings. The port needs to isolate differences in the actual hand root transform and constraint, separate from the local asset path. The signed world-Y target generator and the action representation are additional differences to isolate before attributing a loss to geometry or resets. [Stock configuration](../external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/allegro_hand/allegro_hand_env_cfg.py) · [Project physics](../configs/reorientation-v1.json)

The current graph has incomplete coverage at the largest targets. The reproducible lower-budget MPC result supports two more small exploration pilots. Each uses eight fresh training handoffs, with disjoint samples for 150° and 180°. Targeted continuation exploration, replay verification around contact transitions, and training-only reset coverage gate continuous-rotation PPO and stabilization training, a rule-based and learned selector, a matched flat PPO comparison, and held-out qualification. Arbitrary axes, new geometry and tactile distillation follow the privileged world-Y qualification. All new code is isolated in `scripts/contact_hierarchy/`. Prior checkpoints and implementations remain available for comparisons. [Experiment launch script](../scripts/contact_hierarchy/run.sbatch)

| A4000 job | Experiment | Outcome |
|---|---|---|
| 8546980 | Frozen policy, 72-angle validation | Completed in 2m 36s |
| 8546995 | Initial graph edge verification | Completed in 40s |
| 8547039 / 8547038 | Lower- and higher-budget MPC | Completed in 2m 47s and 4m 37s |
| 8547126 | Replay of the matched MPC panel | Completed in 38s |
| 8547127 | Stock learning curve, 250 updates | Completed 250 updates and saved the final checkpoint |
| 8547131 | Stock fixed-target evaluation | Completed 160 trials |
| 8547160 | High-budget replay with the original lane reset | Completed |
| 8547162 / 8547161 | Fresh 150° and 180° MPC pilots | Both completed |
| 8547194 | Replay check for both fresh pilots | Completed |


## Implementation inventory

| File | Implemented behavior |
|---|---|
| [common.py](../scripts/contact_hierarchy/common.py) | Loads the original and supplemental grasp banks, checks split disjointness, loads the frozen actor, reads filtered per-link contact forces and positions, and computes signed and off-axis incremental rotation. |
| [audit.py](../scripts/contact_hierarchy/audit.py) | Runs synthetic tests of tanh log-ratios, timeout-aware GAE, quaternion sign invariance, and signed rotation across multiple turns. The timeout helper is standalone and has no training caller. |
| [evaluate.py](../scripts/contact_hierarchy/evaluate.py) | Runs the deterministic frozen actor on the dense validation panel. After ten settling commands, it measures the initial quaternion, sets an absolute world-Y goal, and applies each policy command for two ticks. It writes full episode records and tick-level pose, angular velocity, contact, and orientation-error traces. |
| [graph.py](../scripts/contact_hierarchy/graph.py) | Samples archived training-only physical MPC commands by sign and magnitude, runs each 50-tick episode continuously, and independently replays ten-tick segments. It writes start and end state tensors, command sequences, source IDs, contact masks, and replay errors. It connects eligible edges only within the same recorded trajectory. |
| [oracle.py](../scripts/contact_hierarchy/oracle.py) | Restores physical states reached by the frozen policy, centers the expanded MPC action basis on the saved joint targets, and plans to an absolute goal relative to the original reset quaternion. Replans every two ticks, initially with ten decisions of lookahead and then five. It uses the existing physical search worker with robust rescoring, temporal correlation, local fits, recovery scoring, and retention costs. It archives successes and failures. |
| [verify_oracle.py](../scripts/contact_hierarchy/verify_oracle.py) | Replays saved continuations end to end from a restored handoff, checks ten-tick interior segments separately, and saves accepted reset candidates with contacts, previous action, original goal, and source identifiers. It flags contact switches anywhere in a recorded segment and marks near-goal candidate starts within 20°. |
| [stock.py](../scripts/contact_hierarchy/stock.py) and [stock_evaluate.py](../scripts/contact_hierarchy/stock_evaluate.py) | Run the unmodified upstream train script with project-local dependencies and a provenance manifest, then load the final checkpoint into stock physics for a fixed-target evaluation. The evaluator overrides the goal at each decision, uses 5° full SO(3) scoring, and excludes all trials after native termination. |
| [run.sbatch](../scripts/contact_hierarchy/run.sbatch) | Requests one RTX A4000 per simulation job and stores artifacts in job-specific directories. |
| [plot.py](../scripts/contact_hierarchy/plot.py) and [trace_video.py](../scripts/contact_hierarchy/trace_video.py) | Plot dense per-angle terminal rates and graph orientation coverage, and render side-by-side videos of measured cuboid orientations and finger contact signals. The videos are trace visualizations. |

## Fresh continuation trials and replay results

The expansion used 32 candidates and three search refinements with 160 additional ticks from the saved handoff. Each target magnitude used eight fresh training states, four per sign, sampled from separate folds. The trial outcome is conditional on starting at the saved handoff. The original first leg is outside the replay.

| Target and route | Physical MPC terminal | Terminal on uninterrupted second-leg replay |
|---|---:|---:|
| −150° from −90° | 4/4 | 4/4 |
| +150° from +90° | 1/4 | 1/4 |
| −180° from −90° | 4/4 | 2/4 |
| +180° from +90° | 0/4 | 0/4 |

The expansion replay accepted 145/197 short segments. It accepted 17/54 with a recorded contact switch and 128/143 without one. The higher short-segment acceptance does not imply that all segments can be chained into a successful full episode. The fresh 180° panel lost two successes on replay even with the original lane-reset method. These are small training panels, so they establish physical feasibility on particular grasps and reveal replay sensitivity. [150° trials](../runs/contact-hierarchy-8547162/oracle.json) · [180° trials](../runs/contact-hierarchy-8547161/oracle.json) · [Expansion replay](../runs/contact-hierarchy-8547194/verification.json) · [Original-reset higher-budget retest](../runs/contact-hierarchy-8547160/verification.json)

## Stock fixed-target evaluation

The stock PPO pilot used upstream RSL-RL hyperparameters, including 16 decisions per environment per update, five learning epochs, four minibatches, and actor and critic hidden widths of 1024, 512, 256, and 128. Only the training length and seed were set for the pilot. The final logged mean consecutive-success metric was 0.0284 under the stock training task.

The fixed-target check tested 16 trials each at −175°, −150°, −120°, −90°, 0°, +90°, +120°, +150°, +175°, and +180°. It found **0/160 terminal successes at each of ticks 50, 160, and 298**. All 16 zero-degree trials entered tolerance at least once. Across the 144 nonzero trials, zero entered tolerance. One −90° episode terminated natively by tick 160. This is a result for the short stock pilot and its fixed-goal evaluation, with the stock fall criterion and horizon. The 600-tick project evaluation uses a different environment and termination criterion. [Final stock training log](../logs/contact-hierarchy-8547127.log) · [Fixed-target raw results and per-episode minimum errors](../runs/contact-hierarchy-8547131/evaluation.json)

## Status against the numbered plan

| Steps | Work implemented and measured | Remaining work |
|---|---|---|
| 1–2 | Source audit, CPU diagnostic checks, standalone timeout helper and 72-angle frozen validation | Wire timeout-aware returns into the future trainer where external truncation applies. Reserve the test bank for qualification. |
| 3 | Unmodified stock PPO smoke test, 250-update stock run and fixed-goal evaluation | Full stock reproduction and controlled port ablations. |
| 4–8 | Physical second-leg sweeps, snapshot restoration tests, training-only seed graph, contact coverage measurements and verified reset candidates | Robust paths from initial grasps through 150°–180°, broader exploration, and balanced reset banks. |
| 9–14 | Signed incremental rotation measurement is available | Continuous rotation and precision stabilization environments, reward audits for those tasks, training, and independent qualification. |
| 15–22 | Physical MPC and graph data can be reused | Optional recovery, rule-based and learned hierarchies, successive goals, matched flat PPO, ablations, and graph-based planning. |
| 23–26 | Dense world-Y reference established | 95% terminal success separately at each angle on a locked held-out benchmark, then arbitrary axes, objects, and tactile JEPA. |
| 27 | Scripts, configs or provenance, logs, checkpoints, dense measurements, contact archives, plots, and videos saved for these pilots | Continue recording and verify results across independent training seeds as later stages run. |

## Complete frozen-policy angle table

Every cell is a count out of 20 validation trials. Terminal means within 5° at the reporting tick with no prior drop. Strict reach at tick 600 requires three consecutive in-tolerance decisions before any drop.

| Angle | Terminal at 50 | Terminal at 160 | Terminal at 600 | Strict reach by 600 | Drops by 600 |
|---:|---:|---:|---:|---:|---:|
| -175° | 0 | 0 | 0 | 0 | 11 |
| -170° | 0 | 0 | 0 | 0 | 8 |
| -165° | 0 | 0 | 0 | 0 | 5 |
| -160° | 1 | 0 | 0 | 1 | 4 |
| -155° | 2 | 1 | 0 | 1 | 2 |
| -150° | 2 | 1 | 1 | 4 | 0 |
| -145° | 2 | 0 | 1 | 3 | 0 |
| -140° | 6 | 2 | 1 | 10 | 0 |
| -135° | 6 | 2 | 2 | 12 | 0 |
| -130° | 12 | 9 | 9 | 17 | 0 |
| -125° | 15 | 13 | 11 | 20 | 0 |
| -120° | 15 | 17 | 16 | 20 | 0 |
| -115° | 19 | 18 | 17 | 19 | 0 |
| -110° | 19 | 18 | 17 | 20 | 0 |
| -105° | 17 | 16 | 15 | 18 | 0 |
| -100° | 15 | 18 | 20 | 20 | 0 |
| -95° | 18 | 19 | 19 | 20 | 0 |
| -90° | 20 | 19 | 19 | 20 | 0 |
| -85° | 18 | 18 | 18 | 18 | 0 |
| -80° | 17 | 18 | 18 | 19 | 0 |
| -75° | 18 | 19 | 18 | 20 | 0 |
| -70° | 16 | 17 | 16 | 18 | 0 |
| -65° | 12 | 12 | 10 | 15 | 0 |
| -60° | 12 | 10 | 10 | 18 | 0 |
| -55° | 8 | 8 | 12 | 18 | 0 |
| -50° | 12 | 12 | 9 | 18 | 0 |
| -45° | 10 | 8 | 8 | 18 | 0 |
| -40° | 11 | 10 | 11 | 18 | 0 |
| -35° | 18 | 19 | 16 | 20 | 0 |
| -30° | 15 | 15 | 15 | 20 | 0 |
| -25° | 18 | 18 | 15 | 20 | 0 |
| -20° | 14 | 17 | 15 | 18 | 0 |
| -15° | 10 | 10 | 14 | 18 | 0 |
| -10° | 14 | 16 | 16 | 18 | 0 |
| -5° | 14 | 11 | 10 | 20 | 0 |
| 0° | 16 | 14 | 11 | 20 | 0 |
| +5° | 10 | 11 | 11 | 20 | 0 |
| +10° | 13 | 10 | 7 | 19 | 0 |
| +15° | 8 | 8 | 8 | 18 | 0 |
| +20° | 9 | 10 | 6 | 19 | 0 |
| +25° | 16 | 12 | 10 | 20 | 0 |
| +30° | 14 | 15 | 13 | 19 | 0 |
| +35° | 17 | 17 | 15 | 19 | 0 |
| +40° | 18 | 13 | 14 | 19 | 0 |
| +45° | 17 | 15 | 15 | 18 | 0 |
| +50° | 15 | 15 | 14 | 18 | 0 |
| +55° | 18 | 18 | 18 | 20 | 0 |
| +60° | 13 | 13 | 13 | 18 | 0 |
| +65° | 16 | 12 | 12 | 18 | 0 |
| +70° | 15 | 12 | 12 | 15 | 0 |
| +75° | 9 | 9 | 8 | 15 | 0 |
| +80° | 11 | 10 | 12 | 16 | 0 |
| +85° | 13 | 13 | 14 | 17 | 0 |
| +90° | 11 | 11 | 11 | 17 | 0 |
| +95° | 15 | 12 | 13 | 18 | 0 |
| +100° | 10 | 12 | 12 | 16 | 0 |
| +105° | 6 | 5 | 8 | 12 | 3 |
| +110° | 5 | 5 | 6 | 8 | 3 |
| +115° | 4 | 4 | 5 | 6 | 7 |
| +120° | 2 | 1 | 3 | 6 | 10 |
| +125° | 1 | 1 | 1 | 2 | 6 |
| +130° | 0 | 1 | 1 | 2 | 5 |
| +135° | 0 | 1 | 1 | 1 | 6 |
| +140° | 0 | 0 | 0 | 0 | 2 |
| +145° | 0 | 0 | 0 | 0 | 1 |
| +150° | 0 | 0 | 0 | 0 | 1 |
| +155° | 0 | 0 | 0 | 0 | 0 |
| +160° | 0 | 0 | 0 | 0 | 0 |
| +165° | 0 | 0 | 0 | 0 | 0 |
| +170° | 0 | 0 | 0 | 0 | 0 |
| +175° | 0 | 0 | 0 | 0 | 0 |
| +180° | 0 | 0 | 0 | 0 | 14 |

## Follow-up research execution, November 24

The follow-up prioritizes stock PPO, zero-goal stabilization and snapshot diagnostics, and targeted continuation learning. The primary project benchmark remains 600 ticks, 5° full SO(3) terminal error and a 10 cm displacement limit. The stock benchmark retains its own native task and horizon.

| Experiment | Hypothesis and controlled change | Budget | Observed result | Interpretation and subsequent test |
|---|---|---|---|---|
| Stock evaluator audit, 8551048 | The reported failure might be caused by a goal or coordinate mismatch. Compare independently constructed world-Y rotations and write a known orientation into stock physics. | One stock startup with the saved 250-update checkpoint | Observed 0°, 0°, and 180° for the three expected cases. The goal quaternion matched the raw actor observation columns. | The checks support goal wiring and scalar-first world-frame composition. They do not establish stock learning. |
| Full stock PPO, 8551063 | The original 250-update pilot may have been too short. Use upstream task and hyperparameters at the intended scale. | 8,192 environments, 16 decisions per update, 10,000 updates planned | Running. The intended budget is 1,310,720,000 decisions. | Compare native and fixed-goal outcomes at retained checkpoints. |
| Zero-goal stabilization, 8551053 | The frozen actor may induce drift on grasps that can passively hold. Compare controller modes on the same 128 training grasp IDs and simulator lanes. | 600 ticks per mode, 640 episodes | Initial target hold 126/128, zero increment 127/128, measured joint hold 86/128, PPO 60/128, PPO then hold 94/128. | The original commanded targets retained orientation on most initial grasps. The actor materially lowered terminal retention. |
| Local MPC zero-goal subset, 8551120 | Active correction may help on difficult initial grasps. Compare local MPC, original target hold, and PPO on the first eight grasps from the larger panel. | 600 ticks per episode | Submitted | The large-panel passive result prioritizes post-rotation stability over fitting a 0° stabilizer. |
| Reset-by-simulator-use pilot, 8551122 | Divergence may depend on reset API, prior simulator use, or their interaction. Cross both factors with the same windows and lane assignments. | 122 windows per cell, measured at 1, 2, 10 and 40 physical ticks | The first fresh/batched dry run accepted 110/122, 104/120, 80/119, and 59/107 reference-surviving windows at the corresponding horizons. The corrected four-cell run is submitted. | One cell alone cannot identify the responsible factor. Separate settling and full-episode tests remain open. |
| Negative-route demonstration collection, 8551121 | A low-budget teacher can provide trackable large-angle demonstrations. Collect from archived negative-route strict-reach handoffs at eight absolute goals. | 64 conditional trials, 160 additional ticks, 32 candidates and three refinements | One preflight shard ended within 5° on all eight negative-route 180° trials. Corrected eight-angle sweep submitted. | First-leg failures are outside this panel. The collection deliberately limits handoffs to first legs of at most 440 ticks, keeping each rollout inside the 600-tick total budget. |
| Continuation imitation, 8551124 | The same expanded physical action basis can transfer the MPC behavior to a small actor. Fit only terminal-success demonstrations. | 100 supervised epochs, with training-only normalization and a source-grasp split | Queued behind all eight collection jobs | Assess closed-loop terminal success from validation handoffs before critic warm-start or PPO. |

The first arrays ran inside an Apptainer environment that stripped Slurm's task index. Early shards therefore used their default conditions. The completed dry-run outputs remain available and do not count as distinct target or factorial cells. The batch launcher now explicitly forwards the index. [Stock evaluator audit](../runs/contact-hierarchy-8551048/audit.json) · [0° episode outcomes](../runs/contact-hierarchy-8551053/stability.json) · [0° raw traces](../runs/contact-hierarchy-8551053/traces.pt) · [Fresh/batched dry run](../runs/contact-hierarchy-8551090/factorial.json) · [180° preflight](../runs/contact-hierarchy-8551089/oracle.json)

Mean time within 5° was 98.7% under original target hold, 99.5% with zero increments, 67.6% under measured-position hold, 50.6% under PPO and 73.3% under PPO then hold. Original target hold and zero increments are equivalent at the command level. Their one-trial difference reflects a residual simulator or reset variation between runs. There were zero drops for Z0–Z2 and one each for Z3 and Z5. Separate matched post-rotation stabilization tests remain open.

Stock is a fresh run with the original seed. The saved runner restores model and optimizer weights, including observation normalization in the model state, but omits the live simulator state, random streams and explicit adaptive schedule position. The final fixed-target evaluation waits on 8551063. The paired native and fixed-goal checkpoint array 8551123 also waits on that job. Periodic upstream checkpoint names use zero-based update indices. At intermediate requested milestones, the evaluator uses the exact completed-update count if saved and otherwise uses the following checkpoint at the upstream save boundary. Native and fixed-goal results remain separate.

The targeted imitation pilot uses archived strict-reach handoffs and the existing privileged policy observations. It records the pre-action observation and MPC basis action at each decision, plus tick-level joint targets, object state and contacts. The student directly applies the teacher's expanded absolute basis. The pilot does not yet include handoffs at multiple acquisition stages, a new continuous rotation representation, complete next-observation and reward-component tuples, critic warm-start or continuation PPO. R×R motivates keeping imitation, valid reset states and planning transitions separate. Its imitation pretraining also fits the value function from clone rollouts before joint RL. That step is downstream of the closed-loop BC result here. [R×R methods](https://arxiv.org/html/2401.15484#S5.SS2) · [Time Limits in Reinforcement Learning](https://arxiv.org/html/1712.00378) · [DeXtreme source](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/docs/dextreme.md)

### Completed follow-up pilots

- Negative-route MPC finished 60/64 conditional trials at tick 160. For absolute targets −105°, −120°, −135°, −150°, −160°, −170°, −175°, and the negative route to 180°, terminal counts were 8, 8, 8, 8, 7, 7, 6, and 8 out of eight. The same eight selected training grasps were reused across targets.
- The clone trained on the successful demonstrations scored 0/80 terminal successes on disjoint validation handoffs, with two strict reaches and 34 drops. Its final supervised action MSE on the grasp-disjoint demonstration split was 0.0131 in the MPC action basis. These outcomes warrant diagnosing physical divergence before critic pretraining or PPO. [BC results](../runs/contact-hierarchy-8551124/bc.json)
- In the eight-grasp 0° subset, original target holding and local MPC both finished 8/8. Frozen PPO finished 2/8. This supports using passive holding as the initial-grasp baseline. [Subset results](../runs/contact-hierarchy-8551120/stability.json)
- The factorial pilot gave identical acceptance counts for both reset APIs within each simulator-use condition. At 10 ticks, acceptance was 80/119 for a fresh simulator and 74/119 after prior use. At 40 ticks, it was 59/107 versus 57/107. Denominators are reference-surviving windows. These counts apply to this paired pilot and do not establish equivalence across all states. [Fresh lane reset](../runs/contact-hierarchy-8551246/factorial.json) · [Used lane reset](../runs/contact-hierarchy-8551122/factorial.json)

### Current training and evaluation status

Snapshot taken November 24, 2026, around 2:58 a.m. Eastern. The active training run uses one RTX A4000. Slurm showed about 30 minutes elapsed.

| Job | Status | Latest verified progress |
|---|---|---|
| 8551063, full stock PPO | Running | Completed update index 786, equivalent to 787 of 10,000 updates and 103,153,664 environment decisions. The latest available periodic checkpoint was `model_750.pt`. The trainer estimated 5 h 41 min remaining. |
| 8551123, paired stock checkpoint evaluations | Queued | Fourteen tasks covering native and fixed-goal evaluation at seven checkpoint milestones. The array waits for the training job to exit. |
| 8551104, final stock fixed-goal evaluation | Queued | Higher-repeat evaluation of the final stock checkpoint. It waits for the training job and checks that the final model exists. |
| 8551124, continuation behavior cloning | Completed | 100 supervised epochs and 80 closed-loop validation rollouts. No continuation PPO, critic pretraining, or other training job was active at the snapshot. |

Stock's latest reported mean consecutive-success metric was 0.9166, compared with 0.0284 at the end of the 250-update pilot. This measures performance under stock training's native tolerance and resampled goals. The 5° fixed-goal terminal evaluations are still pending. The run remains on the original stock task at 8,192 environments and 16 decisions per environment per update. [Full-scale stock training log](../logs/contact-hierarchy-8551063.log)

### Continuation training details and interpretation

The clone was a goal-conditioned ELU MLP with hidden widths of 256, 256, and 128 and a tanh output in the same 16-dimensional expanded absolute action basis used by the expert. It used AdamW at 0.0003, 256-decision minibatches, mean squared action error, and 100 epochs. Normalization statistics came only from the training partition. The 60 successful demonstrations comprised 47 training trajectories from six source grasps and 13 supervised holdout trajectories from two other source grasps. The physical evaluation used a separate validation grasp bank with ten source grasps and eight goals each.

| BC epoch | Training action MSE | Grasp-disjoint action MSE |
|---:|---:|---:|
| 1 | 0.037778 | 0.052982 |
| 10 | 0.002774 | 0.018436 |
| 25 | 0.001625 | 0.014321 |
| 50 | 0.001128 | 0.013680 |
| 100 | 0.000792 | 0.013102 |

The final actor reached within 5° for three consecutive decisions on 2/80 trials, finished within 5° on 0/80, and dropped in 34/80. The supervision gap and failed closed-loop transfer motivate comparing teacher and student commands, contact changes, and matched physical rollouts on the same handoffs. The teacher's 60/64 was measured on eight selected training grasps, so this experiment cannot attribute the entire performance gap to imitation error alone. [BC implementation](../scripts/contact_hierarchy/continuation_bc.py) · [Full BC results](../runs/contact-hierarchy-8551124/bc.json)

### Full restoration factorial

Each of the four cells used the same 122 recorded windows. Fresh cells started from a newly initialized simulator. Previously used cells ran a 40-tick warm-up replay and reset before the measured replay. The criteria are up to 5° object orientation error, 5 mm object position error, 0.08 rad RMS joint error, matching finger masks, and survival. The reference-surviving denominator shrinks over time.

| Simulator use | Restore API | 1 tick | 2 ticks | 10 ticks | 40 ticks |
|---|---|---:|---:|---:|---:|
| Fresh | Batched | 110/122 | 104/120 | 80/119 | 59/107 |
| Fresh | Lane | 110/122 | 104/120 | 80/119 | 59/107 |
| Previously used | Batched | 113/122 | 102/120 | 74/119 | 57/107 |
| Previously used | Lane | 113/122 | 102/120 | 74/119 | 57/107 |

Prior use changed aggregate replay acceptance slightly in this pilot. The largest difference was across replay horizons. Separate settling experiments and factorial replay of complete continuations remain open. [Fresh batched](../runs/contact-hierarchy-8551227/factorial.json) · [Fresh lane](../runs/contact-hierarchy-8551246/factorial.json) · [Used batched](../runs/contact-hierarchy-8551262/factorial.json) · [Used lane](../runs/contact-hierarchy-8551122/factorial.json)

### Checkpoint evaluations during training

The upstream stock configuration writes a periodic checkpoint every 250 zero-based update indices and a final checkpoint at index 9,999. The live run retained the upstream schedule. All seven saved checkpoints through index 1,500 were queued for evaluation while training continues (8552068). Each checkpoint receives both the native and fixed-goal protocols, using the same seed and 176 trials per protocol. The fixed-goal panel covers 22 goals, with eight trials per goal. It reports strict reach, terminal success, and worst tested angle separately. Index 1,500 represents 1,501 completed updates and 196,739,072 environment decisions. The training log records exact completed-update counts separately from the zero-based checkpoint filenames.

The native training metric at the exact 250, 500, 750, 1,000, 1,250, and 1,500 update marks was 0.0284, 0.3130, 0.8346, 1.6921, 2.3280, and 3.0280, respectively. It reflects the original task's resampled goals and native tolerance. The native and fixed-goal checkpoint evaluations provide separate evidence about acquisition and 5° retention at those scales. The scaling summary starts with the native training curve and adds fixed-goal and native evaluation outcomes when those jobs finish. [Scaling plot](../runs/contact-hierarchy-8551063/checkpoint-scaling.png) · [Checkpoint metrics](../runs/contact-hierarchy-8551063/checkpoint-scaling.csv)
