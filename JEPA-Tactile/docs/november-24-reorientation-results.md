# Tactile-JEPA reorientation experiments and results

November 24, 2026

The full-scale stock Allegro PPO baseline learned to turn the cube toward large fixed goals. On its final 352-trial evaluation, **77.0%** of trials reached the target within 5° for three consecutive control steps, and **15.3%** were within 5° at the deadline. On the project’s separate 72-angle cuboid benchmark, a frozen ±90° policy finished **45.3%** of trials successfully, with zero terminal successes at 14 angles. Starting from selected negative-route handoffs, simulator MPC completed **60/64** large-angle continuations. The actor trained to imitate those demonstrations finished **0/80** trials successfully on disjoint validation handoffs. Together, these experiments identify terminal stabilization and the transfer of large-angle continuations as remaining gaps. [Stock evaluation](../runs/contact-hierarchy-8551104/evaluation.json) · [Dense sweep](../runs/contact-hierarchy-8546980/evaluation.json) · [Continuation experiments](contact-aware-hierarchy-execution.md)

## Evaluation protocols

A **physical control tick** is one step at 30 Hz, or about 33 ms. In the stock evaluator, the policy issues a command each tick. In the dense project benchmark, it issues a command every two ticks. Both fixed-goal tests compose the requested world-Y rotation with the measured starting orientation and score full 3D angular error. The axis specifies the goal orientation. The controller can take any physical path to it. [Stock evaluator](../scripts/contact_hierarchy/stock_evaluate.py) · [Dense evaluator](../scripts/contact_hierarchy/evaluate.py)

| Protocol | Setup | Outcome |
|---|---|---|
| Native stock | Stock cube, resampled goals, 0.2 rad (about 11.5°) native tolerance | Goals reached per episode |
| Fixed-goal stock | Stock cube, 22 relative goals, native termination rules, 50-, 160-, and 298-tick snapshots | Strict reach and terminal success within 5° |
| Dense project validation | Fixed-wrist Allegro, asymmetric cuboid, 72 goals spaced every 5° from −175° to +180°, 10 validation grasps with two repeats per angle | Strict reach and terminal success within 5°, with a 10 cm excursion limit |
| Continuation tests | Saved first-leg handoffs, route and target specified by the trial | Success conditional on starting at the handoff |

**Strict reach** requires three consecutive policy decisions within 5° before termination. **Terminal success** checks whether the object is within 5° at the reporting tick and the trial is still eligible. The fixed stock evaluator continues to apply the same goal after acquisition to test whether the controller can keep or recover the pose. Its 298-tick cutoff is two ticks before the stock episode limit and corresponds to 9.93 seconds. The project’s qualification target is at least 95% terminal success separately at every angle of the dense 600-tick sweep. Differences in object, reset distribution, horizon, and termination rules limit comparisons across the protocols. [Protocol and grasp splits](contact-aware-hierarchy-execution.md) · [Stock evaluator](../scripts/contact_hierarchy/stock_evaluate.py)

## Full-scale stock PPO baseline

The baseline used the upstream Isaac Lab Allegro task and RSL-RL configuration, training seed 2501, 8,192 environments, and 16 decisions per environment per update. The final saved checkpoint followed **10,000 updates and 1,310,720,000 environment decisions**. The trainer log reports the final update and training time before Slurm recorded a time-limit cancellation. The final checkpoint was available and evaluated. [Training provenance](../runs/contact-hierarchy-8551063/provenance.json) · [Training log](../logs/contact-hierarchy-8551063.log)

### Progress through training

The checkpoint panel used evaluation seed 2502 and eight trials per angle. The figures below are counts out of 176. The training graph shows value-function and surrogate losses with 100-update smoothing, plus the native training metric. The validation error curve uses the mean of each rollout’s minimum angular error. It measures closest approach. PPO validation loss was unavailable in the logs. [Training and validation curves](../runs/contact-hierarchy-8551063/training-validation-curves.png)

| Completed updates | Strict reach by tick 298 | Terminal within 5° |
|---:|---:|---:|
| 1 | 0 | 0 |
| 251 | 5 | 2 |
| 501 | 13 | 1 |
| 751 | 23 | 1 |
| 1,001 | 32 | 4 |
| 1,251 | 53 | 5 |
| 1,501 | 48 | 2 |
| 2,501 | 63 | 10 |
| 5,001 | 119 | 17 |
| 7,501 | 128 | 27 |
| 10,000 | 126 | 26 |

The mean closest error fell from **94.7° to 1.2°**, while terminal success peaked at **27/176 (15.3%)** at 7,501 updates and ended at **26/176 (14.8%)**. The final checkpoint averaged **14.9 goals per episode** on 176 native stock trials with resampled goals and the wider tolerance. This native score measures repeated acquisition under the training task. [Early checkpoint data](../runs/contact-hierarchy-8551063/checkpoint-scaling.csv) · [7,501-update panel](../runs/contact-hierarchy-8559832/evaluation.json) · [Final 176-trial panel](../runs/contact-hierarchy-8559847/evaluation.json) · [Native evaluation](../runs/contact-hierarchy-8551123/native.json)

### Final checkpoint with 16 trials per angle

| Reporting tick | Strict reach by tick | Terminal success | Native terminations by tick |
|---:|---:|---:|---:|
| 50 | 69/352 (19.6%) | 62/352 (17.6%) | 1/352 |
| 160 | 207/352 (58.8%) | 54/352 (15.3%) | 4/352 |
| 298 | 271/352 (77.0%) | 54/352 (15.3%) | 5/352 |

Strict reaches accumulated after tick 50, while the share ending in tolerance stayed near 15%. Native terminations were rare, accounting for 5 of the 298-tick outcomes. Every tested angle had at least one terminal success in the 352-trial panel. The minimum was 1/16. [Final stock evaluation](../runs/contact-hierarchy-8551104/evaluation.json)

| World-Y goal | Strict reach by tick 298 | Terminal at tick 298 |
|---:|---:|---:|
| −175° | 11/16 | 1/16 |
| −170° | 12/16 | 5/16 |
| −160° | 13/16 | 2/16 |
| −150° | 16/16 | 4/16 |
| −135° | 8/16 | 1/16 |
| −120° | 9/16 | 1/16 |
| +120° | 13/16 | 1/16 |
| +135° | 8/16 | 2/16 |
| +150° | 10/16 | 2/16 |
| +160° | 11/16 | 3/16 |
| +170° | 12/16 | 4/16 |
| +175° | 15/16 | 3/16 |
| +180° | 13/16 | 2/16 |

The side-by-side +180° video uses two selected trials from a rerun of the same 352-trial protocol. The successful trial finished at **2.37°** error. The failed trial came within **0.96°** at tick 270 and finished at **16.72°**. The video renders the measured simulator poses at 2× speed and plots error against the 5° threshold. [Rollout video](../runs/contact-hierarchy-8563812/stock-allegro-ppo-180deg.mp4) · [Trial metadata](../runs/contact-hierarchy-8563812/video-metadata.json)

## Dense validation of the frozen ±90° policy

The privileged rotation skill was frozen at its qualified checkpoint and evaluated on 1,440 trials across the project’s 72 angles. Each per-angle denominator of 20 uses two repeats on each of ten validation grasps. The held-out test grasps were reserved for later qualification. [Dense validation protocol](contact-aware-hierarchy-execution.md#locked-dense-validation)

| Physical ticks | Strict reach by tick | Terminal success | Drops by tick |
|---:|---:|---:|---:|
| 50 | 844/1,440 | 708/1,440 | 31/1,440 |
| 160 | 918/1,440 | 671/1,440 | 72/1,440 |
| 600 | 935/1,440 | 653/1,440 | 88/1,440 |

At 600 ticks, **14/72 angles** had zero terminal successes. The policy finished **19/20 at −90°** and **11/20 at +90°**. At −120° it finished **16/20**, compared with **3/20 at +120°**. At −150°, +150°, and +180° it finished **1/20, 0/20, and 0/20**, respectively. The largest tested rotations and the positive route were the highest-priority gaps in this benchmark. [Dense raw evaluation](../runs/contact-hierarchy-8546980/evaluation.json) · [Per-angle and coverage plots](../runs/contact-hierarchy-8546980/validation-and-coverage.png)

## Large-angle continuations and replay

### MPC and learned continuation from actual handoffs

The first oracle check started from actual ±90° handoffs and targeted the same final 180° orientation by the two routes. With up to 600 additional ticks, physical MPC succeeded on **16/19 negative-route** and **4/17 positive-route** handoffs. The frozen policy achieved **0/36** from those states. A separate continuation PPO actor finished **6/36**, all on the negative route. These results establish that the final pose was physically attainable from some handoffs, especially on the negative route. Each score is conditional on acquiring the handoff. [Privileged rotation follow-up](privileged-rotation-skill-ppo.md#second-leg-follow-up) · [Oracle raw results](../runs/rotation-followup-8544347/oracle.json)

A subsequent collection reused eight selected training grasps per goal. It allowed 160 additional ticks after a first leg of at most 440 ticks and used MPC with 32 candidates and three refinements. The teacher finished **60/64** trials from −105° through the negative route to 180°. The successful demonstrations were split by source grasp into 47 training and 13 supervised holdout trajectories. After 100 epochs, the clone’s action MSE was **0.000792 on training demonstrations** and **0.013102 on held-out demonstrations**. In closed loop on 80 disjoint validation handoffs, it achieved **2 strict reaches, 0 terminal successes, and 34 drops**. The teacher’s selected training panel and the student’s validation panel confound grasp difficulty with controller differences. [Collection and imitation protocol](contact-aware-hierarchy-execution.md#completed-follow-up-pilots) · [Behavior cloning results](../runs/contact-hierarchy-8551124/bc.json)

### Replay reliability

The training-only graph pilot verified **842/1,112** short transitions. Acceptance was **176/356 (49.4%)** where the endpoint finger-contact mask changed and **666/756 (88.1%)** where it stayed the same. Accepted edges contained zero complete verified trajectories to 150° or 180° in either direction. The pilot only connects successive edges along each archived trajectory, and its endpoint check can miss temporary contact changes inside an edge. [Replay graph data](../runs/contact-hierarchy-8546995/graph.json)

A later replay expansion checked contact switches anywhere in the recorded segment. It accepted **17/54** segments with a switch and **128/143** without one. In that expansion, four negative-route 180° continuations succeeded during MPC collection and two succeeded on uninterrupted replay. A separate 122-window factorial found identical aggregate acceptance for batched and lane restore within each simulator-use condition. At 40 ticks, **59/107** reference-surviving windows passed in a fresh simulator and **57/107** after prior use. The observed loss of replay fidelity with horizon and contact changes limits how strongly short accepted edges support full continuations. [Replay expansion](../runs/contact-hierarchy-8547194/verification.json) · [Fresh simulator](../runs/contact-hierarchy-8551246/factorial.json) · [Previously used simulator](../runs/contact-hierarchy-8551122/factorial.json)

### 0° stabilization control

On 128 initial training grasps, retaining the initial joint targets finished **126/128**, zero increments finished **127/128**, and continued PPO finished **60/128**. Applying PPO and then holding finished **94/128**. In the eight-grasp subset, local MPC and initial target holding both finished **8/8**, while frozen PPO finished **2/8**. These checks show that the original grasp often holds when left at its initial setpoint. The post-rotation results involve different contact states. [Full stabilization panel](../runs/contact-hierarchy-8551053/stability.json) · [Local MPC subset](../runs/contact-hierarchy-8551120/stability.json)

## Scope of the results

Stock PPO provides a large-scale baseline for acquiring orientation, including ±120° and 180°. The dense benchmark locates the project policy’s failures across the full angle range. The continuation results demonstrate physical feasibility on selected handoffs and show that the trained clone failed to retain that capability on validation grasps. The fixed-goal stock results come from one training seed, and the dense sweep uses repeated rollouts on a small grasp bank. The 95%-at-every-angle qualification remains open.

The new runs evaluate stock PPO and privileged control. The preceding tactile-only result remains **71.1%** on ±15° and ±30° validation goals. The pose-aware learned planner previously achieved **139/300 (46.3%)** with its default configuration on its own coarse wide-angle panel. Those results cover separate protocols. [Earlier tactile-JEPA methods and results](tactile-jepa-reorientation-methods-and-results.md)
