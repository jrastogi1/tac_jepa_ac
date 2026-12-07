# Tactile-JEPA Reorientation Methods and Results

November 23, 2026

The project has tested tactile encoders and latent planning, direct tactile policies, simulator-assisted experts and learned planners, RGB-based control, and POISE-style reinforcement learning. The strongest results solve different slices of the problem. The tactile-only policy that scored **71.1%** was evaluated on four ±15° and ±30° validation goals. On those same four angles, a pose-aware actor trained with MPC scaffolding reached **126/132 (95.5%)** in a separate evaluation. With world-Y goals through 180°, the strongest logged pose-aware learned-planner result was **142/300 (47.3%)** in an ablation with the drop cost disabled, with 78 drops. The strongest default configuration achieved **139/300 (46.3%)** with 44 drops. The four-GPU POISE continuation achieved **183/1,440 (12.7%)** on its 160-tick dense validation sweep with one drop. Reliable 180° performance and near-perfect coverage of the full sweep remain open. [Tactile PPO](autoresearch.md#cycle-5-longer-training-teacher-refinement-and-feedback-audit) · [MPC-scaffolded expert](mpc-scaffold-expert.md#y-axis-sweep-through-180) · [LeWM default](../runs/lewm-train-8507684/fresh-default/evaluation.json) · [LeWM ablation](../runs/lewm-train-8507684/fresh-no-drop-cost/evaluation.json) · [POISE dense results](../runs/poise-sweep-8514404/validation/evaluation.jsonl)

## Task and evaluation

The core task starts with an asymmetric cuboid already grasped by a fixed-wrist Allegro hand. A typical Isaac Lab trial applies 50 physical control ticks at 30 Hz. In the later pose-aware trials, the controller chooses 25 commands at 15 Hz and holds each for two physical ticks. Success requires **at most 5° final full-quaternion error** and **no excursion of 10 cm or more** from the initial object position. Pose targets are relative to the reset. A requested world-Y rotation fixes the axis of the target but leaves the hand free to take any physical path to it. A +180° and −180° rotation about Y specify the same final orientation. [Task definition](reorientation-experiment.md) · [Pose-aware benchmark](lewm-reorientation.md#success-criterion-and-teacher)

| Panel | What was varied | What the score measures |
|---|---|---|
| Early tactile and small-angle PPO | Initially a nominal small-angle task, later +15°, −15°, +30°, −30° | Early fixed goals, action ranking, and physical rollouts. Later signed-goal results use the explicitly named four-goal panel. |
| Coarse world-Y LeWM | ±15°, ±30°, ±45°, ±60°, ±90°, ±120°, ±150°, 180° | 300 validation episodes, 10 grasps and two repeats per target. Default and fresh repeats use the same goal grid. |
| Dense world-Y | −175° through +180° in 5° increments, including 0° | 1,440 validation episodes with 20 per angle. POISE is scored at 50 and 160 ticks. The final dense held-out checks are gated on validation. |
| Native Isaac Gym arbitrary-axis | Principal axes, oblique axes, Haar-uniform rotations and near-identity goals, depending on study | 854 episodes for the first native LeWM study, 952 for the later RGB studies, and 1,736 for expanded privileged PPO. |

A tactile-only actor receives normal contact-force history, previous commands and the requested relative goal. Simulator pose can still supervise imitation labels, rewards and a training-only critic. A pose-aware actor or planner receives measured pose directly. A visual LeWM actor sees rendered RGB observations and a goal image. Privileged RGB PPO additionally receives simulator state. These input distinctions matter when interpreting scores and porting policies to a real hand. An online physical MPC teacher also searches alternative actions in a separate simulator during control. Its score measures the teacher under that planning budget. A policy-only score measures what the trained actor can execute without that search. [Tactile actor inputs](autoresearch.md#cycle-4-online-tactile-policy-plus-jepa) · [Visual controller protocol](../../tac_jepa_ac-integration/JEPA-Tactile/docs/lewm-vision-reorientation.md) · [Physical MPC](mpc-scaffold-expert.md)

## Early tactile representation and planning experiments

### Shared dataset and encoder controls

The controlled tactile benchmark used 20,000 training, 4,000 validation and 4,000 test transitions. It reused physics, dynamics training and planning budgets across raw tactile, random features, autoencoding, masked autoencoding, JEPA and shuffled-action controls. The learned encoders shared a 32-dimensional interface. JEPA predicts an embedding, while the reconstruction controls predict observed signals. The downstream dynamics and CEM controller consume the chosen representation. Ranking evaluates the order assigned to shared physical candidates. Regret is the loss in physical outcome from selecting a worse candidate. Closed-loop success scores the entire executed rollout. [Shared experiment protocol](reorientation-experiment.md) · [Full 72-model results](reorientation-results.md)

| Representation | Ranking Spearman | Regret | Ordinary control success | Supervised-goal control success |
|---|---:|---:|---:|---:|
| Raw tactile | 0.182 | 3.74° | 0.0% | 2.7% |
| Random encoder | 0.287 | 2.80° | 2.0% | 2.0% |
| Autoencoder | 0.170 | 4.01° | 0.0% | 2.7% |
| Masked autoencoder | 0.180 | 3.29° | 4.7% | 4.7% |
| JEPA | 0.166 | 3.86° | 0.7% | 0.7% |
| Shuffled-action JEPA | −0.220 | 4.78° | 0.0% | 0.7% |

Adding the executed action to one-step JEPA pretraining improved ranking in the temporal comparison. Action-conditioned one-step JEPA reached **0.291 Spearman, 3.05° regret, and 6.7% physical success**. Multi-horizon JEPA at steps 1, 3 and 5 reached **0.180, 4.08°, and 4.7%**. Shuffling the actions for multi-horizon pretraining yielded **0.164, 3.92°, and 4.0%**. The same comparison gave **2.0%** for reused original JEPA and **8.7%** for MAE. Reported baseline percentages vary by evaluator and panel. [Temporal ablation](action-temporal-jepa-results.md)

### Longer training, counterfactuals and oracle checks

The 3,000-update comparison continued the original summed multi-step loss and separately trained a fresh averaged-loss model. The fresh averaged model reduced the five-step prediction-to-persistence MSE ratio to **0.624**, versus **0.683** for the summed model. In the corresponding physical comparison, success was **9.33%** for the prior one-step action JEPA, **8.67%** for summed 3,000-update JEPA, and **4.00%** for averaged 3,000-update JEPA. Mean final errors were **15.18°, 23.32° and 25.69°**, respectively. A one-step action-shuffle control scored **4.0%** versus **9.3%** with correct conditioning. The paired interval for the latter success difference included zero. [3,000-update training](multistep-jepa-3000-results.md) · [Physical evaluation](multistep-physical-results.md) · [Causal and oracle comparisons](causal-planning-results.md)

The five-step planner retrained dynamics on a matched 20,000 transitions and used 64 candidates, three CEM iterations and eight elites. Separate oracle runs replaced predicted future tactile values or supplied measured angular outcomes. Actual-future tactile ranking could improve while closed-loop success remained zero in that branch-and-execute diagnostic. The one-step angular oracle reached **55.6%** on its panel, showing how much of the failure lay in the tactile goal objective and action ranking. The five-step angular oracle reached **11.1%** in that particular protocol, despite reducing mean error. [Five-step and oracle results](causal-planning-results.md)

The supervised diagnostic work trained frozen-representation orientation probes, angular goal-cost heads, and contact/slip/instability heads. The nominal nonlinear probe had **13.03°** mean error for original JEPA and **12.94°** for raw tactile. With one unseen larger cuboid these rose to **20.43°** and **22.85°**, respectively. A learned orientation head improved offline angular error but reduced continuous control success from **10.7%** to **7.3%** in the primary comparison. Event heads improved average precision for instability from **0.11 to 0.36** and tangential slip from **0.08 to 0.26**. Those improvements did not establish a reliable learned retention-loss penalty. [All probe and event results](supervised-diagnostic-results.md)

## Task-progress planning and tactile-only policies

### Learned progress, macro-actions and imitation

The progress experiment corrected a branch-history bug: restoring a physical snapshot cleared tactile history, so branches now receive the genuinely recorded pre-branch history. Models then predict actual reduction in angular error from the tactile prefix, executed commands, explicit goal and candidate action prefix. This target gives the planner task information through supervised training. It also allows an action-and-goal-only control to test how much performance derives from sensor observations. [History correction](branch-history-erratum.md) · [Progress protocol](reorientation-progress-protocol.md)

| Progress planner | Horizon 1, risk 5 | Horizon 3, risk 5 | Horizon 5, risk 5 | Horizon 5, no risk penalty |
|---|---:|---:|---:|---:|
| Original JEPA | 16.7% | 33.3% | **55.3%** | 42.0% |
| Action-conditioned one-step JEPA | 16.7% | 31.3% | **51.3%** | 49.3% |
| MAE | 21.3% | 41.3% | 24.0% | 12.7% |
| Raw tactile | 16.7% | 33.3% | 28.7% | 14.0% |
| Random encoder | 16.0% | 26.7% | 35.3% | 28.7% |
| JEPA with full recurrent memory | 18.0% | 28.0% | 42.7% | 33.3% |

The best original and action-conditioned JEPA variants had **0.7%** and **1.3%** drops with the five-step risk penalty. The action/goal-only control reached **28.7%** at horizon five without a risk penalty. Recurrent memory improved signed-angle readout in an offline probe, with **0.740°** error for a current-feature-plus-command model versus **1.178°** for current JEPA, but did not consistently improve physical regret or continuous success. [Full progress-control table](reorientation-progress-results.md#phase-4-continuous-closed-loop-control)

Small behavior-cloning fits used 4, 8 or 19 training demonstrations. Success at these three counts was **17.3%, 51.3%, 29.3%** for action JEPA, **16.0%, 58.7%, 42.7%** for MAE, and **16.0%, 56.0%, 46.7%** for raw tactile. The nonmonotonic changes reflect sensitivity to selected demonstrations. Correction labels applied to the 19-demo controllers changed success to **21.3%, 40.7%, and 39.3%**, respectively. Some angular errors fell despite the lower success rate. [Imitation and corrections](reorientation-progress-results.md#phase-5-reference-bc-subset-sensitivity-and-corrections)

### Tactile autoresearch and the 71% checkpoint

The early rotation-belief models predicted reset-relative SO(3) pose and retention from force embeddings and command history. The first offline GRU ran for 3,000 updates and evaluated a five-step CEM planner. Success at +15°, −15°, +30°, −30° was **10.0%, 33.3%, 0%, 0%**. A 6,000-update extended-path version increased training-state coverage and tested a sampled action library as well as CEM. The ±30° results stayed at zero. Increasing synergy amplitude and broadening physical teacher search improved reachability on training grasps. The terminal-target replication also compared window and endpoint targets, absolute and residual prediction, and shuffled actions across three seeds. [Autoresearch methods](autoresearch.md) · [Per-policy, per-goal results](autoresearch-results.md)

The online actor moved to a 128-dimensional causal GRU, contact forces, past commands, and a signed goal, with a privileged critic during training. One-step PPO finished at **4.7%** with the JEPA auxiliary and **7.8%** without it after **1.28 million transitions**. Holding actions for five physical steps and cloning training-only teacher decisions improved the starting policy. The first macro clone started at **50.0%, 78.1%, 0%, 0%** on the four signed goals. The anchored version reduced exploration variance and retained teacher replay during PPO updates. Its first 200-iteration run peaked at **48.4%** pooled validation. [Online PPO and macro control](autoresearch.md#cycle-4-online-tactile-policy-plus-jepa)

| Continued or forked tactile policy | Result |
|---|---|
| Anchored macro PPO, iteration 550 | **71.1%** pooled. Per-goal rates **84.4%, 93.8%, 43.8%, 62.5%** at +15°, −15°, +30°, −30°. Zero drops in that evaluation. |
| Frozen iteration-550 weights | **71.9%** in an additional replay. In the later matched-reset comparison the reference and an unmodified repeat scored **68.3% and 70.8%**. |
| Original continued run, iteration 1,000 | **57.8%**, below its preserved checkpoint at 550. |
| 200-iteration forks from the same checkpoint | Final training-validation **60.2%** with continued auxiliary JEPA, **64.8%** with no auxiliary, and **60.2%** with corrective replay. Matched-reset scores were **52.5%, 59.2%, and 55.8%**, respectively. |
| Goal-independent encoder JEPA | **39.8%** pooled final validation. The one-step prediction-to-persistence ratio was **0.999**. |
| Goal-independent memory JEPA | The recorded end-of-budget per-goal rates were **43.8%, 71.9%, 6.2%, 15.6%**, or about **34.4%** pooled. |

The 71% policy is the principal high-scoring **tactile-only** controller in this archive. It used one training seed, repeated selection on the same validation grasps, and small signed rotations. The difficult +30° target stayed below the prospective per-goal gate. The bypassed or altered auxiliary objectives did not improve the frozen reference in matched replay. [Iteration-550 experiment](autoresearch.md#cycle-5-longer-training-teacher-refinement-and-feedback-audit) · [Matched-reset forks](autoresearch.md#cycle-6-corrective-labels-and-a-matched-online-auxiliary-comparison) · [All autoresearch variants](autoresearch-results.md)

## Frozen tactile encoders under sensor and friction shifts

The contact-JEPA study matched policies, teacher labels, data, interactions, and validation grasps. The policy receives tactile histories, self-issued commands and an explicit goal. The encoder is frozen during policy training. The imitation-only study trained **18 policies** across six arms and three seeds. Nominal success was **3.6%** for endpoint JEPA, **3.9%** for contact-masked JEPA, **2.8%** for sensor-invariant JEPA, **3.6%** for shuffled-action JEPA, **3.1%** for predictive reconstruction and **3.6%** for random features. [All imitation-only results and corruption breakdowns](contact-jepa-results.md)

Four arms subsequently each received 640,000 online training transitions per seed. Sensor evaluation applies gain, missing channels, delay and noise. The friction panel varies actual simulation friction at 0.6 and 1.4. The small endpoint-JEPA leads over reconstruction had intervals spanning zero. [Online sensor evaluation](contact-jepa-online-results.md) · [Friction results](contact-jepa-friction-results.md) · [Study interpretation](contact-jepa-research.md)

| Frozen representation | Nominal | Sensor shifts | Friction shifts |
|---|---:|---:|---:|
| Endpoint JEPA | 35.3% | 34.2% | 29.2% |
| Contact-masked JEPA | 32.5% | 26.3% | 28.1% |
| Predictive reconstruction | 34.2% | 32.7% | 28.1% |
| Random features | 31.7% | 27.5% | 22.5% |

The clip study predicted complete non-overlapping ten-frame future tactile clips at steps 10 and 20. Controls used endpoint targets at the same horizons, short endpoint targets at 1, 3 and 5, reconstruction, and random features. All arms used matched temporal support. The original study used 750 updates for network fitting and 100 PPO iterations. The 2× study used **40,000 training transitions**, **3,680 imitation examples**, **1,500 fitting updates per stage**, and **200 PPO iterations**. The fixed-history pretraining encoder fed a goal-independent recurrent policy. [Formulation](contact-jepa-next-formulation.md) · [1× evaluation artifacts](../runs/contact-clip-8496162) · [2× evaluation artifacts](../runs/contact-clip-8498116)

| Arm | 1× nominal | 1× sensor | 1× friction | 2× nominal | 2× sensor | 2× friction |
|---|---:|---:|---:|---:|---:|---:|
| Future clips | 29.4% | 27.4% | 27.5% | 33.1% | 30.8% | 28.1% |
| Long endpoint | 35.3% | 33.3% | 27.2% | 38.6% | 34.0% | 31.4% |
| Short endpoint | 38.3% | 35.0% | 26.7% | **39.4%** | 31.9% | 28.3% |
| Predictive reconstruction | 35.0% | 32.3% | 28.2% | 35.6% | 31.8% | 29.2% |
| Random features | 32.2% | 28.5% | 27.2% | 36.1% | 31.0% | 27.5% |

The 2× transfer collection produced **168,000 transitions** across three cuboid/friction settings, including **120,000 training transitions**. It is a data asset. Held-out object-family or task-family policy transfer remains unevaluated. [Transfer datasets](../runs/contact-clip-transfer-8498117)

## Isaac Gym reproduction and arbitrary-axis policies

### Porting the original tactile policy

The frozen original PPO+JEPA checkpoint scored **5/132 (3.8%)** on the first native Isaac Gym held-out test and **13/128 (10.2%)** on its native validation evaluation. After finding a collision-configuration mismatch, the native reproduction regenerated grasps, data, an encoder, and imitation prefixes. Its native anchored continuation reached **59/168 (35.1%)**, and the native iteration-550 fork reached **78/168 (46.4%)**, both with zero drops on the regenerated held-out bank. The controlled factorial audit then showed that changing the grasp bank and changing the simulator each lowered the frozen original policy’s score. Its mean was **70.7%** in Isaac Lab on the original bank, **52.3%** in Isaac Lab on the regenerated bank, **53.9%** in native Gym on the original bank and **42.6%** in native Gym on the regenerated bank. [Frozen-policy port](../../tac_jepa_ac-integration/JEPA-Tactile/docs/ppo-jepa-isaacgym-evaluation.md) · [Native retraining](../../tac_jepa_ac-integration/JEPA-Tactile/docs/gym-equivalent-reproduction.md) · [Physics and reset audit](../../tac_jepa_ac-integration/JEPA-Tactile/docs/physics-cause-audit.md)

### Native tactile LeWM and imitation teachers

This native study used 61 rotations per grasp spanning principal axes, oblique axes and Haar-uniform targets. The two privileged teachers used PPO with pose inputs or pose plus joints. Four tactile GRU students consumed frozen LeWM embeddings and trained by behavior cloning or DAgger. Both teachers had **500 PPO iterations** over 64 environments. Students had **250 iterations** over 64 environments. DAgger decayed teacher intervention from 100% to 5%. A separate teacher warm-started from hindsight labels and did not satisfy the criterion to launch its DAgger student. The 854-case held-out results were as follows. [Native LeWM protocol](../../tac_jepa_ac-integration/JEPA-Tactile/docs/lewm-reorientation.md) · [Held-out episode summary](../../tac_jepa_ac-integration/JEPA-Tactile/runs/lewm-autoresearch-v1/full/heldout-results.json) · [Hindsight selection](../../tac_jepa_ac-integration/JEPA-Tactile/runs/lewm-autoresearch-v1/full/hindsight-decision.json)

| Native controller | Successes out of 854 |
|---|---:|
| Tactile LeWM CEM | 2 |
| Pose PPO teacher | 5 |
| Pose-plus-joints PPO teacher | 0 |
| Pose teacher → tactile BC | 2 |
| Pose teacher → tactile DAgger | 1 |
| Pose-plus-joints teacher → tactile BC | 3 |
| Pose-plus-joints teacher → tactile DAgger | 0 |
| Zero-action reference | 0 |

### RGB and RGB-plus-tactile

The visual actors use two synthetic 32×32 RGB cameras and two RGB renderings of the target pose. The fused actor also receives contact-force vectors. The six colored cuboid faces disambiguate orientation visually. The shared protocol uses 120 physical ticks, 24 decisions, a 20-dimensional action space, and 68 goals per grasp on 14 held-out grasps. PPO used **16,000 world-model updates**, **2,000 BC updates**, and **900 PPO iterations**. Visual MPC learned latent orientation and retention readouts, forecast up to six decisions, and searched 80 candidate sequences over four refinements. It could update its fit across eight 10,000-update stages, with new MPC trajectories collected on training grasps. [Visual PPO protocol](../../tac_jepa_ac-integration/JEPA-Tactile/docs/lewm-vision-reorientation.md) · [Visual MPC protocol](../../tac_jepa_ac-integration/JEPA-Tactile/docs/lewm-vision-mpc.md)

| Controller | RGB-only held-out | RGB plus tactile held-out |
|---|---:|---:|
| Visual LeWM + PPO | 7/952 (0.7%) | 12/952 (1.3%) |
| Visual LeWM + MPC | 3/952 (0.3%) | 10/952 (1.1%) |
| Visual LeWM + MPC, replay-verified demonstrations | — | 12/952 (1.3%) |

The verified-demonstration campaign sought 3,000 trajectories from training grasps. Each trajectory had to reproduce its success under an uninterrupted physical replay before entering the expert dataset. That filtering increased the quality of expert replay while the downstream planner still scored **12/952**. A separate evaluation connected with a 90° video attempt recorded **5/952** and showed a −90° trial ending **94.47°** from target. [Visual PPO logs](../../tac_jepa_ac-integration/JEPA-Tactile/runs/lewm-vision-v1) · [Visual MPC logs](../../tac_jepa_ac-integration/JEPA-Tactile/runs/lewm-visual-mpc-v1) · [Verified-demo result](../../tac_jepa_ac-integration/JEPA-Tactile/runs/lewm-verified-expert-v1/train/evaluation.jsonl) · [90° replay](../../tac_jepa_ac-integration/JEPA-Tactile/runs/lewm-90-video/replay-result.json)

Privileged RGB+tactile PPO trained a direct actor with simulator state as an additional input. The initial run scored **201/952 (21.1%)**. The expanded continuation increased rollout width from 128 to 512 environments and broadened the angle panel. Its selected actor scored **226/952 (23.7%)** on the original held-out panel and **407/1,736 (23.4%)** on the expanded one. The original panel has 24 decisions. The expanded continuation also changes the rollout horizon and goal sampling. [Privileged PPO method](../../tac_jepa_ac-integration/JEPA-Tactile/docs/privileged-ppo-expert.md) · [Original evaluation](../../tac_jepa_ac-integration/JEPA-Tactile/runs/privileged-ppo-expert-v1/train/evaluation.jsonl) · [Expanded evaluation](../../tac_jepa_ac-integration/JEPA-Tactile/runs/privileged-ppo-expert-xl/train/evaluation.jsonl)

## Physical MPC and actor-only distillation

Physical MPC uses a separate PhysX process to explore candidate commands from measured state. The scaffolded SAC actor trains from return-weighted behavior cloning and recorded-next-action Soft-SARSA, then continues online with ten critics, two randomly selected target critics, entropy tuning, and 30% demonstration replay. During online training, MPC guidance anneals to zero. The early 10 Hz four-synergy actor reached **81/132** in its training job’s final test and **92/132 (69.7%)** in a fresh replay, with zero drops in both. An expanded action interface adds twelve joint-level directions to the four synergies. The expanded actor alone reached **126/132 (95.5%)** on the original four angles, and scored zero at the evaluated magnitudes of 90° and above. [Scaffold and actor results](mpc-scaffold-expert.md)

The online teacher combines the actor proposal with a longer opening search, local joint corrections, physical finalist reranking, and settling. It reached **132/132** at ±15° and ±30°, with zero drops on the documented broader small-angle run. Extension to the hard angles yielded **320/363** across eleven new targets. On that benchmark examples include **33/33** at both 90° targets, **21/33** at +150°, **29/33** at −150°, and **15/33** at 180°. A separate matched LeWM validation grid gave **274/300**, with **14/20 at 180°**. The perfect small-angle teacher and the incomplete large-angle teacher therefore refer to different panels. [Small-angle MPC benchmark](mpc-scaffold-expert.md#joint-level-controller-with-online-mpc) · [Teacher wide-angle results](mpc-scaffold-expert.md#y-axis-sweep-through-180) · [Matched LeWM reference](lewm-reorientation.md#matched-simulator-validation)

## Pose-aware LeWM on world-Y goals

### Initial model, measured-pose repair and scaling

The original LeWM learned latent forward dynamics from MPC trajectories and used CEM to search action sequences. Its best matched training validation was **4/300**. The repaired model carries measured rotation and displacement in its state, predicts local pose increments, and learns action proposals along with the dynamics. Five-command recorded-sequence error fell from **32.28° to 4.80°**, but was **13.45°** from reset. The repaired checkpoint reached **89/300** during development and **75/300** in a fresh evaluation. Retrieved expert sequences yielded **77/300** in a fresh run. Proposal-only control scored **67/300**. A 3,600-update intervention pilot reached **87/300** versus **61/300** at equal updates with expert-only replay, and dropped more objects. [Core LeWM history and failure analysis](lewm-reorientation.md)

Four intermediate fits combined a ten-decision opening horizon, the learned local settling controller, and generic intervention data. They tested drop prediction, multiple learned sequence proposals, and additional targeted expert collection before the larger factorial runs. The following are checkpoint-selection scores from training validation. Each variant’s worst goal remained at zero.

| Intermediate configuration | Offline updates | Best development score |
|---|---:|---:|
| Settling and long opening | 4,800 | 85/300 |
| Settling, long opening and a learned drop head | 4,800 | 94/300 |
| Drop head plus learned sequence proposals | 4,800 | 97/300 |
| Drop head, sequence proposals and two targeted recovery collections | 6,000 | 91/300 |

[Settling run](../runs/lewm-train-8493816/settings.json) · [Drop-head run](../runs/lewm-train-8493815/progress.jsonl) · [Sequence-proposal run](../runs/lewm-train-8493854/progress.jsonl) · [Targeted expert continuation](../runs/lewm-train-8493869/progress.jsonl)

The expert-only variants learn from physical MPC commands. The additional intervention data replay a prefix and perturb commands to identify off-demonstration dynamics. Those perturbed commands provide prediction targets without imitation labels. The studies crossed 5- and 10-decision opening horizons with expert-only or expert-plus-intervention replay. Fresh evaluation compares the learned planner, holding the prior joint targets once inside tolerance, and switching to simulator MPC after first reaching tolerance. The third score includes online simulator search after crossing. [Training and evaluation entry point](../scripts/lewm_followup.sbatch)

| Scale | Opening | Replay | Learned planner | Hold after reaching | Simulator MPC after reaching |
|---|---:|---|---:|---:|---:|
| 1× | 5 | Expert | 68/300 | 44/300 | 90/300 |
| 1× | 5 | Expert + interventions | 88/300 | 63/300 | 113/300 |
| 1× | 10 | Expert | 47/300 | 33/300 | 69/300 |
| 1× | 10 | Expert + interventions | 80/300 | 68/300 | 110/300 |
| 2× | 5 | Expert | 76/300 | 59/300 | 98/300 |
| 2× | 5 | Expert + interventions | 111/300 | 76/300 | 132/300 |
| 2× | 10 | Expert | 65/300 | 50/300 | 86/300 |
| 2× | 10 | Expert + interventions | 89/300 | 66/300 | 117/300 |
| 3× | 5 | Expert | 73/300 | 50/300 | 94/300 |
| 3× | 5 | Expert + interventions | 112/300 | 68/300 | 137/300 |
| 3× | 10 | Expert | 74/300 | 50/300 | 102/300 |
| 3× | 10 | Expert + interventions | 98/300 | 58/300 | 127/300 |

The later 1× workflow used 4,106 expert episodes and 12,288 intervention episodes. The 2× workflow used 8,212 and 24,576. The 3× workflow reused the existing verified data and increased these to 12,318 and 36,864. Offline fit budgets were 6,000, 12,000 and 18,000 updates per variant. A useful distinction is the 2× best in-training score **119/300 (39.7%)** versus its fresh score **111/300 (37.0%)**. All scaled runs scored zero at 180° in fresh coarse validation. [1× strongest learned result](../runs/lewm-train-8496296/fresh-cem/evaluation.json) · [2× training log](../runs/lewm-train-8502502/progress.jsonl) · [2× fresh evaluation](../runs/lewm-train-8502502/fresh-cem/evaluation.json) · [3× fresh evaluation](../runs/lewm-train-8505508/fresh-cem/evaluation.json)

### Targeted recovery and explicit drop prediction

On the strongest 3× fresh learned run, the planner reached tolerance before dropping in **23/140** trials at 90° and above and dropped the object in **73/140**. Below 90°, the corresponding acquisition rate was **125/160**, with **97/160** terminal successes. That isolates two distinct control problems. The opening sequences need to produce large rotation while retaining the grasp. Once aligned, the controller must keep the object within tolerance. [3× acquisition and drop data](../runs/lewm-train-8505508/fresh-cem/evaluation.json)

The next study collected **112** regrasp and **96** settling trajectories from states reached by the learned planner, with simulator MPC taking over after varied prefixes or when the state warranted correction. Policy-prefix actions contribute to dynamics training. Only teacher decisions contribute imitation targets. The new model warm-started the prior weights, balanced replay toward large residuals, moving near-goal states and transitions near drops, and added a drop head and multiple learned sequence proposals. An alternate planner increased candidate diversity, allowed temporary regrasp error, discouraged off-axis swing and applied local settling corrections. [Regrasp collection](../runs/lewm-expert-8507590/collection.json) · [Settling collection](../runs/lewm-expert-8507591/collection.json) · [Recovery training script](../scripts/lewm_recovery_study.sbatch)

| Warm-started variant | Default success / 300 | Drops | ≥90° successes / 140 | Success / 300 with drop cost disabled | Drops with drop cost disabled |
|---|---:|---:|---:|---:|---:|
| Prior replay, risk and plan heads | 126 | 58 | 16 | 127 | 67 |
| Corrective data, 5-decision CEM | 136 | 45 | **28** | 129 | 76 |
| Corrective data, 5-decision recovery planner and settling | **139** | **44** | 19 | **142** | 78 |
| Corrective data, 10-decision opening and settling | 120 | 46 | 18 | 124 | 72 |

The dense sweep selected the **136/300** variant for its stronger large-angle results. It scored **546/1,440 (37.9%)** across 72 validation angles, with **1/20 at 180°**, four fully successful angles and 14 angles with zero successes. Seeding both opening directions lowered drops from **73 to 67** on a separate 140-trial near-180° panel. Both variants had zero successes there. The revised physical MPC teacher scored **272/300**, with two drops versus five for the earlier **274/300** reference. The gate for learned-policy self-training and the final held-out test remained closed. [Recovery sweep and checkpoint selection](../runs/lewm-recovery-sweep-8507653/selection.json) · [Dense validation](../runs/lewm-recovery-sweep-8507653/dense-validation/evaluation.json) · [Opening-direction ablation](../runs/lewm-opening-direction-8507695) · [Revised teacher](../runs/lewm-expert-8507592/progress.jsonl)

## POISE adaptation

POISE uses asymmetric PPO, feedback of palm-relative pose, incremental joint commands, diverse stable-grasp resets, an adaptive curriculum, and a wrench-based grasp-maintenance reward. Our adaptation uses the fixed Allegro palm and cuboid, three frames of measured joint and pose history, incremental commands for 16 joints and a critic with contact forces, contact locations and applied torques. The simulator provides pose. The goal is a world-Y orientation with the established retention condition. The grasp-cache pilot physically revalidated **192** additional reset states from 384 candidate MPC endpoints using a two-second hold. [POISE paper](https://arxiv.org/html/2609.13761v1) · [Our trainer](../scripts/train_poise_rotation.py) · [Verified reset-cache provenance](../runs/poise-grasps-8511497/provenance.json)

The architecture and training schedule were adapted. Our actor and critic use **256–256–128** ELU hidden layers. The paper reports **512–256–128**, 20 Hz policy commands, 400 decisions per episode, and 64,000 environments in its curriculum study. Our nominal training uses 15 Hz, 80 decisions, adherence within 5° for five decisions during training, and a mixture of successive and fixed targets in the warm-started schedule. We retained the **60/30/10** curriculum mix of frontier, exposed range and exact limit, with a **40%** promotion threshold and **10°** increments. The higher-performing pilots used a demonstration warm start in addition to PPO. Each full-run iteration collected 32 decisions per environment and used up to four gradient epochs with 2,048-sample minibatches on each worker. The actor and critic learning rates were 3e−5 and 3e−4. The KL target was 0.02. The nominal joint increment in the warm-started runs was 0.22 radians per unit action, inherited from the checkpoint. [Paper schedule](https://arxiv.org/html/2609.13761v1) · [Full-run settings](../runs/poise-8511715/settings.json)

### Pilot policies

The table reports results on the common 150-case panel. Where a pilot also tested ±5°, ±10° and ±20°, these extra angles are excluded from the table. From-scratch rows are best observed scores by horizon, which can occur at different checkpoints. Warm-start rows identify checkpoint timing.

| Pilot | Formulation | 50 ticks | 160 ticks |
|---|---|---:|---:|
| Adaptive PPO from scratch | Small frontier, adaptive goal expansion, original grasp bank | Best 3/150 | Best 2/150 |
| Uniform PPO from scratch | Full angle range from the start | Best 3/150 | Best 2/150 |
| Adaptive, expanded grasp bank | 192 additional verified restarts | Best 2/150 | Best 3/150 |
| Adaptive, expanded bank and larger exploration | Larger joint increments and higher action noise | 0/150 | 0/150 |
| MPC behavior clone | 2,304 successful trajectories, 57,600 converted transitions, 600 supervised updates | 25/150 | 20/150 |
| Clone + standard PPO | Adaptive PPO with a demonstration anchor | 24/150 → 0/150 | 19/150 → 0/150 |
| Clone + conservative PPO | Tenfold smaller actor learning rate, KL limit, reduced exploration and stronger demonstration anchor | 23/150 initially, 28/150 at iteration 45, 17/150 at iteration 180 | 18/150 initially, 12/150 at iteration 45, 13/150 at iteration 180 |
| Terminal reward continuation | Bonus at the deadline and a mix of short fixed-goal trials | 13/150 → 7/150 | 10/150 → 6/150 |

The MPC clone is the policy trained solely on successful demonstrations before PPO. The original warm-start job saved the clone before an error in the PPO demonstration loss. The corrected continuation completed, and the standard PPO settings lost the cloned behavior. Conservative PPO advanced the training frontier to **40°** and reduced drops, although longer-horizon terminal accuracy remained low. The simulator smoke test and the four-worker synchronization smoke test each used two PPO iterations. [Adaptive control](../runs/poise-8511485/evaluation.jsonl) · [Uniform control](../runs/poise-8511486/evaluation.jsonl) · [Diverse resets](../runs/poise-8511508/evaluation.jsonl) · [Exploration](../runs/poise-8511509/evaluation.jsonl) · [Clone](../runs/poise-8511529/evaluation.jsonl) · [Standard PPO](../runs/poise-8511556/evaluation.jsonl) · [Conservative PPO](../runs/poise-8511575/evaluation.jsonl) · [Terminal-reward pilot](../runs/poise-8511692/evaluation.jsonl)

### Full training and multi-GPU continuation

The first full run resumed conservative PPO and added **35.3 million decisions** across 512 environments. It took about **94 minutes**. Starting from the resumed 30° frontier, it progressed through 40°, 50°, 60°, 70° and 80°. The best raw coarse results were **31/150** at 50 ticks and **29/150** at 160 ticks, both at iteration 1,200. Checkpoint selection favored the worst-covered angles and retained iteration 400 for dense validation. The scheduled duration was adaptive by angle, with **973 iterations** spent at the final 80° frontier. [Training trace](../runs/poise-8511715/training.jsonl) · [Coarse evaluations](../runs/poise-8511715/evaluation.jsonl)

Four A4000 workers then resumed iteration 2,200 from the latest checkpoint, including its optimizer and 80° curriculum. They collected trajectories across **2,048 environments** while synchronizing gradients for a shared policy. The run added **209.7 million decisions** over 3,200 iterations in approximately **2 hours 24 minutes**. The curriculum reached **100°** and stalled there. The best raw coarse scores were **20/150** at 50 ticks and **25/150** at 160 ticks. The selected dense checkpoint was iteration 2,500. Final iteration 5,400 achieved **9/150** and **7/150**, respectively. This is another case where a later checkpoint performed worse than earlier ones. [Four-GPU settings](../runs/poise-8514403/settings.json) · [Four-GPU training](../runs/poise-8514403/training.jsonl) · [Coarse evaluations](../runs/poise-8514403/evaluation.jsonl)

| Selected policy | Dense 50-tick success | Dense 160-tick success | 160-tick drops | 180° success | Dense angles with zero 160-tick successes |
|---|---:|---:|---:|---:|---:|
| Single A4000 | 150/1,440 (10.4%) | 143/1,440 (9.9%) | 42 | 0/20 | 33/72 |
| Four-A4000 continuation | 164/1,440 (11.4%) | 183/1,440 (12.7%) | **1** | 0/20 | 48/72 |

The larger run simultaneously improved retention and concentrated successful behavior in fewer angles. The dense protocol required **at least 95% success at each angle** on the longer horizon to open the held-out test. Neither selected checkpoint qualified. [Single-GPU dense results](../runs/poise-sweep-8511716/validation/evaluation.jsonl) · [Four-GPU dense results](../runs/poise-sweep-8514404/validation/evaluation.jsonl) · [Qualification](../runs/poise-sweep-8514404/qualification.json)

## What the experiments establish

- **Small-angle in-hand rotation is feasible and can transfer into a learned actor.** Physical MPC reached 132/132, its strongest pose-aware SAC student reached 126/132 after online fine-tuning, and a tactile-only actor reached about 71% on its own four-goal validation panel. The tactile results were asymmetric across signs and target magnitudes.
- **Large-angle failures have both acquisition and settling components.** On broad LeWM evaluations many high-angle trials never came close to the target. At smaller angles many came within tolerance and drifted away. Targeted MPC corrections and drop prediction reduced both errors on the coarse panel. Tested retention and settling changes did not turn near-180° motions into reliable behavior.
- **Prediction quality and control success measure different things.** Better latent-prediction losses, better offline orientation probes, and a good predicted ranking occasionally failed to translate into better physical control. Comparisons that used physical outcomes to score candidate actions exposed an important gap between predicted and actual command effects.
- **Scaling changed retention more than coverage.** Threefold LeWM data improved little over the 2× fresh result until the recovery formulation changed. The four-GPU POISE continuation nearly eliminated drops on its selected 160-tick panel, yet its curriculum stalled at 100° and terminal performance stayed far from the per-angle goal.
- **The modality experiments depend on the task and evaluation.** Tactile-only high scores use four small rotations. Camera-based LeWM runs were evaluated across multiple axes on a native stack and achieved below 2% success in their full held-out panels. Privileged PPO with both RGB and tactile plus simulator state reached about 23% on that harder native benchmark. There is no matched result here that isolates adding RGB on the final world-Y benchmark.

## Further experiment records

These records preserve seed-level, per-goal and per-condition results, as well as small pilots and diagnostic jobs. They are the appropriate references for reproducing individual configurations or tracing checkpoint selection.

| Record | Coverage |
|---|---|
| [Original task and data](reorientation-experiment.md) · [Data collection results](data-collection-results.md) | Stable grasps, splits, shared data and initial action interfaces |
| [Progress and imitation results](reorientation-progress-results.md) · [Tactile autoresearch](autoresearch-results.md) | Encoder and horizon sweeps, risk ablations, imitation counts, continued and forked policies |
| [Contact generalization](contact-jepa-research.md) · [Online results](contact-jepa-online-results.md) | Sensor-shift and friction experiments, policy deployment checks and controls |
| [MPC scaffold](mpc-scaffold-expert.md) · [LeWM history](lewm-reorientation.md) | Teacher design, policy-only actor scores, wide-angle planning, development and evaluation logs |
| [Native runtime](../../tac_jepa_ac-integration/JEPA-Tactile/docs/jai-runtime.md) · [Physics audit](../../tac_jepa_ac-integration/JEPA-Tactile/docs/physics-cause-audit.md) | Backend controls, reset drift and reproduction artifacts |
| [Force-JEPA pilots](force-jepa-results.md) · [Corrective follow-up](force-jepa-improvements.md) | Earlier grasp, door and valve work. These separate manipulation tasks include initial failed contact/lift trials and follow-up predictive and control measures. |
| [Pregrasp imitation](pregrasp-behavior-cloning.md) · [BC warm-start and PPO](bc-warmstart-training.md) · [Staged PPO](ppo-staged-reward.md) | Separate grasp-and-transport training lineage, task-specific reset and terminal criteria |

