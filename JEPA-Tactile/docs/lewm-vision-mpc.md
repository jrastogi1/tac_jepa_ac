# Vision and vision-plus-tactile LeWM with MPC

The two controllers use the RGB goal image, observation modalities, 20-dimensional action space and 120-tick horizon from the visual PPO experiment. They share the same bank and split. The vision-only controller observes two RGB views and its previous commands. The vision-plus-tactile controller also observes the 16 three-axis contact forces. The goal in both cases is a two-view rendering of the requested orientation. The simulator produces synthetic RGB with six distinguishable cuboid faces.

Each world model starts from its corresponding pretrained visual LeWM checkpoint. It learns next-embedding prediction with SIGReg and autoregressive forecasts across up to six decisions. The same training fits three planning readouts. An image readout estimates the goal orientation from an object-only RGB rendering. A latent readout estimates the object's orientation from the observed or forecast embedding. A second latent readout estimates retention. Simulator orientation and retention provide labels for these readouts. Online CEM scores forecasts using the readouts, the target image and previous commands.

At each decision, CEM scores 80 candidate command sequences in each of four rounds. Its cost combines terminal angle error, intermediate angle error, drop risk and command changes. Candidates include prior-plan shifts, retained motions from the shared training demonstrations and temporally correlated action perturbations. The controller executes the first command for five ticks and replans from new sensor data. The model never receives PPO updates or an action policy. Realized MPC rollouts on training grasps are added to the shared offline replay for later fitting, separately for each modality.

Each run has up to eight stages of 10,000 gradient updates. Between stages, eight MPC batches of 16 episodes add data from regions the corresponding planner visits. The shared offline replay is retained throughout. Each stage evaluates 816 validation episodes, covering 68 goals on each of 12 grasps. Both controllers use identical goal families and CEM budgets. The selected checkpoint is evaluated once on 952 episodes across 14 unseen grasps. As in the PPO comparison, success requires ≤5° final orientation error and no displacement of 10 cm or more.

The declared early-stop target is ≥90% overall success and ≥80% success in every validation goal family. The held-out evaluation applies the same thresholds. A run that exhausts its training budget still reports its selected checkpoint and the observed success rate.

| Stage | Slurm job | Directory in `runs/lewm-visual-mpc-v1/` |
| --- | --- | --- |
| Shared replay collection | 8465439 | `replay/` |
| Vision only | 8465458 | `vision/` |
| Vision plus tactile | 8465457 | `vision-tactile/` |

The per-model directories contain `world.jsonl` for angle readout and forecasting diagnostics, `on-policy.jsonl` for collection metrics, and `evaluation.jsonl` for physical validation and test. The final report is `completion.json`.
