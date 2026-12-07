# Estimator-coupled Allegro experiments

The stock Allegro simulator runs fixed arbitrary-SO(3) goals for 600 decisions at 30 Hz. The goal mixture includes Haar orientations, random axes with uniform angles, world-Y rotations, exact random-axis half-turns, and small rotations including holding. A separate successive-goal evaluation changes the public target every 150 decisions and preserves the physical belief. The actor receives joint position, velocity, applied targets and tracking errors, previous bounded actions, optional tactile features, and position and relative orientation from the selected state source. A privileged critic receives the stock observation.

The estimator carries position, quaternion, linear and angular velocity, and a 32-dimensional latent. A residual MLP updates these quantities and left-composes rotation increments in world coordinates. Each training rollout stores a detached belief for 128 supervised lanes. After PPO finishes its update on the stored actor observations, AdamW backpropagates through the 32-step estimator trajectory with normalized position, geodesic orientation, linear velocity, and angular velocity losses. Physical reset is the calibration boundary. The main estimator initializes position to the nominal in-hand point. Goal changes preserve the belief. The actor's per-lane oracle selection remains fixed for a rollout segment and decays from one to zero over 1,000 production updates.

The policy stores pre-tanh Gaussian actions and uses the transformed action likelihood. The simulator applies the bounded action. The KL calculation uses the equivalent Gaussian KL and the entropy bonus uses base Gaussian entropy. The filtered variant applies an exponential target blend once per decision with a 0.2 s time constant. The capped progress reward limits positive improvement to 2° per decision. Tracking-error termination uses the previous decision's synchronized estimator error, with a separate penalty and counter. It applies to estimated-state training segments after update 100, with 90°, 60°, and 45° thresholds. Evaluation disables tracking termination and measures retained terminal error within 5° and three-decision strict reach.

Recursive estimation, actor input mixing, and concurrent optimization follow the EcRL reference. The capped progress objective and target filtering draw on the speed-adjustable manipulation paper. The Allegro sensor contract, reward coefficients, rollout allocation, and exact half-turn mixture are experiment choices. Shape and tactile-distillation references provide the basis for the contingent follow-up phases. [EcRL](https://arxiv.org/abs/2311.04060) · [Speed-adjustable manipulation](https://arxiv.org/abs/2411.13148) · [Shape conditioning](https://arxiv.org/abs/2407.18834) · [PTLD](https://arxiv.org/abs/2603.04531)

## Execution and artifacts

From the repository root, run the CPU checks with `.venv/bin/python scripts/ecrl/check.py`. Launch the simulator smokes with `.venv/bin/python scripts/ecrl/schedule.py initial`. Jobs and exact invocations are written to `runs/ecrl-so3/jobs.json`. After the coupled training and autonomous benchmark smokes, the gate records branch readiness in `production-gate.json`.

| Arm | Initial budget |
| --- | ---: |
| E0 matched privileged | 131,072,000 decisions |
| E3 scratch EcRL | 524,288,000 decisions |
| E5 scratch with target filtering | 524,288,000 decisions |
| E9 scratch with corrected centroids | 524,288,000 decisions |
| E4 warm start | 524,288,000 decisions after feedforward qualification |

The warm branch first imitates the archived privileged precision policy through a compatible feedforward oracle actor. It jointly initializes the estimator on the same physical trajectories. E4 advances after the feedforward actor reaches 77.6% terminal success on the fresh oracle bank, within five percentage points of R87’s reference. E1 fits the observer on frozen E0 rollouts with oracle state. E2 then adapts the observer on frozen E0 rollouts driven by estimates. The three actor and estimator comparisons preserve the checkpoint and evaluation seeds.

The production schedule keeps the 20° training curriculum stage fixed in this first sweep. Strict 5° remains the reporting benchmark. Each arm keeps its latest resumable checkpoint and saves compact intermediate states when shared capacity permits. Final evaluations include mixed goals, dense world-Y, exact half-turns, Haar rotations and scheduled successive goals, with oracle and estimated input conditions recorded independently. Deadline conditioning, additional curriculum stages, shape conditioning and coupled JEPA require future implementation or qualification evidence.

## Engineering validation

The original E0 and E3 smoke shards stopped before training because the object orientation was accessed before the first simulator reset. The retry initializes the calibration buffer from the existing goal quaternion and populates it with object orientation at physical reset. Both retried branches completed. E3, E5 and E9 each logged all 4,096 decisions in their last smoke rollout under estimated state with finite estimator and policy losses. The 64-episode checkpoint-reload test completed with estimated state, two drops, and zero 5° terminal successes over its two-second engineering horizon.

The 32-environment ten-update check and the 512- and 4,096-environment scale checks completed. The 4,096-environment corrected-centroid check executed 262,144 decisions. Its final fully estimated rollout averaged 3.61° of physical object rotation per decision. These are execution checks. Production performance is measured on the 600-decision evaluation banks.

| Submission | Slurm ID |
| --- | ---: |
| E0 matched privileged | 8656342 |
| E3 scratch | 8656344 |
| E5 filtered scratch | 8656346 |
| E9 corrected centroids | 8656348 |
| E4 feedforward preparation | 8656350 |
