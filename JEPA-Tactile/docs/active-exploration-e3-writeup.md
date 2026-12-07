# E3 active tactile-proprioceptive state acquisition

E3 trained a single exploration policy to acquire information about a cube held by a simulated Allegro hand. On 512 locked episodes, median error in estimating the cube’s original orientation fell from **37.16° at reset to 8.08° after 128 decisions**. The hand retained the cube in **511 of 512 episodes**. At the final decision, median current orientation error was **5.93°** and median accumulated rotation error was **9.13°**. Current position RMSE was **6.74 mm**, above the provisional 5 mm target.

![E3 training and locked evaluation curves](../runs/active-tactile-distillation/active-exploration-e3/curves.png)

## Simulator and episode definition

E3 uses the existing Isaac Lab Allegro environment, the stock 72 mm cube, the stock joint-target actuator interface and the F6 contact sensor. Physics steps at 120 Hz and the policy issues a command every four physics steps, at 30 Hz. An exploration episode lasts up to 128 commands, about 4.27 seconds. Each policy rollout resets 256 environments to native randomized initial poses and joint configurations. The first observation establishes the exploration reference. Reset tactile values are zeroed, and the first previous-command vector comes from the reset actuator targets.

The runtime overrides the stock manipulation reward. Its hook captures the observation and physical labels after the action and before Isaac automatically resets a terminated lane. A physical failure occurs at the stock fall boundary or a 10 cm displacement from the episode start. Failed lanes remain masked for the rest of the rollout. Their terminal rewards remain in the policy data and retention statistics.

A reset check used feasible nonprivileged perturbations and found initial position standard deviations of 5.6–6.1 mm along the three axes and a standard deviation of 0.106 in the initial combined estimation error. On that bank, the training-reset mean position gave 1.01 cm position RMSE and the fixed symmetry-aware orientation prior gave 33.52° mean error. The conditional extra nonprivileged bootstrap did not trigger. The initialized estimator’s perturbation check retained 74.2% of episodes. This was a diagnostic collection, with no separately trained comparison policy.

[Simulation and rollout code](../scripts/active_exploration_e3/online.py) · [Reset diagnostics](../runs/active-tactile-distillation/active-exploration-e3/production/reset-check.json)

## State estimator

The inference inputs are the **576 F6 values**, **16 measured joint angles**, **16 measured joint velocities**, and **16 previously executed normalized joint targets**. The network normalizes these values with statistics from the original Stage 1 training split. It has the following components.

| Component | Implementation |
|---|---|
| Tactile encoder | 576 → 256 → 128 → 128 MLP with SiLU and output LayerNorm |
| Joint and command encoder | 48 → 128 → 64 MLP with SiLU |
| Fusion | Concatenate to 192, then linear → 256, LayerNorm and SiLU |
| Reference conditioning | Concatenate the current fused vector and the first fused sensory vector, then project 512 → 256 with LayerNorm and SiLU |
| History | One causal GRU with 256 hidden units and a 256 → 128 latent projection |
| Readouts | Eight independent MLPs with 128 hidden units. The rotation heads output continuous 6D rotations. Vector heads output three coordinates. |

The initial reference contains sensory features from the first observation and stays fixed for the episode. The estimator predicts the initial palm-relative geometric orientation and position at every decision. Its current-state heads predict palm-relative geometric orientation and position, accumulated and one-step world rotations, and world-frame angular and linear velocities.

Accumulated rotation is the current world orientation multiplied by the inverse of the reset world orientation. Incremental rotation uses the preceding world orientation instead of the reset orientation. The accumulated prediction is exactly identity at reset. Training uses squared chordal loss for rotations and standardized MSE for vectors. The initial and current geometric heads minimize over the cube’s 24 proper rotational symmetries. Accumulated and incremental heads use exact SO(3) error and exclude the reset from their learned losses.

| Target | Loss weight |
|---|---:|
| Initial geometric orientation | 5 |
| Initial position | 1 |
| Current geometric orientation | 5 |
| Current position | 1 |
| Accumulated rotation | 5 |
| Incremental rotation | 2 |
| Angular velocity | 1 |
| Linear velocity | 0.5 |

All eight heads train the shared encoder. Padding is excluded. Inference caches the encoded reset reference and carries the hidden state until episode termination.

[Estimator and supervised losses](../scripts/active_exploration_e3/estimator.py)

## Policy, reward, and training

The actor and critic share the input contract and have separate two-layer 256-wide SiLU MLPs. Their 177 inputs are the frozen estimator’s detached 128-dimensional latent, normalized measured joint position and velocity, previous executed targets, and elapsed decision fraction. The actor samples a 16-dimensional diagonal Gaussian with learned log standard deviation. The actuator adds 0.1 × tanh(sample) to the previous command and clips the result to [−1, 1]. The rollout stores the original Gaussian sample and its log probability for PPO. The estimator input on the next decision receives the resulting executed command.

The scalar error E combines four clipped, scaled errors. Initial geometric orientation contributes 45%, initial position 15%, current geometric orientation 25%, and current position 15%. The divisors are 90° for orientation and 5 cm for position. Each component is clipped to [0, 1] before weighting. For an intact transition the information reward is E(before) − E(after). For physical failure it is E(before) − 2. With undiscounted return, an intact episode’s rewards sum to E(reset) − E(final). The actor learns from this signal while its inputs remain sensory and proprioceptive.

- **Bootstrap.** The estimator used the first 128 decisions of the original Stage 1 training episodes and loaded only tactile, hand, command, and label arrays. Each batch drew 12 episodes from the training pool and four additional scripted exploration episodes. AdamW ran for 5,000 updates at 0.0003, with weight decay 0.0001 and gradient clipping at 1.0. The validation selection score combined mean initial and current geometric orientation error with mean initial and current position error. The selected 5,000-update checkpoint had 15.93° initial and 13.38° current mean geometric orientation error on the offline validation prefixes. In the separate 16-episode overfit check, initial orientation error fell from 39.31° to 4.71° and current orientation error from 38.52° to 6.84°.
- **Alternating pilot.** One RTX A4000 ran 256 simulated environments. The pilot completed 10 PPO updates, 250 supervised estimator updates, then three additional PPO updates and a second 250-update adaptation. Its second deterministic development check retained 87.5% of 256 episodes.
- **Production.** The run completed 16 blocks, each with 20 PPO updates followed by 500 supervised estimator updates. Each PPO rollout simulates 256 × 128 decisions. The logged totals are **10,485,760 simulator transitions**, including **10,248,558 valid policy transitions**. PPO uses gamma 1.0, GAE λ 0.95, clipping 0.2, four epochs, minibatches of 2,048, Adam at 0.0003, value coefficient 0.5, entropy coefficient 0.005, normalized advantages and gradient clipping at 1.0.
- **Estimator adaptation and replay.** The actor is held fixed during supervised adaptation. AdamW uses 0.0001 learning rate and weight decay, 16 sequences per batch, and clipping at 1.0. The job retains six sampled raw episode lanes from each rollout. Adaptation draws eight recent, five older and three bootstrap sequences per batch, using recent replay when older replay is unavailable. Phase changes use fresh PPO data and fresh GRU histories. Checkpoints pair the actor and critic with the matching estimator and include optimizer state, counters and RNG state. After an interruption, the simulator restarts at a rollout boundary.

[Bootstrap logs and checkpoints](../runs/active-tactile-distillation/active-exploration-e3/bootstrap/) · [Pilot artifacts](../runs/active-tactile-distillation/active-exploration-e3/pilot/) · [Production logs and replay](../runs/active-tactile-distillation/active-exploration-e3/production/)

## Evaluation and results

Deterministic development checks used 256 episodes after blocks 1, 2, 4, 8, 12 and 16. Block 16 had the highest development return and was also the registered final checkpoint. Locked evaluation used a distinct 512-episode reset bank. Horizon statistics use the episodes still eligible at that decision. Retention and return use the full bank.

| Development block | Retention | Mean return | Final initial-orientation median |
|---|---:|---:|---:|
| 1 | 92.6% | −0.046 | 23.35° |
| 2 | 98.8% | 0.066 | 21.04° |
| 4 | 99.6% | 0.130 | 15.61° |
| 8 | 100% | 0.177 | 10.01° |
| 12 | 100% | 0.202 | 8.70° |
| 16 | 100% | 0.215 | 8.21° |

| Locked condition | Retention | Mean return | Final initial-orientation median |
|---|---:|---:|---:|
| Clean deterministic | 99.8% | 0.224 | 8.08° |
| Tactile zeroed | 88.3% | −0.279 | 40.88° |
| Tactile shuffled across lanes | 93.9% | −0.149 | 38.63° |
| Clean stochastic | 99.6% | 0.222 | 8.41° |

In the clean deterministic run, initial orientation was already at **9.39° median by decision 8**. Mean paired initial-orientation improvement at decision 128 was **25.66°** among 511 surviving episodes. Final retrospective position median was **7.15 mm**, down from **10.30 mm** at reset. At the last decision, **18.8%** of eligible estimates were within 5° for initial orientation and **38.2%** for current orientation. Mean incremental rotation error was **0.449°** at that decision.

The clean run had zero stock-fall failures and one excursion failure. Mean angular path length was **81.0°**, with **31.6** average contact-configuration changes per episode. Angular path length measures total motion. The tactile interventions affect the actor’s latent as well as the estimator, so the large degradation measures the closed-loop system’s dependence on tactile data. The paired initial-state target stays anchored to reset even when the cube moves. These results come from one training seed, the simulated stock cube, and the E3 exploration distribution. Physical-state inference and downstream reorientation are separate evaluation problems.

[Locked metrics](../runs/active-tactile-distillation/active-exploration-e3/production/locked-final/metrics.json) · [Generated report](../runs/active-tactile-distillation/active-exploration-e3/report.md) · [Inference checkpoint](../runs/active-tactile-distillation/active-exploration-e3/production/inference.pt)

## Reproduction

From the JEPA-Tactile checkout, launch or resume the dependency chain with the following command.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/active_exploration_e3/workflow.py
```

Bootstrap, pilot, production and report used jobs **8719335**, **8719336**, **8719347** and **8719348**, respectively. Production completed around **5:10 a.m. ET on Dec 4, 2026**, and the report was published at **5:14 a.m. ET**.

[Job ledger](../runs/active-tactile-distillation/active-exploration-e3/jobs.json) · [Resolved configuration](../runs/active-tactile-distillation/active-exploration-e3/resolved-config.json) · [Numerical checks](../runs/active-tactile-distillation/active-exploration-e3/numerical-tests.json)
