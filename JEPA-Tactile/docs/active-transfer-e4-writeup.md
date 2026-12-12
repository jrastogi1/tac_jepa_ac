# E4 — E3 exploration-to-manipulation transfer

E4 tested whether the frozen E3 tactile-proprioceptive estimator and exploration actor could supply the state information needed by a qualified manipulation controller. On the 768-episode locked bank, the native controller completed **724 episodes (94.3%)** when it received oracle state after E3 exploration. It completed **zero** with estimated goal-relative rotation, full E3 substitution, or holding followed by full substitution. In the oracle arm, E3’s median accumulated rotation estimation error rose from **8.09° at handoff to 94.8° by decision 64**, even though the true-state controller could still manipulate effectively.

![Locked terminal success, reach, retention and goal error](../runs/active-tactile-distillation/e4-explore-then-manipulate/figures/manipulation.png)

## Frozen checkpoints and task

The experiment loads the E3 production block-16 estimator and exploration actor from its inference export. Manipulation uses the qualified B2-native actor at update 20,250, with the original 146-feature normalization and feed-forward ELU MLP. E4 runs frozen inference. Checkpoint hashes were recorded and verified again after evaluation, and the run also compared model-parameter fingerprints.

Each trial uses the stock Allegro hand, 72 mm cube and F6 tactile sensor, with 120 Hz physics, 30 Hz decisions and a 600-decision total horizon. The native drop criterion and 10 cm excursion boundary remain active. The goal is a fixed desired rotation relative to the original reset. For world orientation R(t), accumulated rotation is R(t) × transpose(R(0)). Goal error is the full SO(3) geodesic distance between that accumulated rotation and the requested rotation.

The first 32 decisions are exploration or holding. E3 receives tactile features, measured joint positions and velocities, and the actually applied previous joint targets. Its deterministic actor adds 0.1 × tanh(output) to those targets and clips the result to [−1, 1]. The elapsed-time feature retains E3’s 128-decision denominator. The holding condition instead keeps the initial actuator targets. The estimator runs in both cases.

After 32 executed commands, the estimator consumes the resulting observation before the first manipulation action. B2-native then uses its original joint-target interface for up to 568 decisions. The simulator, sensory reference, GRU state, original rotation reference and requested relative goal carry through the switch. B2-native is feed-forward, so there is no manipulation hidden state to warm up. To capture physical failures and final observations, E4 samples the simulator after physics and before automatic reset.

[Implementation](../scripts/active_transfer_e4/run.py) · [Frozen configuration and checkpoint hashes](../runs/active-tactile-distillation/e4-explore-then-manipulate/frozen-config.json)

## Four observation conditions

| Arm | First 32 decisions | Manipulation observation |
|---|---|---|
| **O** | Learned E3 exploration | Native oracle state and native goal features |
| **R** | Learned E3 exploration | E3-derived goal-relative rotation, estimated dwell and verification, with true absolute object orientation and the other native channels |
| **F** | Learned E3 exploration | Full estimate-derived object and task channels plus measured hand state and the original relative request |
| **H** | Hold initial joint targets | Same full substitution as F |

R checks whether the controller can handle an estimated goal-relative quaternion while the absolute object orientation is still supplied. Its true and estimated rotation channels can disagree, so the comparison measures both tracking error and the controller’s sensitivity to inconsistent inputs.

F and H build the 146-feature vector from allowlisted inputs. Measured fields supply the joints, fingertips and palm frame. The E3 palm-relative position is transformed through the current palm pose, and E3 world velocities use the native scaling. At handoff, the initial palm rotation composes with the retrospective E3 initial geometric estimate to form one fixed estimated initial world orientation. E3’s accumulated rotation then determines estimated world orientation. The original relative goal composes with the same estimated initial orientation to define a consistent estimated absolute goal. The relative error is computed directly from the estimated accumulated rotation and the fixed relative goal. A shadow counter provides dwell and verification from the estimated error. Both previous-action channels receive the bounded applied target.

The E3 geometric orientation head is symmetry-aware. It therefore supplies an orientation representative without the privilege of selecting the one closest to the true world pose. A synthetic probe held relative goal error constant while jointly changing the absolute object and goal representatives. A bounded joint action changed by as much as **2.0** on the [−1, 1] scale. This establishes sensitivity at the probe input. It does not quantify the share of locked failures attributable to symmetry or to any single channel.

[Full 146-feature mapping](../runs/active-tactile-distillation/e4-explore-then-manipulate/observation-mapping.md) · [Cube-symmetry probe](../runs/active-tactile-distillation/e4-explore-then-manipulate/cube-symmetry-policy-probe.json)

## Verification and evaluation protocol

Numerical checks covered exact reset identity, noncommuting rotations and half-turns, GRU continuity, estimated goal composition, action bounds, frozen weights and privileged-input isolation. Altering true object and derived native fields left F and H actor outputs identical in the isolation test. The maximum CUDA discrepancy between full-sequence and split-sequence GRU outputs in the continuity check was 0.0000652. The simulator checked action synchronization against the applied joint targets and enforced the 32/568 phase budget.

The pilot used 32 matched trials per condition. Reset states, requests and the first exploration commands matched for O, R and F. Independent PhysX rollouts began to diverge after the first physics step, before the handoff. The comparison preserves common seeds and identical controller logic during exploration, with measured differences in the realized grasp and sensory history. The primary duration stayed at 32 decisions because the pilot F arm’s median accumulated error was 8.54° and geometric error was 6.54° at handoff. The 128-decision fallback was unnecessary under the registered pilot rule.

Development used 320 episodes per arm across mixed, half-turn, Haar, hold and small-angle requests. The locked bank used independent seeds and **512 mixed-axis plus 256 exact half-turn episodes per arm**. Episode-level terminal and retention denominators include failures during exploration. Strict reach requires three consecutive decisions within 5°, and verified reach requires 30. Terminal success requires reaching the original horizon within 5°.

[Initial numerical checks](../runs/active-tactile-distillation/e4-explore-then-manipulate/numerical-tests.json) · [Simulator pilot checks](../runs/active-tactile-distillation/e4-explore-then-manipulate/pilot-checks.json) · [Locked goal bank](../runs/active-tactile-distillation/e4-explore-then-manipulate/locked-bank.json)

## Manipulation results

| Evaluation | O | R | F | H |
|---|---:|---:|---:|---:|
| Pilot terminal success | 30/32 | 0/32 | 1/32 | 0/32 |
| Development terminal success | 299/320 | 0/320 | 1/320 | 0/320 |
| Locked terminal success | 724/768 | 0/768 | 0/768 | 0/768 |

| Locked metric | O | R | F | H |
|---|---:|---:|---:|---:|
| Strict reach | 755 | 4 | 2 | 0 |
| Verified reach | 741 | 0 | 0 | 0 |
| Retained | 761 | 511 | 37 | 21 |
| Excursion failures | 7 | 257 | 731 | 747 |
| Median final goal error | 2.33° | 131.87° | 123.31° | 122.04° |
| Median best goal error | 1.03° | 24.56° | 53.44° | 64.35° |

There were zero stock-fall failures by the separate drop criterion. Most failures under full substitution crossed the excursion boundary. On the locked mixed and half-turn strata, O succeeded in **484/512** and **240/256** respectively. Historical B2-native without E3 exploration scored **487/512** and **246/256** on different seeds. That historical comparison supports oracle competence after the E3 handoff, with no matched causal estimate of the cost of exploration.

Several estimated-state episodes came within 5° temporarily. R reached that tolerance at least once in 32 episodes and F in 16, with no terminal successes. Learned exploration under F had higher retention than holding under H and lower initial accumulated error at handoff, with zero locked terminal successes in either arm. Their different handoff configurations make this a comparison of the combined physical and informational effects of exploration.

[Every evaluated batch](../runs/active-tactile-distillation/e4-explore-then-manipulate/evaluation-by-batch.csv) · [Full results by condition and group](../runs/active-tactile-distillation/e4-explore-then-manipulate/report.md)

## Estimation after the handoff

![Orientation errors, ground-truth goal error and handoff diagnostics](../runs/active-tactile-distillation/e4-explore-then-manipulate/figures/estimation.png)

| Locked horizon | O median (eligible) | R median (eligible) | F median (eligible) | H median (eligible) |
|---|---:|---:|---:|---:|
| Decision 8 | 9.0° (768) | 8.7° (768) | 8.8° (768) | 11.8° (768) |
| Decision 32 | 8.1° (768) | 8.1° (768) | 8.0° (768) | 10.1° (609) |
| Decision 64 | 94.8° (765) | 120.7° (763) | 85.4° (523) | 86.9° (383) |
| Decision 128 | 106.8° (764) | 123.3° (729) | 116.5° (175) | 104.5° (119) |
| Final recorded decision | 119.5° (768) | 129.6° (768) | 121.3° (768) | 103.5° (768) |

These are accumulated rotation **estimation** errors. The final row includes each episode at its own endpoint, including early failures. Later fixed-horizon rows increasingly select survivors in F and H. O offers the clearest distribution-shift diagnostic because its actor never acts on E3’s estimates and almost all episodes reach the horizon. Even there, mean relative rotation error from differences of predicted accumulated rotations was **3.86°, 5.47° and 8.06°** over 4, 8 and 16 decisions, respectively. Zero-motion errors were **2.86°, 4.17° and 6.25°**.

The evidence points to loss of rotation tracking during actual manipulation as a bottleneck, combined with a controller that is sensitive to its state interface. The oracle success establishes that exploration and the 568-decision control budget can support the task. The R result shows that supplying other true object channels is insufficient when the goal-relative rotation channel comes from E3. A focused next experiment would train the estimator on oracle-driven exploration-to-manipulation trajectories, keep the controller frozen and reevaluate the R condition before changing additional inputs. A matched true-plus-noise observation experiment could separately measure controller tolerance to estimation errors.

[Per-horizon, movement-bin, and contact diagnostics](../runs/active-tactile-distillation/e4-explore-then-manipulate/estimation-diagnostics.json) · [Representative rotation traces](../runs/active-tactile-distillation/e4-explore-then-manipulate/figures/representative-rotations.png)

## Execution and reproduction

The completed run used one RTX A4000 under Slurm job **8727217**. Earlier attempts exposed CUDA rounding in the continuity check and the gap between matched reset inputs and exact physical repeatability. Both attempts are in the job ledger. The resumed job reused the completed pilot artifacts and finished the locked evaluation and report at **9:35 p.m. ET on Dec 4, 2026**. The artifact set contains numerical checks, batch-level JSON and CSV, and numerical trajectory traces. It has no rendered videos.

From the JEPA-Tactile checkout:

```bash
bash scripts/active_transfer_e4/launch.sh
```

[Job ledger](../runs/active-tactile-distillation/e4-explore-then-manipulate/jobs.txt) · [Completed run log](../runs/active-tactile-distillation/e4-explore-then-manipulate/logs/slurm-8727217.log) · [Launch guide](../scripts/active_transfer_e4/README.md)
