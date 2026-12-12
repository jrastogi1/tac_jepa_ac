# Tactile orientation tracking and DAgger repair

The follow-up keeps the original stock cube task, 25,000-update privileged PPO teacher, successful raw feedforward clone, and archived oracle-relative controller as explicit references. New jobs and artifacts live under `runs/tactile-tracking-followup`. The original 146-value observation uses `object quaternion × inverse(goal quaternion)` in slots 52–55. The estimated-state adapter preserves that convention.

## Independently measured results

- The fixed 512-trial reference bank gave the original feedforward clone 489 terminal successes, 508 strict reaches and six drops. The archived oracle-relative controller scored 349 terminal successes, 468 strict reaches and 21 drops.
- The first 1,048,576-query online-only warm continuation preserved 485/512 terminal successes and recorded five drops. Replay controls and the optimizer grid use the same seed, original expert and physical interface. The 1M screen uses 8,192 examples per minibatch. Longer runs are gated on the preservation panel and the matched frozen-data optimizer comparison.
- The action audit sampled 144,000 expert states. 99.21% of teacher raw action components exceeded unit magnitude, 88.76% exceeded ten, and the mean raw magnitude penalty was −1.30 per decision. Saturated controls can have a large raw-space mismatch despite producing the same physical command.
- The old roughly 16° probe estimated relative orientation on sampled eight-frame windows. Across the same 65,420 test samples, the identity relative quaternion, equivalent to asserting the goal had already been reached, scored 15.77°. The reset orientation scored 103.72°. The previous probe's error does not establish dynamic tracking.
- All 60 prior spatial corpus shards had zero F2 centroid-presence flags and zero nonzero centroid values, despite 14,075,274 nonzero link-force readings. That invalidates the old F2 comparison as a test of contact localization. Reconstructed centroids use the magnitudes of saved per-region forces. They approximate contact positions using region centers. The exact-contact collector retains original signed force and uses its absolute magnitude as confidence.
- The expanded bias panels gave 294/512 terminal successes at 3° and 144/512 at 5°. The initial 10° panel gave 2/256. The true-orientation oracle hold-after-strict-reach diagnostic reached 62/512 terminal successes, compared with 349/512 for the unmodified controller.
- The corrected 16-lane pilot recorded 11,161 usable contacts. All had negative raw force values in the queried sign convention. The unmodified solver normals had a mean cosine of 0.990 against clearly identified outward faces. The exact points were 0.35 mm from the true surface on average. Palm contact appeared in 56/2,400 frames across seven of the sixteen episodes. These are pilot coverage estimates.
- On that physical pilot, exact-contact fitting with the true previous pose gave 3.79° full orientation error. With reset-only initialization and autoregressive updates, the combined fit gave 89.28° full error and 15.81° modulo cube symmetry. Position-only autoregression gave 75.12° full error. The reset-only baseline was 90.35°. The diagnostic indicates useful local geometry and a large remaining orientation-identity problem over time.

## Experimental coverage

| Experiment | Implementation and evidence dependency |
|---|---|
| 1. Online audit | `audit.py` extracts checkpoint configuration, expert counts and actual action scales. `repair.py` logs validation objective, raw and physical errors, gradient clipping and valid sequence accounting. Frozen-data GRU minibatches are 512 through 32,768 at two learning rates. Initial masked replay verifies single-step and sequence predictions agree. |
| 2. Warm continuation | P0 restores the archived feedforward model and normalizer. P1–P3 preserve the original raw target, with 0%, 25% and 50% expert replay. P4 uses offline data, and random feedforward and recurrent controls use the same physical task. |
| 3. Target losses | Frozen-data L0–L3 use the same architecture, seed and splits. Bounded normalized and physical-target losses share a differentiable tanh parameterization. Strongest validated settings advance to online comparison. |
| 4. Tracking analysis | `tracking_replay.py` replays archived F0, F1 and F6 persistent estimators on full held-out trajectories. It emits pose, local increments, frame error, cube symmetry error and phase-specific scores. The historical probe and raw action audits are independent of simulator jobs. |
| 5. Contact measurements | `contacts.py` records individual positions, solver normals, positive and signed weights, link transforms and synchronized poses. Finger and palm filters are independent. Published diagnostics include frame round trips, face-sign checks, quantization distances and palm coverage. |
| 6. Geometric pose | `geometric.py` fits translation and SO(3) jointly with an analytic box distance, robust residuals and separate normal terms. It compares no-motion and velocity priors, positions only, normals only, oracle previous pose and quantized positions. The synthetic six-face check recovered orientation within 0.15° and translation within 0.02 mm. |
| 7. Belief tracking | Weighted hypotheses compare 8, 32 and 128 particles, with effective sample size, motion refinement, pure-particle and persistent-contact twist diagnostics. The MAP orientation preserves a single identity output, with spread recorded separately. |
| 8. Sensitivity | Matched true-relative controller panels test fixed and independent rotation error, correlated drift, jumps and delayed observations. Results include both arrival and terminal accuracy at multiple tolerances. |
| 9. Oracle controller | The frozen controller and four exact-target hold rules run independently. Once the repair passes, warm continuation and matched quaternion, relative-vector, 6D, matrix and absolute input arms run. Optional privileged-critic precision PPO has a physical integration gate. |
| 10. Estimated-relative deployment | Existing learned trackers and constant calibration run through the same frozen controller. Geometric, quantized, no-palm and multiple-hypothesis adapters follow the verified geometric pilot. Metrics record simultaneous estimator and controller behavior. |
| 11. Geometry | The physical audit measures collider vertices in the body frame. The stock collision side is **72 mm**. Mild and target cuboid configurations account for the verified unscaled 60 mm asset, so the target scales to 45 × 35 × 55 mm. Zero-shot retention and matched valid tracking intervals are recorded separately. Initial supplementary capture uses 256 per cuboid and 768 stock episodes. |
| 12. Continuous skill | CT0 measures signed ±Y rotation with teacher-only rolling goals. CT1 has a gated privileged PPO smoke and production launcher. Student input excludes absolute phase and oracle goal updates. A viable teacher and repaired distillation path precede tactile training. |
| 13. Estimator-aware control | Gated PPO compares frozen estimates, uncertainty, and gradual oracle corruption. The learned-estimator arm updates after PPO replay, using separately stored supervision and teacher replay. Training uses a privileged critic and collects about 10M and 25M checkpoints before any extension. |
| 14. JEPA motion | Raw local-motion priors precede JEPA training. The launch gates require useful conventional tracking and local motion prediction. Matched feature baselines, horizon controls, label efficiency, and geometry integration use stored results. This implementation centers on the learned motion-prior role. |

## Local commands

```bash
.venv/bin/python scripts/tactile_tracking_followup/status.py
PYTHONPATH=. .venv/bin/python scripts/tactile_tracking_followup/audit.py
```

The job registry is written atomically and records actual submissions. The gates validate published result files, with a targeted retry for missing simulator shards. Terminal and strict counts are calculated only from published episodes. Simulator initialization failures and root-cause sensor audit errors are preserved in the original job logs.
