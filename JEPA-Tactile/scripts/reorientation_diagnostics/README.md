# R-LeWM diagnosis

The original R-LeWM production allocation was stopped at its 9,000-update
checkpoint. The run remains in the original scratch directory. The diagnostics
use a separate artifact directory and the stock Allegro task.

| Probe | Question | Data or intervention |
|---|---|---|
| Absolute pose | Can the recorded modalities recover world orientation? | Supervised per-frame pose. Compose the estimated endpoints for relative motion. Shuffle RGB at validation as a control. |
| Relative pose | Does direct pairwise supervision outperform absolute-pose composition? | Matched reset-group split and 8-, 32-, and 128-decision gaps. |
| Privileged dynamics | Does an 8-decision predictor use actions when it has access to true starting pose? | Stage 1 and action-diverse trajectories, compared with shuffled actions and zero-motion persistence. |
| Motor sensitivity | How much pose error can the qualified motor absorb? | Matched resets with fixed 0°, 5°, 15°, or 30° orientation bias injected only into its observation. |
| RGB geometry | Can the stock views support finer pose recovery? | Calibrated face colors and edges. RGB brightness separates the cube's printed green face from the shaded green fingers. Compare a cold start with the learned initializer. |
| Sensor rollout | Does the improved readout provide usable closed-loop input? | Reuse the frozen motor network and fill its cube features only with sensor estimates. Derive the absolute request from the estimated reset pose. |
| Pose-anchored LeWM | Can the latent predictor learn rotation without destroying a useful sensory pose estimate? | Warm-start the sensory branch from the absolute-pose probe. Encode absolute orientation in six latent coordinates. Predict residual latent changes from actions and carry episode memory. Train using latent, SIGReg, and physical rollout supervision. |
| Matched-state ranking | Does the new model choose useful real actions? | Match starting states by replaying reset-anchored prefixes. Score bounded candidates using the learned model, then compare with true simulated costs and random selection. |

Training and validation preserve reset groups. The absolute and relative probes
share the same sensory modalities and examples. Development splits informed
the changes. The resulting measurements are diagnostic estimates. The original
locked test remains reserved for a later qualified controller.

The pose-anchored pilot is capped at 600 updates. Its matched-state ranking
job runs only after the pilot. The small direct CEM rollout runs only if pose,
action dependence, motion prediction, and ranking pass their registered checks.
A frozen-motor sensor rollout is a perception diagnostic. The target
controller still needs to demonstrate strong arbitrary-axis and exact
half-turn performance before any visual masking campaign.

## Jobs and outputs

The CPU geometry study writes under `runs/r-lewm-diagnostics`. Slurm artifacts
and the job ledger are under `/fs/nexus-scratch/shane10j/r-lewm-diagnostics`.
Numbered validation JSON files contain errors, motion strata, and comparison
baselines. Native state is available to the privileged diagnostic and
measurement code. The pose-anchored LeWM and the sensor rollout derive
their acting inputs from RGB, touch, measured hand kinematics, action history,
and the requested goal.

## Findings so far

| Diagnostic | Observed result |
|---|---|
| Frozen native motor | 121/128 terminal successes with accurate state, 52/128 under 5° bias, and 0/128 under 15° or 30° bias |
| Paired development pose comparison | Mean absolute error fell from 8.26° to 5.22° after the action-diverse refit on the same 40 episodes |
| RGB geometric refinement | 9.60° median reset-relative error on 216 sampled development frames using learned initialization and cube boundaries |
| Frozen-motor sensor baseline | 2/8 terminal successes, both on mixed-axis goals, and 0/4 on exact half-turns |
| Continuity-only sensor change | 1/8 terminal successes and 0/4 on exact half-turns |
| Confidence-gated two-view sensor controller | 4/8 terminal successes, including 2/4 exact half-turns. Retention was 7/8. |
| Confidence-gated four-view sensor controller | 3/8 terminal successes, including 1/4 exact half-turns. Retention was 4/8. |
| Pose-anchored joint LeWM pilot | Reset-relative median worsened from 7.59° at initialization to 16.46° at update 600. Eight-step motion error was 10.17° against 5.37° for persistence. |
| Matched ranking of the joint pilot | 20 of 64 anchors retained enough matched branches. Median Spearman was −0.278. The learned choice cost 0.691 versus 0.663 under random selection. |
| Duplicate-verified early action supervision | 55 independent starts passed replay checks. Recorded-action error was 17.16°, compared with 18.34° shuffled and 14.67° for zero motion. The selected candidate cost exceeded random selection. |
| Motion-focused frozen-pose pilot | Mean reset-relative estimate stayed at 5.94°. Eight-step prediction error was 22.81° against 18.93° for zero motion. |
| Native horizon audit | Across 96 broad teacher trajectories, early windows with more than 20° goal error made 21.95° median progress in eight decisions and 42.66° in sixteen. |

These results motivate freezing a useful pose channel while testing action
supervision. The intervention pilot measures relative rotation between
candidates from the same verified starting state. Its early-state branch uses
extra independent reset groups and checks that a duplicate hold action also
repeats its endpoint. These checks are needed because few longer replayed
prefixes reproduced the reference state.

The confidence-gated tracker rejects high-residual geometric fits and falls
back to its causal learned prior. A separate four-view probe adds two
calibrated viewpoints without changing simulator physics or the recorded
two-view dataset. The original production checkpoint remains paused. Neither
diagnostic changes the inputs or model in that run.

[Native motor measurements](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/teacher/complete.json) ·
[Paired pose comparison](../../runs/r-lewm-diagnostics/paired-prior-validation.json) ·
[Joint LeWM decision](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/grounded/decision.json) ·
[Job ledger](../../runs/r-lewm-diagnostics/job-id)

[Two-view sensor rollout](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/sensor-rollout-gated/complete.json) ·
[Four-view sensor rollout](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/sensor-rollout-four-view/complete.json) ·
[Matched action-effect results](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/action-effects-early/complete.json) ·
[Motion-focused validation](/fs/nexus-scratch/shane10j/r-lewm-diagnostics/motion-focused/validation-0450.json) ·
[Native horizon audit](../../runs/r-lewm-diagnostics/native-horizon.json)
