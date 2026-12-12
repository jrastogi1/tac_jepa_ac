# Autonomous tactile JEPA research

Started 2026-11-06. Artifacts: `runs/autoresearch-v1/`. This is an active
research effort; neither harder reorientation nor general manipulation is solved.
Existing dirty files, checkpoints, datasets and historical reports are preserved.

## Objective and advancement gates

First establish reliable fixed-wrist reorientation with signed, variable-size
commands, then expand axes, object geometry, mass/friction and initial grasp
diversity. Advance to door/valve/grasp transfer only after reorientation passes.
The practical target is >=90% final success on each signed 15/30-degree condition,
<=5% drops, on independent grasps with three training seeds. Report uncertainty
over grasp clusters; repeated simulator episodes are not independent grasps.
These are prospective research targets, not measured outcomes or guarantees.
Full SO(3) goals and >=60-degree regrasping remain later milestones.

Deployment inputs: measured force history, past executed commands and explicit
goal. Object pose/velocity may supply offline labels, rewards, a separate training critic and evaluation. Report
such supervision explicitly; a supervised progress head is not unsupervised JEPA
planning. Current input is 16 object-filtered hand-link force vectors, not the
368-taxel hardware stream. Cross-object and cross-task transfer remain unproven.

## Cycle 1, specified before outcomes

1. Evaluate existing original/action JEPA progress actors and the action-only
   pipeline on *all* 11 protocol test grasps, three repeats each, goals +/-15 and
   +/-30 degrees, 50 physical actions, five-step macros and the existing fixed
   contact penalty. No reference-success filter. Preserve trajectories. The
   action-only controller omits contact risk, as in the old report, so this is
   a pipeline comparison, not an isolated sensor intervention.
2. Train matched pose-free multi-step JEPA variants with 1/3/5-step targets:
   window/absolute, terminal/absolute, terminal/residual. All use 1,500 updates,
   batch 256, identical initialization/minibatch seed, averaged horizon loss,
   learning rate 3e-4 and existing EMA/variance/covariance settings. Terminal
   targets repeat only the future endpoint frame to use the existing encoder
   architecture, removing direct observed-history overlap. Residual prediction
   adds the stop-gradient target-encoder embedding of the current terminal frame.
3. Compare validation prediction/persistence and prediction/history-shift ratios,
   correct/shuffled actions and latent rank. Raw losses across learned target
   spaces are not comparable. This pilot is exploratory, seed 1; promote only
   after independent seeds, frozen-feature physical ranking and closed-loop
   controls. A diagnostic improvement is not task success.
4. Add explicit goal magnitude and causal belief of accumulated rotation. The
   current head uses only a unit direction, so +/-30-degree tests deliberately
   expose a known command-information gap. Training labels can be recomputed
   from *training* counterfactual quaternions for variable goals; future poses
   must never enter the deployed belief or progress scorer.

Validation can guide iteration. Existing nominal test grasps become a reused
development benchmark once inspected; final claims require a newly locked set
of reset seeds/geometries, untouched by model selection. Preserve negative
results, exact budgets, inputs, hashes and all physical trajectories.

## Reproduction

```bash
sbatch scripts/autoresearch_baseline.sbatch
.venv/bin/python scripts/autoresearch_terminal_jepa.py \
  --target window --output runs/autoresearch-v1/pretraining/seed-1/window
.venv/bin/python scripts/autoresearch_terminal_jepa.py \
  --target terminal --output runs/autoresearch-v1/pretraining/seed-1/terminal
.venv/bin/python scripts/autoresearch_terminal_jepa.py \
  --target terminal --residual \
  --output runs/autoresearch-v1/pretraining/seed-1/terminal-residual
```

Output directories must not already exist; use new cycle directories for reruns.

## Cycle 2: magnitude-aware causal rotation belief

`rotation-belief/seed-1` trains a 128D recurrent belief on the chronological
400 training trajectories (50 actions each) and the existing 100 training
counterfactual prefixes. The force encoder is frozen original JEPA. Inputs are
force embeddings and previous executed actions; no pose/proprioception enters
the recurrence. Offline simulator labels supervise current/future reset-relative
world-frame rotations and retention. A 0.1-weight latent-future prediction loss
shares the dynamics representation. This is a **pose-supervised hybrid**, not a
pose-free JEPA success claim. Three thousand updates alternate trajectory and
counterfactual batches; validation future-rotation error selects the checkpoint.

Deployment supplies an explicit signed goal magnitude, performs five-step CEM
with 64 proposals / three iterations / eight elites, and scores full SO(3)
distance plus the learned contact penalty. Measured force/action observations
update recurrent state after each physical action. All ten validation grasps
receive three repeats for each signed 15/30-degree goal. The seed-1 run did not
solve the task: success was 10%, 33.3%, 0%, 0% at +15/-15/+30/-30 degrees.
Final belief errors were much worse than offline validation errors. These
validation controls are not a matched comparison with cycle-1 test controls.

## Cycle 3: extended training-state coverage and reachability

`rotation-paths/{train,validation}` collects four signed-goal paths from every
training/validation grasp, with ten decisions and 32 actual simulator branches
per decision. Branches supply 1/3/5-step labels; the teacher chooses the actual
best retained five-step endpoint. Selected branches continue the trajectory.
No candidate replay is presented as a deployable controller. Exact measured
prefix history is restored with the corrected helper, and drop labels use the
original episode position throughout. This produces 1,840 train and 400
validation states, with prefixes up to 46 physical steps instead of 12.

The teacher reaches +/-15 degrees in many cases but only 13.0%/28.3% of training
grasps for -30/+30 degrees. A 32-candidate greedy teacher is not a mathematical
reachability bound; these results motivate testing the action interface as well
as the learned representation. A separate eight-training-grasp pilot tests
absolute synergy amplitudes 0.30 and 0.45 radians versus the nominal 0.15. It
does not modify the original environment, nominal benchmark or original data.

`rotation-belief-paths/seed-1` retrains for 6,000 updates. Half of updates remain
chronological trajectories; the counterfactual half samples extended paths with
75% probability and the original prefixes otherwise. Selection averages
future-rotation validation errors across both counterfactual datasets and all
horizons. Closed-loop validation compares CEM with selecting from a sampled
action library to diagnose model exploitation. Neither planner sees simulator
orientation. This cycle is exploratory; report the result even if unsuccessful.

The replication experiment uses five JEPA formulations × three seeds (15 models)
at the original fixed 1,500-update budget, capped at two concurrent GPU jobs:
window/absolute, window/residual, terminal/absolute, terminal/residual, and
terminal/residual with shuffled training actions. The initial CPU seed-1 pilots
are retained separately from these matched GPU replications.

Current measured results: [autoresearch-results.md](autoresearch-results.md).
`scripts/summarize_autoresearch.py` recomputes physical scores from trajectories
and checks original protected inputs/checkpoints against the prior protocol.

## Cycle 4: online tactile policy plus JEPA

The extended-path model still achieves 0% at +/-30 degrees in validation. CEM
and sampled-library planners are both retained as negative results. At synergy
scale 0.30, the eight-training-grasp privileged teacher achieves 6/8 at +30 and
3/8 at -30; scale 0.45 achieves 7/8 and 4/8. These small training-only comparisons
show search/control range matters, without establishing a new benchmark result.

`tactile-ppo/jepa-seed-1` is a prospective 200-iteration online pilot on 128
parallel environments (1.28 million physical transitions), with nominal physics
and explicit synergy scale 0.30. Each episode lasts 50 actions. The first 25
iterations use signed 15-degree goals, followed by a uniform mixture of signed
15/30-degree goals. No curriculum choice uses held-out test outcomes.

The actor uses a trainable terminal-residual JEPA encoder, a 128D causal GRU,
previous executed commands and the requested relative goal. It never receives
joint or object state. A separate training critic receives simulator rotation,
velocities, position change and robot state. Rewards use angular progress,
holding the requested orientation, drops and command changes. Training is
therefore reward-supervised, not task-free pretraining.

The auxiliary loss predicts the future terminal force embedding as a residual
from the current terminal embedding with an EMA teacher, plus variance/covariance
regularization. Its weight is 0.1. The prediction head receives current tactile
features and the executed action; no goal or privileged state enters it. PPO
uses complete episode sequences, four epochs, sequence minibatches of 32, clip
0.2, discount 0.99 and GAE 0.95. Full optimizer/RNG/EMA state is checkpointed for
continuation. Validation every 25 iterations uses all ten validation grasps with
all four goals, deterministic actor means and saved physical/force trajectories.
The best mean validation success selects a checkpoint. An equal-budget
zero-auxiliary-loss run is required before attributing any control gain to JEPA.

The one-step pilots show near-zero early validation success despite reduced
training error/drop rates. A follow-up `macro-bc-jepa-seed-1` preserves five-step
action persistence, consistent with the earlier successful progress-controller
intervention. The recurrent actor still observes forces after every physical
action; PPO policy ratios and entropy use only actual decision times. The
training critic/GAE use all physical steps. A 2,000-update supervised warm-start
selects retained future-angle teacher actions from training counterfactuals,
with all four signed goals relabelled at every available prefix. Nominal-scale
demonstration commands are rescaled by 0.15/0.30 so executed joint targets keep
their physical meaning. This additional offline pose/teacher supervision is
explicitly reported; the warm-start run is not an equal-supervision JEPA ablation.
Its initial deterministic validation and each later 25-iteration validation are
saved. Older one-step pilots retain their full predeclared 200-iteration budget.

Both one-step runs completed 1.28 million transitions: final pooled validation
success 4.7% with JEPA auxiliary loss and 7.8% without. This does not support a
JEPA control advantage. The macro teacher warm-start initially achieves
50%/78.1% at +15/-15 degrees with no drops, but 0% at +/-30. At iteration 50,
macro PPO reaches 46.9% at -30 but degrades the easier goals. Preserve the
initial and all intermediate checkpoints; selecting the last checkpoint alone
would conceal the tradeoff.

`macro-bc-anchor-jepa-seed-1` tests two combined changes: initial exploration
log-standard-deviation -1.8 instead of -0.9, and weight-1.0 teacher-action replay
alongside each PPO minibatch. Replay samples 16 independent training prefixes
and signed goals; it uses the same training-only labels as warm-start. It is
not a single-factor ablation. The initial BC budget and 200-iteration online
budget remain matched to the prior macro run. The best mean validation success
selects the checkpoint; no run is promoted as a general solution.

The present observation contains filtered **normal** resultant forces, with
`track_friction_forces=False`. It lacks tangential forces, spatial pressure
distribution and contact centroids. This is a substantive sensor/observability
limitation when interpreting failed force-only beliefs; it is not the full Xela
skin. Any richer tactile observation must be a separately labelled experiment.

Runtime status/job IDs and remaining work: `runs/autoresearch-v1/workflow.json`.

## Cycle 5: longer training, teacher refinement and feedback audit

The anchored 200-iteration policy reached 48.4% best pooled validation success.
An exact model/optimizer/RNG continuation runs to 1,000 total iterations. Its
iteration-550 checkpoint reached 71.1% pooled success: +15/-15/+30/-30 rates
84.4%/93.8%/43.8%/62.5%, with no displacement drops in that evaluation.
The policy remains below the prospective per-goal gate. Repeated selection on
the same ten validation grasps, one training seed and simulator variability
make this development progress, not a final generalization result. A copy of
iteration 550 is immutable and hashed in `frozen-students`.

The refined privileged teacher uses 64 candidates and three CEM rounds at
synergy scale 0.30 (192 queried branches per decision). It achieves 45/46,
44/46, 44/46 and 37/46 training successes, and 10/10, 10/10, 10/10 and 9/10
validation successes. These branch-selected outcomes only show optimistic
feasibility. Training a new student from these paths, using only each path's
collection goal, reaches 43.0% pooled validation after 200 PPO iterations.
Better teacher search alone did not produce better cloning/control. The
collected prefixes passed causal history, padding, command alignment and
grasp-split checks.

The original anchored checkpoint's input audit reproduces actions using only
forces, previous executed commands and the explicit requested goal; maximum
CPU replay error is below 0.00001. An initial intervention comparison used
independently settled resets, with initial-orientation differences of several
degrees. Its effect estimates are retained but superseded by a matched-state
comparison. The matched run restores identical measured snapshots and genuine
tactile histories, including an unmodified repeat to quantify solver variation.
Across 120 episodes/ten validation grasps, success is 49.2% normal, 30.0%
frozen feedback, 23.3% exchanged feedback, 0% zero feedback and 44.2% normal
repeat. Paired grasp-cluster bootstrap 95% intervals for the normal-minus-other
success difference are [5.8,31.7] percentage points for frozen, [11.7,42.5]
for exchanged and [-2.5,12.5] for the unmodified repeat. These exploratory
interventions support feedback dependence, not cross-task transfer. The force
interventions change the natural input distribution; PhysX caches are not
bitwise restored.

## Cycle 6: corrective labels and a matched online auxiliary comparison

Two hypotheses are tested separately. First, teacher labels on states visited
by the learner may address the distribution mismatch left by teacher-only
cloning. An eight-training-grasp pilot executes the frozen iteration-550
student's command, determined before any privileged query, and collects CEM
corrections at each five-step decision. The student receives only the measured
tactile/command prefix and requested goal. Teacher quaternions and retention
are labels, never student inputs. A student-action candidate is included in
every search round, permitting a paired estimate of local correction gain.
Because collection repeatedly restores states, its path success is not a
continuous deployment score. Raw negative states are preserved; an explicit
retained-candidate filter can exclude unusable targets from imitation sampling.

Second, `fork550-jepa-seed-1` and `fork550-no-aux-seed-1` start from identical
actor, critic, EMA encoder and predictor weights, with fresh Adam and RNG seed
1. Both use the original training-only replay dataset, five-step actions,
anchor weight 1.0 and 200 new PPO iterations. Only online auxiliary weight
changes (0.1 versus 0). Neither repeats behavior-cloning warm-start or resets
the trained exploration variance. This isolates continued auxiliary learning
conditional on the shared JEPA-pretrained policy; it does not test removing
JEPA from the entire pipeline. Inherited online exposure is 3.52 million
transitions, plus 1.28 million new transitions per fork. Initialization hashes
and exact module checks are saved. All checkpoints and outcomes are retained.

The current online auxiliary predicts from the force encoder alone; it does
not directly train recurrent memory, and the policy GRU receives the goal.
A goal-independent recurrent state with multi-horizon latent prediction is a
candidate formulation, not yet a measured improvement.

The full corrective collection produced 1,840 causal prefixes from 184 paths
and 46 training grasps. All have a retained five-step candidate. Replaying the
student from permitted inputs matches saved actions within 0.000004. Teacher
actions improve the five-step branch score by >=2 degrees at 60.9% of prefixes;
median improvement is 2.61 degrees. This is a local teacher-label diagnostic,
not a controller result. The subsequent 200-iteration corrected-replay fork
uses eight original demonstration prefixes and eight corrective prefixes per
imitation minibatch. It preserves original all-goal relabelling but uses only
the collection goal for corrective labels. Physical command scales are
respected separately (.15/.30 for old data, .30/.30 for corrections). It uses
the same frozen weights, fresh optimizer, seed, online budget, auxiliary weight
and total imitation batch size as `fork550-jepa-seed-1`, with no extra warm-start.
This variant has a separate training script so the ongoing auxiliary control
retains its exact implementation.

`fork-comparison-manifest.json` declares a balanced evaluation with three
repeats for all four goals on each validation grasp. It compares the three
final iteration-200 fork checkpoints against the immutable iteration-550
reference, repeated at both ends of the declared order. Every condition starts
from the same measured object/joint state and genuine force history, with no
branches during execution. Final success, ten-step holding, action-input replay
and paired grasp-cluster bootstrap intervals are audited from saved rollouts.
The repeated reference exposes residual solver variation. This additional
validation comparison remains exploratory and does not create an untouched test.

All three forks finished their declared budget. Final pooled training-validation
scores are 60.2% for continued auxiliary JEPA, 64.8% without that auxiliary and
60.2% with corrected replay. Their shared initial evaluation is 71.9% (the same
weights had scored 71.1% in the earlier training run). None improves on its
starting checkpoint. Do not attribute a control gain to the auxiliary or to
corrective replay from these data; matched-reset results and multiple seeds
are still needed. The original 1,000-iteration continuation finished at 57.8%,
also below its preserved best checkpoint.

The matched-reset comparison scored 68.3% for the frozen reference and 70.8%
for its unmodified repeat, 59.2% for no auxiliary, 55.8% for corrected replay
and 52.5% for continued JEPA. Ten-step hold rates are respectively 65.0%,
67.5%, 49.2%, 51.7% and 46.7%. All saved initial states and tactile histories
are exactly equal; actions replay within 0.000006 using permitted inputs.
Corrected-minus-JEPA success difference is +3.3 percentage points with an
exploratory grasp-bootstrap 95% interval [-8.3,13.3]; no-aux-minus-JEPA is
+6.7 points [-3.3,18.3]. Neither supports promoting the tested change.
Preserve the reference. Continued training with the current replay/auxiliary
recipe is not justified solely by the earlier learning-curve improvement.

## Cycle 7: goal-independent predictive memory

Two 200-iteration pilots replace the goal-conditioned GRU with a GRU that sees
only tactile embeddings and previous executed commands. The requested goal
enters the policy head after recurrent inference. Both use identical encoder,
GRU/head initialization, 2,000 original demonstration updates, 128 simulation
environments, five-step action decisions, anchor weight 1.0 and seed 1.
Both predictor modules are constructed in a fixed order before selecting the
active one, preserving common initialization and pre-learning RNG states.

`goal-free-encoder-jepa-seed-1` retains the one-step encoder-only auxiliary.
`goal-free-memory-jepa-seed-1` predicts terminal tactile embeddings at uniformly
sampled 1/3/5-step horizons from recurrent memory and the executed action
sequence. It predicts a residual from the stop-gradient EMA encoding of the
current terminal frame. Future targets repeat only the endpoint force frame,
so they do not overlap the observed history. A horizon code and explicit action
mask distinguish zero commands from padding. Auxiliary weight remains 0.1,
with the same encoder variance/covariance regularization. No pose or goal
enters the memory or predictive head. The control objective still uses
pose-derived rewards and a privileged critic during training.

Tests verify exact goal invariance of memory, causal prefix invariance,
sequential/batched recurrence, action/target horizon alignment without crossing
episodes, masked padding, auxiliary gradients reaching memory and encoder but
not the goal head, and deployment checkpoint round-trip. These architectural
properties do not prove a task-agnostic representation or physical improvement.
The pilot changes prediction horizon and predictor context together; separate
horizon/context ablations and multiple seeds are needed if it shows promise.

The encoder-only goal-independent arm finished at 39.8% pooled validation.
On its final rollouts, one-step prediction/persistence MSE ratio is 0.999 and
shuffled/correct action ratio is 1.030. Its EMA target feature effective rank
is 6.62 (mean feature standard deviation 0.77). This objective has not learned
a materially better predictor than persistence on these rollouts. The matched
memory arm retains its full declared budget; inspect both its physical scores
and horizon-specific prediction audits before choosing a follow-up.

Frozen-feature linear orientation probes are an additional post-hoc diagnostic.
They use identical refined-teacher paths (46 training and ten validation
grasps), fixed ridge penalty 1.0 and training-only feature standardization.
No pose label updates the actor, and no goal is a probe input. The encoder-only
arm's mean validation rotation-vector error is 9.86 degrees from current raw
forces, 10.41 from raw history, 8.41 from its encoder and 5.96 from memory.
A command-history summary reaches 3.49 degrees. Teacher commands themselves
reflect privileged feedback, so this strong baseline does not establish that
an open-loop command-only controller could achieve the same accuracy. Keep
probe decodability distinct from the final quaternion control criterion.

## Cycle 8: frozen-representation generalization study (2026-11-17)

New isolated protocols and results:

* `docs/contact-jepa-protocol.md` / `docs/contact-jepa-results.md`: three seeds,
  six pretraining controls and 10,800 main continuous evaluation episodes under
  sensor shifts. Contact-preserving masks and sensor-invariance consistency did
  not establish a JEPA advantage in imitation-only deployment. All negative
  arms and final checkpoints are retained.
* `docs/contact-jepa-online-protocol.md` / `docs/contact-jepa-online-results.md`:
  matched online policy learning with frozen original JEPA, contact-masked JEPA,
  predictive reconstruction and random encoders; 640,000 transitions per arm
  and seed. Compare fixed final checkpoints, with no extra auxiliary learning.
* `docs/contact-jepa-friction-protocol.md`: prospective friction 0.6/1.4 checks
  after training at friction 1.0; all methods and seeds are included.

Research artifacts are under `runs/contact-jepa-v1` and
`runs/contact-jepa-online-v1`. Deployment exports contain JEPA actors only, omit
training critics/predictors/optimizers, and are labelled unpromoted experimental
candidates. Existing historical models and deployment choices are preserved.
These development measurements cannot establish universal, cross-task or
novel-object JEPA superiority.

## Research context (references)

[V-JEPA 2](https://arxiv.org/abs/2506.09985) motivates action-conditioned latent
prediction and planning. [Tactile-JEPA](https://arxiv.org/abs/2609.24385) and its
[official implementation](https://github.com/E-Kovtun/tactile) provide the
distributed tactile representation context. The terminal-target/residual pilot
is a local hypothesis motivated by this repository's measured history-overlap
failure, not a result established by those papers.
