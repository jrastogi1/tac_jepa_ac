# Tactile-only JEPA autoresearch: completed cycle, 2026-11-17

**The measured changes did not establish JEPA superiority over predictive
reconstruction, and the masking/invariance variants were not promoted.**

The research formulation now isolates representation transfer: pretrain without
pose labels, freeze the encoder, match policy architecture, training-only
teacher labels and online interactions, and compare fixed final checkpoints
under declared sensor and physical-friction shifts. Deployment candidates use
JEPA encoders and tactile histories, self-issued commands and an explicit
relative goal. No vision, joint observations, object pose, critic or predictor
is an actor input. Non-JEPA actors are scientific controls.

## Measured results

All values below are continuous reorientation success rates, averaged over
three independent training seeds and ten validation grasp clusters. Every
online policy receives 640,000 additional transitions with its encoder frozen.

| Representation | Nominal | Four sensor shifts | Two friction shifts |
|---|---:|---:|---:|
| Original endpoint-target JEPA | 35.3% | 34.2% | 29.2% |
| Contact-masked JEPA | 32.5% | 26.3% | 28.1% |
| Predictive reconstruction control | 34.2% | 32.7% | 28.1% |
| Random features control | 31.7% | 27.5% | 22.5% |

Original JEPA minus reconstruction: **+1.53 percentage points** under sensor
shifts (paired crossed-bootstrap 95% interval **[-5.14,+7.50]**) and **+1.11
points** under friction shifts (**[-5.97,+7.36]**). Both intervals include zero.
JEPA minus random features under friction shifts is +6.67 points
([+0.28,+12.36]), a preliminary result against that weaker control. It does
not establish an advantage over reconstruction. All intervals are exploratory;
three seeds and reused validation grasps limit the claim.

The first stage completed six arms across three seeds, including an augmented
sensor-consistency JEPA and shuffled-action control. Imitation-only physical
success was low in every arm, despite action-sensitive predictors. Contact
masking and sensor-invariance consistency did not establish an improvement.
The second stage therefore added matched online control learning to four arms.
All negative results and intermediate checkpoints remain available.

## Evidence and artifacts

* [Stage 1 protocol](contact-jepa-protocol.md) and [complete results](contact-jepa-results.md).
* [Frozen-encoder online protocol](contact-jepa-online-protocol.md) and [complete results](contact-jepa-online-results.md).
* [Prospective friction protocol](contact-jepa-friction-protocol.md) and [complete results](contact-jepa-friction-results.md).
* [Standalone figure](contact-jepa-figures/generalization.svg), with individual seed points and saved numeric data.
* Source/data hashes, histories and artifact audit: `runs/contact-jepa-v1/`.
* Online checkpoints, continuous rollouts and JEPA-only deployment exports:
  `runs/contact-jepa-online-v1/`; export manifest is `deployment/manifest.json`.

Completed 18 initial policy fits and 12 online runs, 7.68 million online
transitions, 20,880 main evaluation episodes and 1,440 reference-repeat
episodes. The nine main training/evaluation array tasks all exited 0. Startup
job 8450480 was cancelled before training artifacts existed to replace a weak
index-finger stress condition using train-only contact statistics; the change
is recorded in the stage-1 protocol.
Original datasets, historical checkpoints and deployment choices were preserved.

Checks pass for causal corruptions, contact preservation, goal-independent
memory, source snapshot hashes, cross-stage grasp split isolation, identical
critic initialization and training data within seed, unchanged frozen encoder
and normalization state, and exact deployment export round-trip. Continuous
actions are reproduced from permitted inputs alone (maximum error <0.000001).
The exports omit training critics, predictors and optimizers and are labelled
**unpromoted experimental candidates**.

The shared NPZ contains all splits; its observation arrays are loaded into
storage, but test indices never feed encoders, normalization, losses, evaluation
or selection. Privileged shared-state arrays are not loaded as training inputs.
Training rewards/critics and imitation labels do use explicitly declared pose
supervision, identically across controls.

## Interpretation and next formulation

This is fixed-wrist reorientation with 16 link-level world-XYZ normal force
resultants, not a full tactile skin or real-robot experiment. The object and
task are unchanged. Friction 0.6 and 1.4 are unseen during training; sensor
shifts alter gain, missing middle-finger channels, delay and noise. Resets are
paired measured states and histories, but hidden solver caches are not restored
exactly. Reference repeats and initial-contact diagnostics are reported.

The next concrete hypothesis is to predict **non-overlapping future tactile
motion clips** with goal-independent, action-conditioned memory, instead of
repeating a single endpoint frame. Its exact formulation and matched controls
are in [contact-jepa-next-formulation.md](contact-jepa-next-formulation.md).
That proposal is not yet a tested improvement. A stronger generalization claim
also needs diverse training objects/dynamics and locked unseen object/task
families, with matched frozen-encoder adaptation budgets.

The mask experiments were inspired by
[Tactile-JEPA](https://arxiv.org/abs/2609.24385); sensor-transfer evaluation by
the November 9 [LingBot-Touch](https://arxiv.org/abs/2611.12806) report; action
conditioning by [V-JEPA 2](https://arxiv.org/abs/2506.09985). The local experiments
are not reproductions of those papers or evidence that their results fail.
