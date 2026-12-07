# Next formulation hypothesis: predict non-overlapping tactile motion clips

This is a proposed follow-up, not a tested improvement or a superiority claim.
The masked/invariant variants are measured in the adjacent result reports;
their negative outcomes should not be hidden by this proposal.

The present target repeats a single future endpoint frame across the ten-frame
encoder input. This fixes the old overlapping-history shortcut but discards
future motion within the target. A representation can therefore predict forces
and respond to commands while losing details useful to a control readout.
The matched experiment tests that concern, not its causal explanation.

Use a goal-independent tactile belief and action-conditioned prediction:

\[
b_t = R(E_\theta(x_{t-L+1:t}), a_{t-1}, b_{t-1}),\qquad
\hat z_{t+h}=P_\phi(b_t,a_{t:t+h-1},h),
\]

\[
z^+_{t+h}=\operatorname{sg} E_{\bar\theta}(x_{t+h-L+1:t+h}),
\qquad L=10,\ h\in\{10,20\}.
\]

All target frames then occur strictly after the observed context. Do not use
an overlapping ten-frame target at horizons 1/3/5. Keep action masks and
episode-boundary checks explicit, and audit the predictor against persistence,
history-shift persistence and shuffled commands. Measure effective rank and
physical task outcomes separately.

The deployed action head receives only belief plus the explicit relative goal;
encoder and belief receive no goal, pose, joint observations, object identity
or privileged critic features. Self-issued command history is internal memory,
not an additional sensor modality. JEPA remains the candidate encoder.

Compare the clip-target JEPA to an endpoint-target JEPA at the *same* 10/20-step
horizons, predictive reconstruction with the same encoder/context/action
architecture, and random features. Use equal trajectory support, sample count,
policy architecture, task labels, interactions and selection rule. Ablate
prediction horizon and target clip separately; avoid attributing a combined
change solely to JEPA. Missing-sensor semantics also need care: a training mask
filled with a standardized mean is not the same observation as a failed sensor
reporting raw zero force.

For a stronger generalization claim, collect several training geometries and
frictions, reserve unseen object families and task/goal compositions, and freeze
the test manifest before further choices. Fit task heads at matched label
budgets with frozen encoders, then measure continuous tactile-only control,
contact hold, drops and few-shot adaptation curves across independent seeds.
Predeclare clean task competence before interpreting a small success-rate
change under a shift as robustness.

Action-conditioned future representations are motivated by
[V-JEPA 2](https://arxiv.org/abs/2506.09985); distributed sensor structure by
[Tactile-JEPA](https://arxiv.org/abs/2609.24385); broader sensor transfer by
[LingBot-Touch](https://arxiv.org/abs/2611.12806). The non-overlapping clip recipe
above is a local hypothesis. These papers do not prove that it improves this
partially observed, normal-force-only simulator.
