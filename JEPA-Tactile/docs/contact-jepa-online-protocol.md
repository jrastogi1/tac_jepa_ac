# Contact-JEPA online policy stage, 2026-11-17

Declared during stage-1 physical evaluation, before any stage-2 training.
Early stage-1 physical success was low across learned and random encoders.
Thus imitation-only deployment is an inadequate basis for a representation
generalization claim. This stage increases control experience equally.

Train policies with fixed encoders from stage 1: `terminal`, `contact`, `mae`,
`random`, seeds 1/2/3. The augmented invariant JEPA did not show a clear early
benefit; its complete stage-1 results remain reported. Choosing this follow-up
from development outcomes does not turn development conditions into a test set.

Every arm receives 100 PPO iterations, 128 environments, 50 physical steps per
iteration (640,000 new transitions), five-step action decisions, original
training-only imitation anchor weight 1.0, log standard deviation -1.8, and no
JEPA auxiliary updates or extra BC warm-start. The critic, action exploration,
data sampler and reward use the same initialization/recipe within a seed.
Encoder weights and their normalization stay frozen. The exact stage-1 actor
initialization is hashed. The original goal-independent memory PPO trainer is
copied to a new standalone file, preserving historical source.

Privileged pose is used for training rewards, critic and teacher labels only.
Deployed policies use tactile observations, self-issued previous commands and
an explicit relative goal. A JEPA arm remains required for the final candidate;
reconstruction and random arms are scientific controls.

The predeclared evaluation checkpoint is `latest.pt` at iteration 100. Best
development checkpoints are retained by the inherited trainer but are not used
for the comparison. Evaluate all four arms under all five original sensor
conditions and repeat the terminal/clean reference. Keep stage-1 and stage-2
results separate. An advantage must be assessed against both reconstruction
and random features, including clean competence and per-seed/per-grasp outcomes.
No test, new object, task or real-robot claim follows from these measurements.

Job bounds: at most two simultaneous GPUs, 45 minutes per seed, scheduled after
all stage-1 jobs finish. Retain all negative results and exact source snapshots.
