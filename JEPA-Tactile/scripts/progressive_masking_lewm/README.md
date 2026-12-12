# PM-LeWM

The campaign uses the stock Allegro precision environment, the verified Stage 1
dataset and training-only normalization, and the vendored RSL-RL PPO algorithm.
The recurrent encoder takes F6, measured hand state, the preceding executed
command, and available RGB. Both PPO networks receive the same sensory latent,
hand measurements, reset-relative request, and episode clock. The 600-decision
horizon is a finite terminal boundary. PPO stores the sampled Gaussian action
and scores that action while the simulator executes the bounded command.

The curriculum follows the 25 registered blocks. The default single-card
rollout uses 64 environments and 128 decisions, with 128 PPO updates per block
to make 1,048,576 transitions. Visual encoding uses BF16 convolutions and
channels-last tensors. Masks precede RGB normalization and convolution in
effect, with hidden inputs replaced by the normalized channel mean.
When all online cameras are unavailable, the CNN is skipped. Rendering can
select a subset of lanes when only the frozen target or a diagnostic video needs
images.

Replay records a fixed eight-lane sample by default. It keeps complete episodes
and stores deflated RGB temporal deltas while the online encoder may need
vision. Fully blind replay stores frozen full-information latents, computed
every decision with its own reset reference and recurrent state. The last eight
blocks train the world model on blind-generated replay. Replay sampling and
updates never include the evaluation banks. The report includes the realized
mask distributions and sample counts.

Full-vision qualification checks mixed-axis, half-turn, and Haar terminal
success, retention, numerical isolation, orientation error compared with
identity persistence, and one-step latent prediction compared with latent
persistence and shuffled commands. Masking runs only after qualification.
The historical held-out data are descriptive. The locked final bank uses fresh
resets and the repository's 500 samples per world-Y angle. It runs after
development-based checkpoint selection among the final eight blocks.

## Launch

Run the launcher from the repository root.

```bash
bash scripts/progressive_masking_lewm/launch.sh
```

The launcher submits one RTX A4000 job and writes its ID to
`runs/progressive-masking-lewm/jobs.tsv`. The default output directory is
`/fs/nexus-scratch/shane10j/progressive-masking-lewm`. Pass a path as the first
argument to start a distinct run. Running the launcher with the same directory
resumes a failed allocation from the last saved stage and checkpoint. Isaac
state is recreated at a rollout boundary after an interruption. Wall-time
rollover requests requeue under the same job ID. The exit marker and
`qualification.json` indicate whether the run finished or stopped at the gate.

To use two A4000s on the same node, launch or resume with
`PM_LEWM_GPU_COUNT=2 bash scripts/progressive_masking_lewm/launch.sh`.
The recurrent encoder splits complete episode lanes across the GPUs and
combines their outputs before computing the global world-model loss. PPO
splits its optimization minibatches across the two GPUs. Both GPUs run
feature extraction during validation, and Isaac physics stays on the primary
GPU. The checkpoint format and registered training budgets are unchanged.

The deployment artifact accepts tactile, position, velocity, previous command,
the first two rotation-matrix columns of the requested goal, remaining time,
a reset flag, a 256-dimensional reference per lane, and a GRU hidden tensor of
shape `[1, lanes, 256]`. Set the reset flag and pass zero-initialized state for a
new episode. It returns the deterministic bounded action and the updated
reference and hidden tensors.

## Design references

- [LeWorldModel](https://arxiv.org/abs/2603.19312) motivates end-to-end latent prediction and SIGReg.
- [Privileged Sensing Scaffolds Reinforcement Learning](https://arxiv.org/abs/2405.14853) motivates a rich sensory training target for a partially observed actor.
- [Reinforcement Learning Using Guided Observability](https://arxiv.org/abs/2104.10986) motivates progressive sensory withdrawal.
- [The Power of the Senses](https://arxiv.org/abs/2311.00924) motivates spatial masking as a multimodal robustness diagnostic.
