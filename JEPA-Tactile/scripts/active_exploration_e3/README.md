# E3 active tactile-proprioceptive state acquisition

Run from the JEPA-Tactile checkout.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/active_exploration_e3/workflow.py
```

The one-GPU Slurm chain trains the 5,000-update supervised estimator, checks the stock Allegro simulator and runs a shortened alternating PPO pilot, then runs 16 production blocks and generates a locked evaluation report. Every stage in the chain requests one GPU. Its job IDs and resolved configuration are written under `runs/active-tactile-distillation/active-exploration-e3/`. The original multimodal experiments and dataset paths are separate.

The estimator uses F6, measured joint angles and velocities, and the actual previous normalized joint target. Cache `Estimator.initialize_reference` on the first sensory observation, carry the GRU state through the episode, and call `Estimator.predictions` with its reset mask. The actor takes the detached latent, normalized joint measurements, previous command and elapsed fraction. Use the actor mean for deterministic inference or its Gaussian sample for stochastic inference, then apply `online.actuator`. The delta limit is 0.1 in the normalized range [−1, 1]. PPO evaluates likelihoods on the original Gaussian samples. The simulation reward compares the estimator's error immediately before and after an action. Terminal observations are captured before native automatic reset.

Production uses a 128-decision rollout starting at a native randomized reset. Physically failed lanes are masked from subsequent policy and estimator updates. The run reports both total simulator transitions and valid policy transitions. Replay retains a reproducibly sampled subset of complete causal histories per rollout. The E3 phase checkpoints include the actor/critic, estimator, optimizer state, counters, and RNG state. Restart begins from a saved rollout or adaptation boundary with a new episode reset. The in-flight marker gives an upper bound on repeated interactions after interruption.

The development bank has separate reset seeds from the locked 512-episode bank. The report uses the final registered checkpoint and provides the best development block separately. Locked tactile masking and shuffling reuse the learned weights and the locked reset seeds.
