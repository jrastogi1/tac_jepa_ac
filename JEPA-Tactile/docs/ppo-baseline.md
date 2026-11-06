# Current-observation PPO baselines

Two separately labeled baselines use a small actor with two 128-unit tanh layers:

- `ppo_observation_critic`: actor and independent critic consume the current 368×3 simulated force frame and 69 proprioceptive values.
- `ppo_privileged_critic`: identical actor inputs and architecture; the critic additionally receives object pose/velocity, goal or handle position, and task progress (grasp lift status, door angles/latch, or valve current/initial angle). These values never enter the actor or its inference API.

Forces use signed `log1p(abs(force)/2)`. Neither baseline uses tactile history, JEPA weights, magnetic calibration, object state as actor input, or a learned world model. Actions are 22 tanh-squashed Gaussian absolute normalized joint-position targets, matching the environment's existing action interface. The critic has independent parameters; no privileged features are shared with the actor.

Both use the existing dense `reward_mode="paper"` task rewards, whose simulator-state access is privileged reward computation in **both** conditions. Reward terms and weights remain in the environment configuration captured with each run. PPO uses GAE (γ=.99, λ=.95), clipping .2, Adam 3e-4, four epochs per 256-transition rollout, minibatches of 64, value loss and a small squashed-policy entropy bonus. Time-limit truncations bootstrap their final observation; physical termination does not. GAE never crosses a reset. Final partial rollouts are trained too.

From the project root on an allocated simulation GPU:

```bash
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic observation --output runs/ppo-grasp-observation --steps 100000
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic privileged --output runs/ppo-grasp-privileged --steps 100000
bash scripts/sim_python.sh scripts/train_ppo.py --task grasp --critic observation --evaluate --checkpoint runs/ppo-grasp-observation/policy.pt --output runs/ppo-grasp-observation/evaluation --episodes 10 --seed 10000
```

Use `door` or `valve` for the other tasks. `sbatch scripts/train_ppo.sbatch` launches all six task/critic combinations with matched training seed/budget and separate evaluation seeds. This is a starting budget, not a convergence claim. Repeat with multiple training seeds for statistical comparison. No jobs are submitted automatically by implementation or validation.

Each new output directory contains `config.json` and `results.json`; training also writes `policy.pt` with actor/critic, optimizer, step count and effective environment configuration. Existing output directories are rejected. Evaluation checks task, critic condition and environment configuration, uses deterministic actor actions, performs no optimizer updates, and writes episode returns and success rate. Training checkpoints are inference artifacts with optimizer state, not exact simulator/RNG resume checkpoints. Incomplete training episodes are reported separately from completed-episode success rates.

CPU validation:

```bash
.venv/bin/python scripts/validate_ppo.py
```

This checks actor input isolation, squashed-action densities, termination/truncation targets and finite parameter updates in both conditions. Simulator integration and task performance require the GPU runtime; CPU checks do not establish policy success or hardware transfer.
