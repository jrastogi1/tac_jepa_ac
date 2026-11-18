# Grasp PPO with staged progress reward

`configs/grasp-ppo-staged.json` selects a separate reward condition. Original paper-reward configs and completed results remain available.

Per control step:

```
r = 10 * (previous_mean_tip_distance - mean_tip_distance)
  + 0.1 * at_least_two_fingers_touch_object
  + 20 * (lift_displacement - previous_lift_displacement)
  + 20 * ever_lifted * (previous_goal_distance - goal_distance)
  + 100 * success
  - 0.001 * sum(abs(joint_velocity))
```

Distances are meters. Lift displacement is signed object-center Z minus initial resting Z, reset each episode. Progress uses the immediately preceding control step and can be negative. There is no best-so-far clipping or stationary height reward. `ever_lifted` becomes true after a 0.10 m displacement above initial resting height and stays true for the episode; the existing evaluator still requires object/hand contact and goal tolerance for success. Success terminates the episode, making its bonus terminal.

The contact signal counts distinct fingers using the object contact sensor's explicit palm/link filters: four links per finger, force norm greater than 0.01 N on any link, at least two fingers. Palm and shelf contact do not count. This is a multi-finger contact proxy, not force closure. It pays every contacting step as requested, so a stationary multi-finger hold can still earn contact reward.

Actor inputs remain current force/proprioception only; the critic receives the same privileged simulator features as the previous baseline. Reward state is not passed to the actor. The privileged critic does not observe every history-dependent reward accumulator, so it is not a complete Markov state oracle.

Training starts from random weights, rather than the previous reward's checkpoint. The user clarified that the budget is 1000 total environment steps, using 256-step rollouts and four PPO passes per rollout; the final partial rollout is trained. A 16-step simulator smoke test uses separate random weights and output. After training, ten deterministic evaluation episodes use seeds 10000–10009. One GPU has a one-hour allocation limit; this is not a runtime guarantee. Run `sbatch scripts/train_ppo_grasp_staged.sbatch` from the project root.

CPU reward checks: `.venv/bin/python scripts/validate_staged_reward.py`.
