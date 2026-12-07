# Expanded proprioceptive planning validation

Submit from the JEPA-Tactile repository root.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
sbatch --output="$PWD/runs/tactile-pusht/planning-expanded/slurm-%j.log" \
  benchmarks/tactile_pusht/planning_expanded.sbatch "$PWD/runs/tactile-pusht"
```

Create the output directory before submission if it does not already exist.
The two workers claim independent episode keys and commit outcomes
atomically. Reuse the same output path to resume completed evaluations.
The matched comparison uses the full validation bank, full CEM budget,
and no online vision. The final test bank remains untouched.

Prior trajectories with matching checkpoints, actions, seeds and state/action
instrumentation can be reused. The earlier pilot did not record absolute
pusher and block trajectories, so those cases are reproduced when needed
for the expanded shortcut analysis.

The pusher-only baseline never loads or calls a JEPA model. Direct, straight-line,
and stationary baselines invert the one-command kinematic PD response and
bound their own commands to the environment action range. This does not clamp
CEM or BC. Nominal episode resets begin with an empty tactile history.

The report and paired statistics are generated after the main rollout matrix.
The paired videos render afterward on matching episode IDs.
