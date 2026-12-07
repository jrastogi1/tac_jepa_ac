# Frozen Push-T planning optimization

Run from the JEPA-Tactile repository root. The allocation has two independent
rollout workers. A reduced smoke evaluation uses separate output and gates the
full suite.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
root="$PWD/runs/tactile-pusht"
out="$root/planning-optimization"
mkdir -p "$out"
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/planning_optimization.sbatch "$root" "$out"
```

Resubmit with the same paths to reuse locked manifests, verified goal
embeddings and completed episode files. The full run screens all valid H/E
pairs and pusher weights on validation only. It locks the finalists before
fresh-bank and retrospective generalization evaluation. Extra workspace
penalty runs are separately labeled diagnostics.

The analytical pusher model uses only observed pusher position and velocity,
candidate commands, and the simulator's known PD constants. It performs no
simulation inside CEM. The original Gaussian CEM uses unbounded normalized
candidates, and the simulator receives their inverse-normalized commands
without clipping. The audit stores the actual action and physical traces.
The smoke checks short prefix predictions against the original predictor,
and checks that the 25/25 zero-weight planner selects exactly the original
actions.
