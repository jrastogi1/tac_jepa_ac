# Zero-shot Push-T evaluation

Run from the JEPA-Tactile repository root. Both workers perform independent
inference. The distributed process group coordinates cache completion and
merging. It does not synchronize model gradients or parameters.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
root="$PWD/runs/tactile-pusht"
out="$root/generalization"
mkdir -p "$out"
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/generalization.sbatch "$root" "$out"
```

The allocation first runs the smoke suite. Full CEM uses the checkpoint
configuration and starts only after smoke succeeds. The full run also
executes 20-case physics and disturbance calibrations with fixed expert
commands and 20-case rollout pilots before the main sweep. Resubmission
with the same output path reuses locked banks, goal embeddings and completed
episode rows. If a 21k checkpoint is still unavailable at the end of the
primary sweep, resubmit with a third argument of `extended` once it completes.

Novelty thresholds come from occupancy of training block-position bins and
24 wrapped angular bins. Rare banks are matched to nominal difficulty by
nearest available start-to-goal error. Manifest rows retain the actual
initial distances and expert action magnitudes. Each condition uses unique
unused source episodes and authentic archived goal images.

The original effective contact friction is zero. Friction shifts of ±20%
use an explicit 0.5 effective pusher–block coefficient with a dedicated
paired reference. Mass and inertia shifts are one parameter at a time.
The kinematic pusher is relocated by a calibrated, collision-checked state
intervention. Block perturbations use linear or angular impulse and one
physics substep so nominal damping can act afterward.

The results and compute ledger are in `comparison/`. The consolidated
interpretation is in `REPORT.md`. Run-level GPU assignments and timestamps
are written alongside the Slurm logs.

## Additional 21k allocation

When the primary sweep is still running and both verified cached continuations
have finished, submit an extra two-GPU allocation with the same root and
published output.

```bash
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/generalization_21k.sbatch "$root"
```

The extra workers reuse the existing goal cache and start from the opposite
end of the primary job's 21k schedule. They stage each evaluation cell
separately and publish complete cells atomically. If the primary allocation
has already started a cell, it keeps ownership of its output. Exact duplicate
nominal protocols reuse the same measurements. Planner settings, seeds,
observation inputs and success criteria match the locked suite.
