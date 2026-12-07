# Targeted Push-T follow-ups

The follow-up runs in one Slurm allocation with two RTX A4000 GPUs.
Independent evaluations and the two student continuations run in parallel.
Validation selections gate the experiments that use them, and all choices
are frozen before the final bank is evaluated. Existing pilot artifacts supply the checkpoints, data,
and validation bank. Each completed episode writes an atomic result. If the
allocation ends, submit the same command with the same output directory to
reuse completed evaluations and resume continuation checkpoints.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
out="$PWD/runs/tactile-pusht/followup"
mkdir -p "$out"
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/followup.sbatch "$out"
```

The campaign uses a per-source-episode CEM seed of 42 plus episode ID for
paired comparisons. The historical pilot advanced one RNG stream across
episodes. The original 25-command execution interval, latent objective and
full CEM budget are included in the new validation sweep. There is no warm
start. Episodes continue to the 50-action limit and record the first success.

Contact initialization replays held-out expert prefixes to produce a real
simulator state. Contact-only keeps the current authentic touch sample.
Contact-plus-history retains the last eight observations during initialization.
Recent-contact starts have touch in the preceding seven observations and
no current touch. No-history starts have no touch in that window. Diagnostic
starts exclude initially successful states and approximately match pusher,
block and angular difficulty within eligible source episodes. The report
retains achieved counts and measured initial errors.

The final bank is seeded independently, excludes all registered pilot splits
and the official evaluation episodes, and is only evaluated once all
validation choices are frozen. Online shuffling substitutes a consecutive
held-out donor stream. The teacher's offline goal stays fixed. Continuations
restore the two final 12,000-update model and AdamW states and use the existing
step-derived seeds, constant learning rates and BF16 setup. Frozen targets
are recomputed as in the parent runs. No scheduler or gradient scaler was
used by those runs. The extended artifacts include 1,500-update snapshots,
pure optimizer-step time, and held-out validation and test measurements.

The CPU smoke command takes the same paths as the batch job and adds
`--device cpu --smoke` with a separate output directory. It uses a reduced
CEM budget to check action packing and interval semantics. The production
job runs a five-episode smoke comparison at the full CEM budget before the
50-episode sweeps.
