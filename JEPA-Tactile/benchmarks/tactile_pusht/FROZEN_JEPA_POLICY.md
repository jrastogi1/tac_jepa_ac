# Frozen JEPA policy pilot

Submit from the JEPA-Tactile repository root.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
root="$PWD/runs/tactile-pusht"
out="$root/frozen-jepa-policy"
mkdir -p "$out"
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/frozen_jepa_policy.sbatch "$root"
```

The two workers train independent frozen-encoder heads, then shard rollouts.
The head-only jobs use the same global batch of 64 and seeded window sequence
as the original BC sampler. The existing standard BC checkpoint is reused.
The upstream world models are read unchanged, and only their blind sensory
encoder tensors are loaded. Frozen latents are cached in FP32 using the
original causal observation history. The trainable head uses BF16 on CUDA
with the original masked objective and AdamW schedule.

Resubmit to the same directory to resume from saved optimizer and RNG states.
The locked validation selections and final-12k results are both reported at
the original 10- and 25-action execution intervals. The held-out evaluation
uses the existing 100-episode benchmark bank.
