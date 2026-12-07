# Fair BC variants for hybrid JEPA

Submit from the JEPA-Tactile repository root. The job requests two dedicated
RTX A4000s. It has no Slurm dependencies.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
root="$PWD/runs/tactile-pusht"
out="$root/fair-bc-variants"
mkdir -p "$out"
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/fair_bc_variants.sbatch "$root"
```

The batch job runs a reduced end-to-end smoke in a separate directory.
Production then trains BC-Explicit from scratch for 12,000 global updates
using the original masked action loss, AdamW, constant learning rate, BF16,
training-window sampler, and global batch of 64. The two added features are
target pusher x/y, normalized with training proprioception statistics. Both
the archived goal embeddings and synchronized replay arrays are reused.

Independent evaluation workers claim episodes and commit atomic results.
Reuse the same output directory to resume. The validation matrix includes
execution intervals 1, 5, 10 and 25 for unrefined BC, and all requested cost
weights at E=10 and E=25 for both refined policies. The frozen JEPA configurations
are verified against the expanded planning manifests. Practical and E=25
selections are locked before generating the fresh, source-disjoint bank.

CEM uses the original Gaussian and elite update implementation, centered
on the BC proposal, with an objective-based safeguard for that proposal.
Zero weight bypasses refinement. The optional exact control uses the
rank-one terminal quadratic optimum. The actual prefix diagnostic measures
pusher error change during the executed prefix, while the analytical
counterfactual prediction uses the full 25-action planning horizon.
