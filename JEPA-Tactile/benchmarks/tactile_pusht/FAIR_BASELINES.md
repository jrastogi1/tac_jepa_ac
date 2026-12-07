# Scratch JEPA and behavioral cloning baselines

Submit from the JEPA-Tactile repository root. The batch job requests two RTX
A4000s under the medium QoS and has no scheduler dependencies. Both GPUs run a
reduced end-to-end smoke first. Full training starts automatically after its
successful exit. Resubmit the same command and output path to resume.

```bash
export PUSHT_RUNTIME=/cmlscratch/shane10j/data/tactile-pusht
export PUSHT_DATA=/fs/nexus-scratch/shane10j/tactile-pusht
root="$PWD/runs/tactile-pusht"
out="$root/baseline-comparison"
mkdir -p "$out"
sbatch --output="$out/slurm-%j.log" benchmarks/tactile_pusht/fair_baselines.sbatch "$root" "$out"
```

The ranks evaluate contiguous halves of each bank. The planner seed is 42 plus
the source episode identifier. Episode records commit atomically. The merge
checks ordered episode, start, and goal identifiers against the bank. Full CEM
uses 300 candidates, 30 elites, 30 iterations, and 25 executed raw actions. BC
executes its selected prefix of the predicted action chunk and replans with the
same fixed goal. During training the loss masks targets beyond the goal. At
inference there is no privileged remaining-distance input or termination
signal, and the rollout continues to the shared 50-action limit.

The adapter uses a global batch of 256. BC uses the parent JEPA global batch
of 64. Both use two-rank DDP with one synchronized optimizer step per update.
Rank zero saves resumable checkpoints and metrics. Per-job GPU telemetry,
evaluation runtime, and training compute measurements are written separately.

Goal-cache training inputs use synchronized replay renders and replay pusher
proprioception. Inference uses the historical archived reference image and
its matching pusher proprioception, as in the teacher-distilled baselines.
The final-bank self-goal controller replays the held-out expert prefix where
no sensory sidecar already exists. This takes place in the new output directory.
All experimental checkpoints and the consolidated report are written under
the new output root.
