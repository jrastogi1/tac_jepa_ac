# Cached extended student training

The cache stores the frozen teacher embedding for each valid replay endpoint
in the existing train and validation episodes. Both continuations share these
embeddings. The original window metadata still selects the same-state
alignment target and the five prediction endpoints, including clipped tail
endpoints and the unchanged validity mask. Cache construction uses the
original normalized command history, multimodal teacher preprocessing,
and BF16 forward pass.

The prep job measures target, loss, and gradient agreement on matching
training and validation minibatches for both model variants, including
truncated prediction windows. It tests increasing microbatches while
preserving the old prediction-loss weighting over eight-example groups.
The verified configuration is mandatory before enabling the cache with
`PUSHT_TEACHER_CACHE`. Cached training reads compact sensory and target
arrays from RAM and leaves the original global batch and validation
sampling unchanged.

The original checkpoints contain model and AdamW states. The runs use
constant learning rates, no scheduler or gradient scaler, and per-update
RNG seeds derived from the global step. New checkpoints additionally
serialize the CPU and CUDA RNG states. The original step-derived seed rule
still determines the next update.

Use `python -m benchmarks.tactile_pusht.cache_report runs/tactile-pusht`
after handoff to refresh the compute ledger. It separates original 12k
training, uncached continuation, cache construction, optimized updates,
and completed closed-loop evaluation episode time. Original internal
validation and data loading share the original elapsed-time residual.
