# Multimodal representation qualification

Slurm runs S0, J0 and J1 as the three tasks of one job array. Each arm uses 16 persistent episode lanes with 64-decision truncated backpropagation. Four sequential microbatches fit the effective batch on one A4000. Run the integration phase first. Production uses a fresh common initialization and a 5,000-update budget.

S0 uses the clean physical loss. J0 uses same-time masked-context JEPA with a full-input EMA teacher. J1 adds the clean physical loss and measures gradient magnitudes on the shared recurrent layer and projection. All three reuse the absolute-pose diagnostic's visual backbone. The frozen AP-JEPA teacher is an evaluation reference on the 32 selected, independently recorded episodes.

The Stage 1 and diverse manifests retain their reset-group boundaries. The available 320 E3 production replay archives contain tactile and hand observations but omit both RGB cameras. They cannot supply full-information examples for the matched objectives. Training uses Stage 1 exploration for that cohort. Velocity references for recordings that lack simulator velocities come from finite differences at the 30 Hz decision rate.

Each checkpoint probe fits a linear and a small MLP readout for 200 updates per branch and mask level, with common examples, initializations and sampled indices. The probes run on detached latents. Evaluation separately measures context, EMA and predicted embeddings when present. The EMA always sees full observations. Blind context receives no image content at reset or later. Historical T2 numbers provide context because its bank, budget and model differ.

## Corrected masking and frozen diagnostics

The masking API takes integer quarter counts from 0 through 4. Both cameras use 64 ranked patches, and a count of 4 masks every patch before visual encoding. Evaluation creates a new context history at reset. The EMA receives intact observations and uses its own recurrent state.

Run the CPU protocol checks with `.venv/bin/python -m scripts.representation_qualification.test_protocol`. The external CPU thread count can be limited with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`.

The continuation array runs three analysis roles against the existing encoder checkpoints. Role 0 regenerates the comparable probes at the seven requested updates, compares native readouts with frozen probes and saves paired episode bootstraps. Role 1 tests blind rotation composition, causal representative tracking, incremental integration, a direct probe and privileged localization variants. Role 2 tests retrospective state recovery, tactile and command ablations, latent discrimination and gradient alignment. The report job depends on all three role-completion markers. All role directories preserve the training, development and additional holdout manifests.

Legacy masking evaluations remain historical artifacts. The original evaluator sent fractions to a quarter-count API, so its claimed blind results retained 75% visual content. Corrected results carry the integer-quarter protocol identifier. The legacy report path checks for this identifier and the continuation marker.

## Reallocated reliability sweep

The S0 and J1 reliability jobs reuse checkpoints 2,000 and 5,000. Each checkpoint and mask pair caches causal frame latents and aligned labels once. The clean and blind caches have separate identities and store the source checkpoint hash. The fit sets are balanced nested subsets of 48, 128 and 256 episodes. The 128-episode runs repeat with three initialization seeds. Checkpoints at 200, 500, 1,000 and 2,000 probe updates are scored, and the lowest independent validation loss selects the early-stopped readout. The final evaluation bank is excluded from all fit and checkpoint selection decisions.
