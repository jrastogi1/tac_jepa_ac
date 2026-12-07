# AP-JEPA

The current executable stage audits the reconstructed full-information teacher.
Three independent one-GPU Slurm shards run the calibrated two-view tracker
and action-diverse pose prior over registered evaluation episodes. A dependent
CPU job aggregates geometry, reset-relative orientation, palm-relative
position, and confidence coverage. Coverage counts every scored frame. The
offline cohorts include a Stage 1 exploratory proxy and up to 120 decisions
per episode. This audit is an early rejection test.

The package also defines the symmetry-invariant teacher descriptor, teacher
embedding networks, isolated student histories, and arm-specific exploration
reward. The teacher embeddings are untrained. Independent live qualification,
target generation, and the three production arms still require integration.
The audit cannot authorize student production on its own.

Run the audit from the repository root with
`bash scripts/active_perception_jepa/launch.sh`. Job IDs are in
`runs/active_perception_jepa/jobs.tsv`. Artifacts are in
`/fs/nexus-scratch/shane10j/active-perception-jepa`.
