# Best JEPA in-hand reorientation rollouts

Both policies use a frozen JEPA representation with a supervised action-progress predictor, five-step macro CEM (64 candidates, 3 iterations, 8 elites), and contact-risk weight 5. Inputs are tactile history and an explicit relative goal; simulator orientation is used only for offline supervision and scoring.

| Policy | Existing three-seed benchmark | Fresh seed-1 recording batch |
|---|---:|---:|
| Original JEPA | 83/150 (55.3%) | 22/50 (44.0%) |
| Action-conditioned JEPA | 77/150 (51.3%) | 19/50 (38.0%) |

Each clip shows 50 physical actions (1.67 seconds of simulation) at 0.25x speed, with a +15-degree reset-relative world-Y goal. Success requires final orientation error at most 5 degrees and no physical drop throughout the episode. Videos render recorded simulator body poses and add colored object-corner markers for visibility.

These are the first two held-out episodes in the existing evaluation order, using training seed 1. Episode 0 is grasp 22; episode 1 is grasp 61. Both policies fail episode 0 and succeed on episode 1. No episode was searched for after this recording. Fresh results differ from the historical three-seed benchmark; reset restoration does not preserve PhysX solver caches bitwise, and successive simulator runs vary.

- [Original JEPA, episode 1 (success)](original-jepa-episode-1.mp4)
- [Action-conditioned JEPA, episode 1 (success)](action-jepa-episode-1.mp4)
- [Original JEPA, episode 0 (failure)](original-jepa-episode-0.mp4)
- [Action-conditioned JEPA, episode 0 (failure)](action-jepa-episode-0.mp4)

`manifest.json` records checkpoint hashes, episode IDs and measured errors. `*-evaluation.npz` stores all 50 episodes' poses, actions, object states, goals, errors and retention flags. Per-clip `*-poses.npz` files contain the measured poses used by the renderer. `evaluation-summary.json` separates existing benchmark and fresh batch results.

Reproduce from the project root: `sbatch scripts/record_best_jepa_rollouts.sbatch` (the output directory must be new). Capture uses Isaac Sim 5.1; rendering uses the separate 6.0 container. Existing checkpoints and historical evaluation artifacts were preserved.
