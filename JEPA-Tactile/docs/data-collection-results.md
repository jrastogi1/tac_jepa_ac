# Collected proposal training data

The bounded simulation pilot is complete: **68 episodes, 8,996 transitions**,
with measured actor tactile contact in **52 episodes**. It covers 12 YCB objects,
door opening and valve rotation. Model training has not been performed.

| Dataset | Train | Validation | Held-out object test |
| --- | ---: | ---: | ---: |
| Full causal replay episodes | 42 | 14 | 12 |
| Full replay transitions | 5,658 | 1,547 | 1,791 |
| Contact-rich fusion episodes | 28 | 12 | Excluded |

The fusion view contains **968 observations**, **894 with current contact
(92.4%)**, compared with 17.2% in the full training/validation
replay. It keeps one contiguous segment per source episode and the same reset
split. Full trajectories, failures and free-space negatives remain available
for the predictor. Three unseen objects are quarantined from training.

The door curriculum adds normal resets chosen by workspace geometry; it is
explicitly flagged and is not a full-workspace success benchmark. Both teacher
privilege and the lack of magnetic calibration are retained in provenance.

## Artifacts

- `data/proposal-v1/replay/`: full training/validation dynamics replay.
- `data/proposal-v1/fusion_replay/`: contact-rich representation replay.
- `data/proposal-v1/test_objects/`: three unseen objects, 12 episodes.
- `data/proposal-v1/manifest.json`: per-file checksums, exact coverage, phases,
  curricula, failures, reset splits and end reasons.
- `data/proposal-v1/training-readiness.json`: real loader/forward checks.
- `data/proposal-v1/provenance/`: source snapshots, layout, configs and pins.
- `docs/data-collection-results.json`: compact versioned coverage summary.

The finalizer passed with exit 0: schema, finite values, normalized bounds,
causal T/T+1 alignment, reset boundaries, parent-view lineage and held-out
object exclusion. The real loaders produce action batches `[4,4,22]` and the
force-native representation produces finite `[4,128]` latents in both splits.
The current collector's immediate SDK shutdown separately passed a four-step
GPU check with exit 0. Earlier teardown-stalled workers were released only
after their saved archives passed validation; details and source versions are
recorded in `provenance/execution.json`.

## Limits before research-scale training

This dataset supports the explicit **force-native** fallback. The frozen
pretrained magnetic Xela path still requires measured force/magnetic calibration.
Contact labels indicate any sensed surface, including supports; they do not
prove target grasp quality. The bleach-cleanser validation episode has no
measured contact. Door training contact remains sparse (about 6.1% of frames),
although contact-bearing sequences now exist in both splits.

There were no completed grasp/transport or door tasks; two valve episodes
completed under the privileged scripted teacher. These are data-collection
outcomes, not learned-policy or DexTouch-equivalent performance claims.
Use this pilot to begin representation/dynamics development, then expand
contact diversity and task progress before making policy-quality claims.
See [the data plan](data-collection.md) for acquisition and training commands.
