# Force-JEPA initial training results

Follow-up diagnosis, corrective training and full-length task comparisons are in
[the improvement report](force-jepa-improvements.md). The results below preserve
the original v1 pilot.

The full initial pilot completed under job **8092416**, exit **0:0**. A new
force-domain JEPA was trained from random weights, then frozen into the fusion
and dynamics pipeline. No magnetic encoder weights or calibration were used.

| Stage | Completed |
| --- | ---: |
| JEPA masked-taxel latent prediction + EMA teacher | 1,000 updates |
| InfoNCE tactile/proprioception fusion | 1,000 updates |
| Action-conditioned dynamics | 2,000 updates |
| CEM evaluation | 1 × 60-action episode per task |
| Online predictor adaptation | 1 × 24-action episode and 21 updates per task |

Each online task starts independently from the same offline model. All three
online models changed 62 parameter tensors, kept the entire representation
exactly unchanged, and included their new training reset in a 43-episode replay.
The three new episodes contain 72 causal transitions in total.

## Representation checks

Final held-out masked latent MSE was **0.00595**, versus **0.00611** with zero
context and **0.00621** with shuffled context. Cross-sample feature variation
remained nonzero, but pooled effective rank was about **2** on the small fixed
diagnostic set. Low masked loss alone does not prove useful pretraining.

On the held-out contact views, InfoNCE was **0.143** with real tactile inputs and
**1.371** with zeroed tactile inputs, using identical augmentation randomness.
On unseen-object observations it was **0.935** versus **1.041**. These are
alignment diagnostics, not manipulation performance or proof that JEPA beats
an otherwise matched non-JEPA encoder.

## Dynamics validation

| Input/control | Validation multistep latent L1 | Unseen-object multistep latent L1 |
| --- | ---: | ---: |
| Normal | 0.2201 | 0.2393 |
| Zero tactile | 0.2624 | 0.2752 |
| Shuffled actions | 0.2262 | 0.2461 |
| Persistence | 0.2179 | 0.2484 |

Tactile inputs help this predictor relative to its own zero-tactile ablation.
The model **does not clearly outperform persistence on the validation split**;
its unseen-object advantage over persistence is small. The reports also contain
one-step and horizon-specific errors and a proprioception representation
ablation, with predictor joint-state conditioning retained.

## Control results and limits

All three CEM trials and all three online trials completed without task success.
They are short integration pilots (60 and 24 control actions), not full benchmark
evaluations. Task state is used by the evaluator only; the learned controller
receives tactile/robot observations and the existing task priors. Collection
teachers used privileged poses, which remains disclosed in the source data.

The next scientific priorities are more diverse contact/action trajectories,
stronger task-progress coverage, better held-out dynamics relative to persistence,
and matched non-JEPA baselines. These results demonstrate a trained, connected
force-JEPA pipeline; they do not establish successful manipulation or hardware
transfer.

## Saved artifacts

- [JEPA encoder](../runs/force-jepa-v1/tactile.pt)
- [Fusion checkpoint](../runs/force-jepa-v1/fusion.pt)
- [Offline dynamics checkpoint](../runs/force-jepa-v1/world.pt)
- [Configuration](../runs/force-jepa-v1/config.json)
- Per-task `online.pt` and fresh replay: `runs/force-jepa-v1/online-{task}/`.
- Complete metrics: `runs/force-jepa-v1/results.json` and
  [versioned summary](force-jepa-results.json).
- Frozen-representation and replay checks: `completion-checks.json` in the run.
- [Method, split discipline and reproduction](force-jepa-training.md).
