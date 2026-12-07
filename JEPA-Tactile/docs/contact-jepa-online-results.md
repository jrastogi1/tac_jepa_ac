# Contact-JEPA generalization results

Fixed final checkpoints; three declared training seeds, 4 arms. All entries are development results on reused validation grasps. Locked test examples were excluded from fitting, normalization, evaluation and selection.

Completed policy fits: 12/12. Completed physical arm/condition evaluations: 60/60.

## Continuous physical success

| Arm | Seeds | Clean | Gain 1.4 | Dead middle finger | Delay 2 | Noise 0.02 | Shift mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| terminal | 3 | 35.3% | 34.7% | 29.4% | 38.3% | 34.4% | 34.2% |
| contact | 3 | 32.5% | 32.8% | 8.1% | 32.5% | 31.9% | 26.3% |
| mae | 3 | 34.2% | 34.4% | 26.4% | 33.9% | 36.1% | 32.7% |
| random | 3 | 31.7% | 30.3% | 22.5% | 29.7% | 27.5% | 27.5% |

## Paired physical contrasts

Percentage-point differences in mean success across the four sensor shifts. Intervals resample training seeds and grasp clusters independently (10,000 crossed bootstrap draws); only three seeds and ten reused grasps limit interpretation.

| Contrast | Seeds | Difference pp | Bootstrap 95% interval pp |
|---|---:|---:|---:|
| terminal − mae | 3 | +1.53 | [-5.14, +7.50] |
| terminal − random | 3 | +6.74 | [-4.93, +17.99] |
| contact − terminal | 3 | -7.92 | [-17.36, +3.34] |
| contact − mae | 3 | -6.39 | [-12.92, +3.68] |
| contact − random | 3 | -1.18 | [-10.42, +7.71] |

Each final policy received 100 PPO iterations / 640,000 additional transitions, with the pretrained encoder frozen, no online JEPA auxiliary, and common training-only imitation anchor. Encoder state is checked unchanged at every saved checkpoint. These are final iteration-100 checkpoints, not validation-selected best checkpoints.


## Solver variation and deployment-input audit

Seed 1: clean reference 41.7%, repeat 40.0%; maximum action reconstruction error from permitted inputs 5.4e-07.
Seed 2: clean reference 36.7%, repeat 38.3%; maximum action reconstruction error from permitted inputs 4.8e-07.
Seed 3: clean reference 27.5%, repeat 28.3%; maximum action reconstruction error from permitted inputs 4.5e-07.

## Interpretation

The candidate deployment policy uses a JEPA encoder and only tactile histories, self-issued commands, and the requested goal. Privileged teacher labels are training-only and common to every arm. Random and predictive-reconstruction arms are research controls.

The original JEPA has a small mean advantage over predictive reconstruction under sensor shifts; its paired bootstrap interval includes zero. This does not establish a reliable JEPA-over-reconstruction advantage. Physical friction shifts are reported separately in [contact-jepa-friction-results.md](contact-jepa-friction-results.md). Novel-object, cross-task and real-robot transfer remain untested.

![Mean success and individual training seeds](contact-jepa-figures/generalization.png)
