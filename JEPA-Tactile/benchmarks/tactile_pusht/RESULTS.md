# Progressive cross-modal JEPA on tactile Push-T

## Summary

This one-seed pilot tested whether gradually removing online vision improves a tactile-proprioceptive world model that learns from a frozen multimodal teacher. The teacher retained **98% closed-loop success** on the official 50-episode bank. With online vision removed, progressive masking achieved **40% on validation and 21% on test**. Abrupt removal achieved **14% on validation and 30% on test**. The paired test difference for progressive minus abrupt was **−9 percentage points**, with a 95% paired episode-bootstrap interval of **−19 to +1 points**. The completed pilot provides no held-out evidence that progressive masking improves blind control or compute efficiency. This snapshot covers the teacher and the two completed student runs. The remaining controls are pending.

## Methods

The benchmark uses the official Fast-LeWM Push-T object checkpoint and the original `swm/PushT-v1` environment from stable-worldmodel 0.0.6. The isolated runtime uses Python 3.10.14, PyTorch 2.10.0+cu128, Pymunk 7.2.0, Gymnasium 1.2.3, and Transformers 5.3.0. The Fast-LeWM source is pinned at `2fc3bcafa4396804b0a747878dfe0ebcf14b3fcd`. The checkpoint revision is `f95379fe193c8bfc6a59c9d8437d5052bd72ff71` and the expert archive revision is `655cd446b9929369d7d406001da85c15d1457850`. The checksums and full dependency list are in the source manifest and environment lock. [Source manifest](sources.json) · [Environment lock](environment.lock.txt) · [Reproduction commands](README.md)

### Sensing and data

A passive 32-taxel ring observes Pymunk post-solve impulses on the circular pusher. Each taxel records a normal impulse, a signed tangential impulse and contact occupancy. The sensor shares aggregate arbiter impulse among contact points and interpolates around the ring. This is an approximation to per-taxel force. The stock kinematic pusher has no solver reaction for skipped static-wall pairs. The model receives pusher position and velocity, tactile readings, and already executed commands.

Replay used the recorded initial state and original commands. Across 2,299,366 transitions, the 99th-percentile pusher position error from the independent action-index check was approximately 0.000030 simulator units, supporting the convention that action row `t` causes the next observation. The first tactile reading is zero and invalid. Training uses RGB rendered during replay to keep it synchronized with touch. The archived RGB is used for the official reference evaluation and goal setup.

| Split | Accepted episodes | Observations | Contact transitions | No-contact transitions |
|---|---:|---:|---:|---:|
| Train | 500 | 62,510 | 25,663 | 36,347 |
| Validation | 100 | 12,554 | 5,431 | 7,023 |
| Test | 150 | 19,167 | 7,534 | 11,483 |

All 750 replayed trajectories passed the configured fidelity thresholds. The maximum training replay deviations were 0.000204 simulator units for the pusher, 11.19 units for block position, and 0.179 rad for block angle. These maxima describe outliers, and the row-level diagnostics retain the error over time. Splits are disjoint by source episode, and the 50 official evaluation episodes were excluded from replay splits. New modality normalization was fit on training data, using the official evaluation action scaler for the action stream.

### Model, training and evaluation

The model preserves the pretrained 192-dimensional visual latent and Fast-LeWM action-prefix predictor. A circular tactile CNN and a proprioception MLP feed an eight-step causal Transformer with past commands. A learned residual augments the visual embedding. The first 2,000 updates train new modules with the backbone frozen. The next 3,000 updates jointly refine the new modules and dynamics, with the visual backbone frozen and upstream SIGReg weighted at 0.09.

Both student variants use the same adapted checkpoint, frozen teacher, 500 training episodes and 12,000 updates. The objective combines dense prediction of teacher latents at 5, 10, 15, 20 and 25 raw actions with same-state latent alignment weighted at 0.5. Abrupt distillation removes vision immediately. The curriculum progressively masks normalized image patches and increases complete dropout, spending its final 3,000 updates fully blind. Vision-free inputs bypass the visual encoder. Both checkpoints were selected using held-out blind prediction MSE, at update 10,500 for the curriculum and 9,250 for abrupt distillation.

The planner uses 300 CEM candidates, 30 elites and 30 iterations. It evaluates five blocks of five distinct two-dimensional actions and executes 25 commands before replanning, within a 50-command budget. Blind evaluation uses an offline teacher goal embedding derived from reference RGB and goal pusher proprioception. The online controller receives tactile, proprioception and executed action history. The benchmark counts success when combined pusher and block positional error falls below 20 simulator units and angular error below 20° during the rollout. Final-state errors are measured separately.

## Closed-loop results

![Blind closed-loop success on validation and held-out test](../../runs/tactile-pusht/writeup-blind-comparison.png)

| Controller | Evaluation bank | Success | Mean final block position error | Mean final block angle error |
|---|---|---:|---:|---:|
| Original Fast-LeWM | Official | 49/50 | 4.32 | 0.053 rad |
| Original with consistency cost | Official | 49/50 | 3.72 | 0.042 rad |
| Original with tactile instrumentation | Official | 49/50 | 4.32 | 0.053 rad |
| Full-modality teacher | Official | 49/50 | 5.36 | 0.072 rad |
| Progressive masking, evaluated blind | Validation | 20/50 | 30.84 | 0.342 rad |
| Abrupt removal, evaluated blind | Validation | 7/50 | 42.51 | 0.368 rad |
| Progressive masking, evaluated blind | Test | 21/100 | 33.36 | 0.395 rad |
| Abrupt removal, evaluated blind | Test | 30/100 | 34.65 | 0.339 rad |

The default and instrumented checkpoint produced identical recorded states, rewards and termination flags across all 50 paired rollouts. The teacher passed the closed-loop qualification gate. Its official-bank score and the students’ held-out scores come from different banks.

On validation, progressive masking won 15 paired episodes and lost two relative to abrupt removal, a gain of 26 points with a paired 95% bootstrap interval of +12 to +40 points. On test it won eight and lost 17, a difference of −9 points with an interval of −19 to +1. The intervals resample paired episodes within this seed and do not capture training-seed variation. The reversal makes the held-out bank essential to the interpretation.

### Curriculum progression

These endpoint checks use ten validation episodes per row and the checkpoint at the indicated update. The 50-episode validation and 100-episode test above use the selected checkpoint. Removed vision is the expected fraction under the masking and dropout settings.

| Update | Expected vision removed in masked evaluation | Masked success | Fully blind success |
|---:|---:|---:|---:|
| 1,800 | 0% | 9/10 | 0/10 |
| 3,600 | 32.5% | 3/10 | 3/10 |
| 5,400 | 62.5% | 5/10 | 2/10 |
| 7,200 | 87.5% | 5/10 | 4/10 |
| 9,000 | 97.5% | 6/10 | 4/10 |
| 10,200 | 100% | — | 5/10 |
| 12,000 | 100% | — | 6/10 |

The small validation bank shows improving blind control late in the schedule. It cannot establish the effect of the final 3,000 blind updates independently of continued training.

## Prediction, action sensitivity and compute

The teacher’s best held-out dense prediction MSE was 0.01928 in modality adaptation and 0.01793 in joint adaptation, both at update 1,750 of their respective phase. The blind checkpoint selection losses were 0.40150 for curriculum and 0.37705 for abrupt removal. Both blind models separated recorded actions from shuffled actions. Their average per-horizon MSE over the five prefixes was approximately 0.361 versus 1.455 for curriculum and 0.363 versus 1.449 for abrupt removal. The counterfactual diagnostic identified the best candidate on 11/12 curriculum starts and 12/12 abrupt starts. This diagnostic uses a restricted candidate set and does not predict success under closed-loop CEM. Effective rank was 68.9 for the teacher, 11.7 for the curriculum student and 9.3 for the abrupt student.

| Run | Updates | Logged elapsed time | Logged GPU hours |
|---|---:|---:|---:|
| Teacher modality adaptation | 2,000 | 1.10 h | 1.50 |
| Teacher joint fine-tuning | 3,000 | 1.65 h | 3.30 |
| Progressive curriculum | 12,000 | 6.93 h | 6.93 |
| Abrupt removal | 12,000 | 3.93 h | 3.93 |

The students share 4.80 logged GPU hours of teacher training. The curriculum took about 1.76 times as long as abrupt removal on the logged clock. It includes masked student image encoding and intermediate rollout evaluations, so this ratio combines training and evaluation overhead. The original visual backbone was pretrained on a larger visual dataset. The 500-episode budget refers to the additional multimodal training.

## Limitations and next experiments

The main comparison covers one training seed. Fixed dropout and scratch were training at the snapshot, with the other controls queued. A stronger test would finish those controls, repeat the paired comparison across independent seeds, and use validation to choose the replanning interval before testing. Running contact-initialized and standard rollouts as separate protocols would help distinguish initial localization failures from loss of contact during pushing. A shared final-bank evaluation of the vision-only checkpoint and multimodal teacher is part of the queued comparison.

The benchmark addresses removal of **online** vision while allowing visually derived goal latents. Tactile observations during free motion may carry little immediate information about object pose. The action-ranking diagnostics show that the dynamics respond to commands, while the held-out control scores show substantial room for improvement. The current experiment cannot establish that a longer curriculum or a larger multimodal dataset would change the comparison.

## Run artifacts

The two-GPU teacher ran under Slurm job `8760127` after resuming the adaptation checkpoint from job `8758214`. The primary student array is `8758252`, the control array is `8758316`, and the final comparison job is `8758478`. The run directory is `runs/tactile-pusht` and contains measurements, resolved configurations, checkpoints, episode videos, and replay diagnostics. [Run configuration](config.json) · [Benchmark README](README.md)
