# R-LeWM

R-LeWM trains a random-initialized shared ViT-Tiny, a multimodal causal GRU,
and an adaptive-normalization Transformer for action-conditioned latent
prediction. Physical heads supervise observed and imagined rotation, position,
excursion, and native failure. CEM plans directly through the resulting world
model. The deployed control path consists of the sensory encoder, recurrent
history, predictor, physical heads, and planner.

The two-A4000 allocation runs separate simulator collection shards, splits 16
training lanes across the two GPUs, and computes SIGReg and the physical loss
reductions over the gathered batch. BF16 convolutions and attention, fused AdamW,
and visual activation recomputation keep the ViT-sized workload within memory
limits. The offline validator encodes independent lanes on both GPUs. Isaac
counterfactuals and closed-loop CEM use the primary GPU.

The Stage 1 dataset lacks the post-action terminal observation in failure cases.
New replay also records pre-action frames. Failure labels train the imagined
arrival, and losses that require the missing physical observation exclude that
arrival. Stage 1 excursions are excluded from the excursion head loss because
the original shards do not contain the native reset-position excursion label.

The matched-prefix ranking bank records candidate outcomes and compares each
reconstructed starting state against its reference pose, joint state, and joint
velocity. The oracle cost is the best realized cost over that matched candidate
set. Checkpoint selection uses accumulated rotation, 8-decision relative-motion
error, and failure discrimination on development episodes. Ranking is measured
on the selected checkpoint before the gate. The campaign produces one
production model and evaluates independent locked manipulation goals only after
qualification and bounded adaptation.

## Run and resume

```bash
bash scripts/rotation_supervised_lewm/launch.sh
```

The launcher records both Slurm jobs in
`runs/rotation_supervised_lewm/jobs.tsv`. It uses
`/fs/nexus-scratch/shane10j/rotation-supervised-lewm` by default. Pass an
alternate run directory as the first argument for an isolated run. Reusing the
same run directory resumes collected shards and saved training state.
Qualification, selected-checkpoint hashes, evaluation JSON, and measured plots
appear in the run directory.

R-LeWM adapts the original LeWorldModel's AdaLN conditioning and SIGReg
quadrature. It uses shorter, right-aligned masked history windows, a narrower
attention projection, and a causal multimodal GRU. The registered official
repository revision is recorded in `resolved.json`.
[Official LeWorldModel implementation](https://github.com/lucas-maes/le-wm)
