# Vision-masking PushT consolidation and audit

This branch includes the tactile/proprioceptive student, multimodal teacher,
progressive and abrupt masking, DAgger collection/training, inference and
held-out evaluation code under `benchmarks/tactile_lewam`,
`benchmarks/tactile_pusht`, `scripts/final_multiseed`, and
`scripts/abrupt_two_gpu`. The experiment definitions and means are in
`../thesis-figures/paper_figures/source_data/`.

## Packaged inference assets

`vision-masking-assets/models/abrupt-no-adaptation-seed123-inference.pt`
contains the model state only from method C, seed 123, 15k DAgger updates.
It is a strong regular-bank checkpoint (76/100 official successes for this
seed, using Best-of-K). This is a single checkpoint, not a three-seed mean;
it lacks optimizer/RNG state and cannot resume training. The source full
checkpoint is `final-multiseed-2026-12-09-N49EJH/seed-123/C/checkpoints/step-15000.pt`.
The asset directory also contains the exact pinned native LeWAM weights and
config, student normalization and both regular and randomized OOD banks.
See `vision-masking-assets/SHA256SUMS` for integrity checks.

## Dependencies and portability

The original runtime used Python 3.10+, CUDA, and the separately installed
LeWAM revision `85f014f2c7b503dedd2cb2cd195ce573b1c7737a` from
https://github.com/MinghaoFu/lewam. The runtime's relevant observed versions
are recorded in `vision-masking-assets/runtime-versions.txt`; this is an
inventory, not a tested installation lock. In particular, the root project's
`requirements-jai.txt` is for a different Python 3.8 runtime and is not a
validated environment for this experiment. The tactile simulator uses
stable-worldmodel 0.0.6. The native loader verifies both the LeWAM Git revision
and pretrained weight digest; clone that revision into
`vision-masking-assets/runtime/upstream` and install its code in the Python
environment. Set `JEPA_LEWAM_RUNTIME` to the absolute path of
`vision-masking-assets/runtime`; set `JEPA_PUSHT_RUNTIME` and
`JEPA_EXPERT_DATA` to local paths as appropriate. The Python scripts now
accept these variables; historical Slurm scripts still contain cluster-specific
paths and scheduler assumptions and must be adapted.

The `replay/validation.json` file supplies normalization to model loading.
The packaged held-out banks support evaluation without the full expert archive.
Full training and exact experiment reproduction require the expert PushT HDF5
(about 44 GiB; https://huggingface.co/datasets/quentinll/lewm-pusht), replay
episodes, visual and teacher target caches, and the 8.8 GiB RGB store; these
are not packaged. Replay must be generated with the benchmark's source and
replay instructions in `benchmarks/tactile_pusht/README.md`. HDF5 virtual
links can still point to the original expert file; regenerate or remap them
when moving data. Full optimizer checkpoints, remaining seeds, and teacher
training checkpoints are also not included. Thus this branch is not yet a
self-contained end-to-end training reproduction.

The training and evaluation loader currently calls `.cuda()`; a CUDA GPU is
required for its normal execution path. The packaged native and student states were loaded strictly on CPU in the existing runtime, and all asset hashes were verified. No rollout or fresh-environment
installation has been verified in this checkout. Before treating the branch as
fully reproducible, validate those flows on a GPU, confirm the data generation
steps and dependency lock from a clean machine, replace the remaining Slurm
paths, and provide durable distribution for the expert data and resumable
checkpoints.
