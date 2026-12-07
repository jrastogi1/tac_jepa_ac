# T2 reference-conditioned teacher campaign

Run from the JEPA-Tactile checkout.

```bash
bash scripts/active_tactile_stage1/launch_reference.sh
```

The launcher verifies the original dataset and runs numerical gates before submitting the Slurm graph. T0-R uses one RTX A4000. The original T2 campaign uses two RTX A4000s. The separate single-GPU run processes two eight-lane microbatches sequentially and keeps 16 lanes per optimizer update. Independent smoke and pilot fits precede matched 25,000-update production fits. The evaluation graph uses the validation-selected checkpoints and the original held-out episodes. It includes the historical reset correction, independent probes, masked evaluations, and a final report.

The existing Stage 1 runs supply the frozen splits, normalization and historical checkpoints. The new job ledger, phase markers, logs, mask examples, checkpoints, analyses and plots go under the new run directory. Re-running the launcher skips completed and active stages. A failed fit resumes from its most recent atomic checkpoint when re-submitted. The two-GPU path uses synchronously replicated weights. The single-GPU path accumulates gradients from both microbatches with global valid counts. Both paths update one online model and one EMA target after every successful optimizer step.

[Run directory](../runs/active-tactile-distillation/stage1-t2/) · [Workflow](../scripts/active_tactile_stage1/reference_workflow.py)

## Reference-conditioned inference

The portable encoder is written as `<T0-R or T2>/evaluation/encoder.pt` under the run directory. Import `load_reference` from `scripts/active_tactile_stage1/reference_model.py` with that directory on the Python module path. It loads either the portable export or a full checkpoint's online teacher. Input dictionaries contain `rgb`, `f6`, `joint_pos`, `joint_vel` and `previous`, with leading batch and time dimensions. The initial observation has one time step. Each inference lane has a hidden state shaped `[batch, 1, 256]`, initialized to zero for a new episode. Pass a boolean reset mask shaped `[batch, time]` to the physical heads.

```python
reference = teacher.initialize_reference(initial_observation)
latent, next_hidden = teacher.encode(observation_chunk, reference, hidden)
physical = teacher.predict_physical_state(latent, reset)
```

Cache the sensory reference through the episode. At reset, replace it and zero the hidden state. The accumulated rotation output at reset is exactly identity. The deployable model uses the clean online weights, shared 128-dimensional latent and six physical heads.

[Inference implementation](../scripts/active_tactile_stage1/reference_model.py)

## Numerical scope

The CPU test compares deterministic uninterrupted and restored updates bitwise and verifies unequal-valid-count shard reduction, causal recurrence, input masking, EMA updates, SO(3), and the reset boundary. CUDA fits use BF16 visual convolutions and optimized cuDNN GRU and AdamW. GPU kernel and reduction ordering can produce numerical variation. Pilot and production runs record active GPU memory, loss components, gradient norms and throughput.

T2 draws on the masked and visible dense prediction terms and the stop-gradient moving target used by V-JEPA 2.1. Its shared CNN, tactile and proprioception encoders, causal GRU, same-time predictive losses and physical heads are specific to this experiment. The original held-out bank informed the design. A fresh independent bank would be needed for confirmatory evaluation of a qualifying model.

[V-JEPA 2.1 paper](https://arxiv.org/abs/2603.14482) · [Official V-JEPA 2.1 training code](https://github.com/facebookresearch/vjepa2/tree/main/app/vjepa_2_1)
