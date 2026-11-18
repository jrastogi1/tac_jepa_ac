# Pretrained Xela calibration status

The requested pretrained-encoder training sequence is currently waiting for
complete calibration inputs. No physical calibration or primary-path training
has been claimed or started. The force-native fallback is not substituted.

## What was checked

- The local proposal dataset has force-domain simulator histories, not paired
  magnetic measurements. `pipeline-proposal.json` still has no calibration path.
- Inspected the pinned Tactile-JEPA source and the official Sparsh-Skin release:
  https://huggingface.co/datasets/facebook/sparsh-skin-dataset
- Downloaded and SHA-256 verified `pretraining/ball/0/xela/data.pkl` and
  `forces.pkl` at revision `fc1d66893d775293d8bd7a411cdcda1339c2b810`.
  This is approximately 232 MB, not the entire 54.3 GB dataset.
- The actual magnetic array is `[11703,368,4]`; the force array is
  `[11703,248,4]`. Each has a timestamp and three signal components. Both
  are finite and have matching timestamps.
- The pinned upstream `read_xelaforce_sample` explicitly skips the four curved
  `aftc` fingertip patches: 4 × 30 = 120 taxels. Its remaining flat patches
  have 248 taxels. Therefore this pair cannot identify the full 368-taxel
  force-to-magnetic mapping. Loading more records of this same channel layout
  does not supply the missing fingertip reference channels.
- Vendor force axes, signs and scaling still need verification against the
  simulator's local signed force convention. Vendor estimates are not an
  independent validation of TacSL force accuracy.

Reproduce the source audit:

```bash
.venv/bin/python scripts/audit_xela_calibration_source.py
```

The detailed report is `data/xela-calibration-source/audit.json`. Its release
index records the official revision and expected blob checksums. Data are
loaded with a restricted NumPy unpickler after checksum verification.

## Implemented fitting command

`scripts/calibrate_xela.py` uses the existing `MagneticCalibration.fit` adapter.
It requires complete paired `[samples,368,3]` force/magnetic residual arrays and
holds out entire independent trials. It rejects nonfinite values, missing taxels,
insufficient three-axis excitation and invalid trial partitions. The maximum
held-out normalized RMSE must meet an acceptance limit declared before fitting.
A passing fit writes the adapter NPZ and a separate pretrained configuration;
it does not change the proposal config or claim simulation/hardware transfer.

Input NPZ keys:

- `force`: local `[samples,368,3]` reference forces in Newton, explicitly aligned
  with the simulator's axis/sign convention.
- `magnetic_residual`: matched baseline-subtracted native Xela measurements.
- `trial_id`: one string ID per sample, with complete trials held out.
- `metadata`: JSON declaring `source="measured"`, `force_units="N"`,
  `force_frame="taxel_local_tacsl"`,
  `magnetic_preprocessing="baseline_subtracted_native"`,
  `taxel_order="XELA_FLATTEN_ORDER"`, and a `recording_reference`.

These declarations must describe actual measured data and preprocessing. They
cannot turn synthetic data or unidentified vendor axes into measured calibration.

```bash
# Choose validation trials and an error tolerance BEFORE inspecting fit results.
.venv/bin/python scripts/calibrate_xela.py \
  --pairs data/YOUR_MEASURED_PAIRS.npz \
  --validation-trials YOUR_HELD_OUT_TRIAL_IDS \
  --max-normalized-rmse YOUR_PREDECLARED_TOLERANCE
```

Only after successful calibration and verification of simulator-force validity:

1. Run the existing fusion pretraining stage using
   `configs/pipeline-calibrated.json` and `data/proposal-v1/fusion_replay`.
   Evaluate held-out tactile ablations before selecting a representation.
2. Freeze the representation and train the action-conditioned predictor using
   `data/proposal-v1/replay`; evaluate one-step and multistep held-out errors.
3. Run CEM and collect fresh online replay with tactile/proprioception-only actor
   inputs; keep the existing validation/test reset groups out of updates.

The missing input is a complete compatible force/magnetic recording, or
suitable fingertip calibration coefficients plus independent validation data.
No identity mapping, zero-padded fingertip calibration, or mean/std matching has
been written. The fitting algorithm was tested on a known synthetic affine
mapping and rejection cases; those tests produced no calibration artifact.

A separate [force-domain JEPA experiment](force-jepa-training.md) now trains a
new encoder from scratch. This does not supply or claim magnetic calibration.
