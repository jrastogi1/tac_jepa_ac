# AP-JEPA full teacher

The campaign uses three independent A4000 workers for position estimation, per-group confidence calibration and a 64-episode audit. Integration runs after all three succeed. Three final workers build and evaluate fresh offline and live banks. The report job checks that both final banks have 128 episodes with 32 per cohort and writes a qualified export only if both banks pass every full-teacher gate.

The position model uses the existing 256-channel RGB, tactile and proprioceptive features. The original causal pose tracker retains its own reset frame and position history. The candidate's palm-relative position predictions never feed into that tracker. Each of the six target groups has its own embedding, physical readout, latent normalization and confidence. A complete target requires both reset groups at reset and all four current groups on the scored frame.

## Inference and target generation

`scripts.ap_teacher.runtime.FullTeacher` loads the checkpoint and freezes its weights. Use `teacher.tracker(n)` to initialize a synchronized batch of `n` episodes. At each decision, pass an `Observation` and a Boolean mask for still-active batch lanes. Batch lanes stay ordered until the batch closes. A new reset batch gets a new tracker.

```python
import numpy as np
from scripts.ap_teacher.runtime import FullTeacher, Observation

teacher = FullTeacher("teacher-qualified.pt")
tracker = teacher.tracker(len(rgb))
obs = Observation(rgb, f6, joint_pos, joint_vel, previous_action, palm_quaternion, palm_position)
targets = teacher.targets(tracker, obs, np.ones(len(rgb), dtype=bool))
# Continue calling teacher.targets for the subsequent decisions.
tracker.close()
```

Inputs are the two calibrated RGB views, signed tactile F6 measurements and hand measurements. Palm quaternions use scalar-first convention. Palm positions are in the simulator's lane-local metric frame. Match the renderer, scaling and units in the campaign recorder. Object pose, goal error and ground-truth contact state are absent from the inference interface.

The reset call includes all six groups. Following calls return the four current groups. Each group returns its latent, decoded physical representation, confidence and acceptance mask. Geometric orientation is represented by the 15 independent components of the symmetric cube-axis fourth-order tensor. The motion groups return the first two rotation-matrix columns, and position groups return metres in the palm frame.

The candidate checkpoint bundles the frozen tracker weights, hue calibration, position model, all six normalized embeddings, physical readouts and confidence models. Use the evaluated candidate for analysis. Use the qualified checkpoint for downstream student training only if the campaign produces it.
