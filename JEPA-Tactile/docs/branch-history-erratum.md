# Erratum: tactile history after branch restoration

During the physically grounded progress experiment, inspection showed that `ReorientationEnv.restore(snapshot, ids, warmup=0)` copied snapshot history and subsequently cleared `env.history` unconditionally. Earlier diagnostic scripts that restored a branch without warmup and then evaluated tactile-dependent costs therefore received zeroed history at the branch start.

The additive helper `jepa_tactile/reorientation/progress.py::restore_causal` now restores the snapshot's genuine history after the existing restoration call and asserts exact equality. The new collector also verifies branch pose restoration. Simulator physics, action limits, original environment implementation and existing checkpoints were preserved. All new counterfactual branches, corrected oracle queries and corrective-teacher queries use this helper. Continuous ordinary rollouts do not branch at each decision.

Historical branch-based oracle reports are retained as historical artifacts, but their tactile-based causal conclusions must be withdrawn. This does not establish that every older nonbranching control or initial-state ranking experiment is invalid. The scope is the restoration path that cleared tactile history; do not retroactively combine affected old numbers with the corrected experiments.

The corrected diagnostic in `runs/reorientation-progress-v1/oracles/results.json` still records 0% success for the actual-future-tactile objective, while the horizon-1 angular oracle reaches 88.9%. This is new evidence under the corrected implementation. It does not validate the earlier broken implementation. Hard measured contact versus soft predicted contact remains a difference between actual-future and predicted-future objectives, and the new angular oracle uses a stronger CEM search than the historical 32-action comparison. Neither difference should be attributed to history restoration alone.

See [the current report](reorientation-progress-results.md) for the matched ordinary controls, uncertainty and limitations, and [the protocol](reorientation-progress-protocol.md) for executable checks.
