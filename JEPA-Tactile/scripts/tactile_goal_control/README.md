# Allegro goal-control campaign execution

The submitted inventory and stage results are under `runs/tactile-goal-control-followup`. Each live workstream uses one RTX A4000 on Nexus. Slurm continuations 8696552 (A) and 8696553 (D) have after-any dependencies on their preceding allocations. They replay failed or unmeasured stages after the original GPU lease ends.

Run the completion check from the repository root.

```sh
python3 scripts/tactile_goal_control/audit.py
```

The check has a nonzero exit until every required entry has verified completion. Each verified artifact receives a SHA-256 in its stream ledger. Missing adapters are labeled blocked. Training-only measurements do not substitute for physical endpoint tests.

## Initial execution and repairs

- A fixed-history substitution failed when a per-lane goal tensor was composed with a time-major history. The corrected operation expands the goal over time. CPU smoke replay passed on one complete history, while the 256-history run remains queued in the continuation.
- The strict factorial input slots passed exact output-invariance checks when withheld diagnostic fields were perturbed. The existing strict tactile checkpoint loaded with the original observation contract.
- B began the eight-arm freeze matrix on an archived update-382 checkpoint. The new component variants freeze exploration in common and verify the final frozen weights bit-for-bit. The independent fine-grained replay starts from the same archived checkpoint. Physical episodes restart at process boundaries.
- C began streaming a shared physical command-regression dataset across all 27 encoder and head configurations. The adapters and bounded residuals had exact initial action parity with their source models. The fresh randomized head was checked for finite forward and backward execution.
- D's same-index curriculum regression check passed. The first native smoke died inside Isaac Sim's telemetry extension before training. The continuation uses the project's existing telemetry-disabled headless experience pattern. The geometry-mixture trainer started independently.
- All five D2 horizon artifacts were generated from the verified 512-trial checkpoint trajectories. The 500M teacher's 5° terminal count was 99, 130, 133 and 143 at 150, 300, 450 and 600 decisions. Its 600-decision strict and 30-decision dwell counts were 364 and 156, respectively.

## Remaining implementation scope

The initial inventory contains unimplemented groups. A still needs physically settled stable-grasp restoration and adaptive tactile initialization, plus matched hand-state and recursive rotation estimation with physical substitutions. B still needs an independent native-versus-custom wrapper parity run, reference-regularized PPO, frozen-base residual PPO and the matched noise suite. C still needs independent collection for the strongest two interfaces and the full perturbation and conditional sample-efficiency suite. D still needs measured-mass matched-dynamics controls.

Some runnable stages also cover only part of their specification. The factorial shares the full 5.01M-query collection across all eight arms rather than freezing the four fixed-head learners at the initial milestone. It does not implement the action-plus-hidden full-information control. B2 registers the checkpoint and physical curves, but not the requested full optimizer/GAE audit or automatic 512-reset change-point confirmation. C7 currently selects the strongest development checkpoint's interface and uses that architecture across representations. It has no paired seed-level analysis or separate frozen-head rerun on the same fresh bank. D6 selects among the D5 trained horizon endpoints. Conditional longer training decisions and the full report still depend on measured results.

The current status describes executed work and queued work separately. Passing a local test does not stand in for the corresponding GPU stage.
