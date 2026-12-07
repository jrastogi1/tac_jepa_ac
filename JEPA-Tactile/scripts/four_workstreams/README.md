# Allegro four-workstream execution

The coordinator launches one sequential child at a time inside the established Isaac Sim image and rejects allocations with a visible CUDA device count other than one. The submission registry is locked and records each accepted job independently. Both archived controller hashes are checked before execution.

Run from the JEPA-Tactile repository root.

```bash
python3 scripts/four_workstreams/submit.py --gpu rtxa4000 --time 22:00:00
python3 scripts/four_workstreams/report.py
```

The submission command is idempotent against the existing registry. The registry lives at `runs/four-workstreams/jobs.json`. Per-stage logs and statuses live under the corresponding A–D directories. The report command combines published outcomes. Empty result cells represent unavailable metrics.

## Scope of the first allocation

- **A** runs six initialization variants at 32 and 512 resets each and publishes an all-reset ranking. Fixed reset uses the stock default joint target. Closure and probing use bounded changes to the known default target, while oracle-only downstream scoring keeps the original goal reference. The first allocation does not include contact-relative retraining, hand-state estimation or estimator substitutions.
- **B** runs the initial clean reference, two historical checkpoint screens and a native stock resume. The submitted coordinator was already running when the update-382 continuation and freeze branch implementation was added. It will only execute the stages in its existing manifest. A later invocation of the coordinator can include the new B branches. The segmented continuation restores model and optimizer but resets simulator and recurrent rollout state between segments, which can change the observed collapse timing.
- **C** runs four encoders over three seeds, 5,000 offline updates each, development evaluation, the 1,572,864-query shared pilot and autonomous stock evaluations with touch ablation. The encoder treatment inherits the archived pretraining data and is fine-tuned during distillation. The command split alone does not establish unseen motion support. Independent DAgger, nested low-label fits and residual-head ablations remain outside the submitted grid.
- **D** runs R87 screens for stock, intermediate scales, volume match, mild aspect and target cuboid. It then attempts native target training in 25M–500M increments at the campaign lane count and evaluates each published milestone. Native target initialization reuses stock weights with a fresh optimizer. The allocation does not include a matched-mass intervention, qualified multi-geometry teacher or custom symmetry-breaking asset.

Archived reports remain in place. Campaign artifacts are separate. Check every stage outcome before interpreting an allocation as a completed experiment.
