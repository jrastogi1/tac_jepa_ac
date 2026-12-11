# Paper figures and tables

Run from the workspace with:

```bash
MPLCONFIGDIR=/tmp/paper-mpl /cmlscratch/shane10j/data/tactile-pusht/.venv/bin/python thesis-figures/paper_figures/scripts/generate_all_figures.py
```

This pipeline reads the original run artifacts at absolute workspace paths and writes only into this folder. Main figures, appendices, source data, captions, tables and a multi-page preview are separated by directory. See `figure_manifest.json` for the exact source and aggregation rules. Three-seed bands use sample SD (ddof=1). Figures use Best-of-K except the explicit inference ablation. Fixed fully-blind offline validation inputs were confirmed in the recorded training source; timing: latency reports are per-decision measured rollouts, but reused historical evaluations and current runs cannot be established as identical GPU hardware, batching, timing scope and synchronization. LeWAM synchronizes encoding but planner timing ends after CPU action transfer; deterministic policy timing uses its own planner scope. Decision horizons are 5 (LeWAM) versus 10 (deterministic), so divide decision latency by 5 or 10 for an approximate decision-time contribution per executed action, excluding other costs; `evaluation_episode_seconds` is a sum over 100 episodes and should be divided by 100 for mean episode wall time. Progressive training itself uses changing masks. The regular expert-route bank is distinct from the random OOD and early Fast-LeWM banks.

## Missing or limited components

- app05 shows only the matched teacher/student subset; original-native and instrumented qualification differ in RNG/batching and are not combined as identical protocols.
- Additional Fast-LeWM rank, variance and replanning-frequency appendix plots remain in thesis-figures/supplementary and are not regenerated in this package.
- No optional representation probes or new inference performed.
- app03: scopes differ and deterministic DAgger timing is incomplete; G optimization-only timing excluded.
- Single-column layouts were not separately exported; the provided vector figures can be rescaled but some multi-panel figures require double-column placement.

## Simplified figure rendering

To regenerate the simplified figures from the packaged numerical snapshots without rerunning experiments, use:

```bash
MPLCONFIGDIR=/tmp/paper-mpl /cmlscratch/shane10j/data/tactile-pusht/.venv/bin/python thesis-figures/paper_figures/scripts/simplify_figures.py
```

The full generation pipeline also applies this rendering as its final step. Bars show measured means, with sample standard deviation for multiple seeds; training progressions remain curves.
