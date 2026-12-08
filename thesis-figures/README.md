# Thesis figures

Regenerate the source CSVs and all PDF, SVG and 300 DPI PNG exports from the workspace root.

```bash
MPLCONFIGDIR=/tmp/thesis-mpl data/tactile-pusht/.venv/bin/python thesis-figures/scripts/collect.py
```

The collector reads existing artifacts under `WorldModels/JEPA-Tactile/runs/tactile-pusht`. The source column in the generated CSV is relative to that directory. Figure 4 paired error estimates are in a separate CSV. The renderer also accepts the normalized CSV directly. Install the dependencies in requirements.txt when using another Python environment.

See CAPTIONS.md for methodology and RESULTS_SUMMARY.md for interpretation. The generation manifest records the inputs for each figure.

Presentation figures are in `main/PRESENTATION_*` in PNG, PDF and SVG formats. Their values and source paths are in `data/presentation_data.csv`; regenerate them with `MPLCONFIGDIR=/tmp/thesis-mpl data/tactile-pusht/.venv/bin/python thesis-figures/scripts/presentation.py`. Rebuild the updated data document with `python thesis-figures/scripts/update_experiment_data.py`. These scripts use the workspace experiment artifacts and should be run from the workspace root. Equal optimizer update counts are not equal GPU-hours, and the DAgger checkpoint curve uses the held-out bank rather than validation.
