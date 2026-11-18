# Expanded baseline evaluation

Run from the workspace root with the existing scientific Python environment.

```powershell
.venv/Scripts/python.exe -B baseline_expanded_20261116/scripts/build_baseline_tables.py
```

The builder reads frozen predictions and trusted local checkpoints, reconstructs architectures to count trainable parameters, recomputes errors and spectral-rule checks, and writes only inside this directory. The first run records a protection manifest. Subsequent runs verify that same manifest. CSV files use UTF-8 BOM and 17 significant digits. N/A denotes inapplicable training-seed SD. n_seeds=0 identifies deterministic methods, with one evaluation of 134 unique test cases. Displayed values use two decimals. SD is calculated across per-seed statistics.

tables/baseline_configuration.csv contains the six model definitions. baseline_comparison_cie1976.csv and baseline_comparison_ciede2000.csv contain four statistics and four corresponding SDs. baseline_comparison_all_metrics.csv contains 48 rows with units and source paths. baseline_per_seed_metrics.csv contains 15 learned runs and three deterministic evaluations. baseline_group_comparison.csv covers all six models in MM/MN/NN. Markdown and independent LaTeX tables are provided for display. audit/ retains alignment, provenance, checkpoint parameter counts, precision differences, numerical checks and integrity evidence. REPORT.md contains the results and English technical summary.
