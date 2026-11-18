# Simplified single-constant K–M baseline

Use the workspace .venv interpreter with NumPy, pandas, SciPy, colour-science and matplotlib. The project environment also contains PyTorch for the saved formal experiment artifacts. Exact versions are in audit/environment.json.

From the workspace root run

```powershell
.venv/Scripts/python.exe -B physical_baseline_km_20261116/run.py --recheck
.venv/Scripts/python.exe -B physical_baseline_km_20261116/build_report.py
```

The completed directory already contains an initial integrity manifest, so --recheck preserves it. For a fresh independent copy, create a new sibling directory, copy run.py, build_report.py, src/ and tests/ into it, and omit --recheck on the first run. Keep the frozen revision_round_20261116 inputs, split manifest, official predictions and source snapshot in place.

Inputs are revision_round_20261116/comparison/inputs/archived_training_table.csv and the saved official per-seed test predictions. No model training or parameter fitting occurs. All output files are confined to this experiment directory. Python -B disables bytecode writes to imported project code.

src/km_baseline.py implements the fixed 0.5/0.5 transform and reflectance-mean diagnostic. tests/ covers seven mathematical/colorimetric cases. runs/seed_*/ contains full predictions and nine metrics. summaries/ contains overall, group and paired comparisons. audit/ contains provenance, warnings, physical-range exceptions, colorimetric reproduction, mapping and integrity checks. figures/ contains PNG and PDF exports. REPORT.md describes assumptions, results, physical limitations and the Chinese/English reviewer evidence.

The five saved test sets are identical. Deterministic results are repeated evaluations of one unique 134-sample set, with zero across-seed variability. Learned-model SD describes training-seed variation. No confidence intervals are inferred by pooling repeated samples.
