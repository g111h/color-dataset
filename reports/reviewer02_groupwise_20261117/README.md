# Group-wise CSP-Net evaluation

Run from the workspace root

```powershell
.venv/Scripts/python.exe -B reviewer02_groupwise_20261117/scripts/evaluate_groupwise.py
```

The primary reviewer02_groupwise files reproduce the historical manuscript checkpoint and saved test predictions (overall mean about 5.20). The current_five_seed files separately report the currently adopted fixed-partition five-seed model evaluation (overall mean about 5.64). Both use the same 134 test IDs. Primary output preserves the original saved prediction order, with ID alignment recorded separately. pigment_1 and pigment_2 are full state identifiers, and classification uses their C1–C12 base identities verified against the frozen rules.

results/reviewer02_groupwise_test_predictions.csv contains required per-sample fields. reviewer02_groupwise_metrics.csv is the requested metric-by-group matrix, and reviewer02_groupwise_metrics_long.csv retains numeric values and CI bounds. reviewer02_dataset_coverage.csv describes dataset composition, including percentage-point share changes. current_five_seed_groupwise_metrics.csv contains per-seed-mean statistics, seed SD and sample-bootstrap CIs. current_five_seed_groupwise_per_seed.csv retains all five seed-level results.

Bootstrap uses 10,000 within-subset resamples of retained test combinations with NumPy Generator SeedSequence([20261117, group_index]). Percentile intervals use linear 2.5/97.5 quantiles. For the current five fitted models, errors for the same ID are resampled together, with no pooling of 670 rows as independent test observations. The original model scaler and checkpoint are loaded for independent inference verification. Native float32 and recomputed float64 differences are recorded in provenance. Source hashes and before/after file inventories are in audit/. Existing Git changes are recorded without alteration. All new output is confined to this directory. No manuscript files are written.
