# Spectral perturbation sensitivity

From the workspace root run the existing scientific Python interpreter.

```powershell
.venv/Scripts/python.exe -B experiments/spectral_perturbation_20261117/run.py --phase all
.venv/Scripts/python.exe -B experiments/spectral_perturbation_20261117/build_report.py
```

Individual phases are audit, a, and b. The audit runs five unit tests. The trainer resumes by validating completed-run checkpoint and target-file hashes. A partial run is trained anew. The all phase repeats deterministic A and then verifies/skips completed B runs. All output is confined here. Use -B to suppress bytecode writes into archived source. Config and source hashes are fixed in config.json.

The 0%, 1%, 3%, and 5% bounds are hypothetical sample-wise multiplicative gains on normalized reflectance. Each sample has one coefficient for all 360–780 nm wavelengths. Values are clipped to [0,1]. Colorimetry reuses the archived D65/CIE 1931 2° converter and its XYZ basis, with numerical cross-checks. The complete measured source grid is 200–800 nm. Model input features retain their original 340–780 nm, 5 nm grid.

A uses 100 Monte Carlo replicates per level. Empirical 2.5/97.5 percentiles are simulation intervals. Fixed-model records use five saved formal models, with averages taken within each MC replicate. B contains 20 full trainings across seeds 0,1,2,3,42. Smoke outputs are separate. Inputs, validation and test observations are fixed. Input scalers match the formal checkpoints. Target scalers are fitted to each run training targets. Paired relative changes are computed per seed. SD uses ddof=1 and optional seed-mean t intervals use df=4.

target_perturbation_results.csv contains per-MC, per-group target shifts. fixed_model_sensitivity.csv contains per-model evaluation sensitivities. training_target_robustness.csv contains all 20 run metrics. summary_statistics.csv contains uncertainty definitions. paired_training_differences.csv stores paired seed effects. Figure S1 and Figure S2 are in figures/ as PNG and PDF. reviewer02_sensitivity_report.md provides quantitative results, Chinese interpretation and English appendix/reviewer drafts.
