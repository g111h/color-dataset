# Reevaluate the formal CSP-Net ablations

From the workspace root run

```powershell
.venv/Scripts/python.exe -B ablation_reproducible_20261116/verify_ablation.py
```

The script reads the completed fixed-split checkpoints and archived source snapshot. It verifies feature definitions, train-only scaling, validation checkpoint selection, exact saved-prediction reproduction and all nine test metrics. CSV files retain 17 significant digits. tables/ contains seed summaries and paired differences, predictions/ contains reevaluated test predictions, audit/ records provenance and integrity, and latex/ contains independent manuscript replacement fragments. REPORT.md describes interpretation and runtime.
