# Finite-thickness and layered K–M feasibility research

All stage2 files are isolated in this directory. The original projects and the first-stage baseline are protected by audit/integrity_before.json. The two external repositories are pinned by commit and their tracked files remain unchanged. See audit/repository_provenance.csv for licenses and scope.

## Environment

The local .venv was created using E:/python/python.exe -m venv. include-system-site-packages is false. Only this environment received dependencies. Exact versions are audit/pip_freeze.txt. Recreate with

```powershell
E:/python/python.exe -m venv physical_layer_km_20261116/.venv
$env:PIP_CACHE_DIR = Join-Path (Get-Location) 'physical_layer_km_20261116/cache/pip'
physical_layer_km_20261116/.venv/Scripts/python.exe -m pip install -r physical_layer_km_20261116/audit/pip_freeze.txt
```

For a fresh checkout, clone the official repositories into external/ and check out the exact commits recorded in repository_provenance.csv. Existing repository snapshots are already present, so no Git state changes are needed for this completed run.

## Run from the workspace root

```powershell
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/audit_csp.py
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/verify_forward.py
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/build_reports.py
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/protect.py
```

protect.py already has a baseline and now checks it. A fresh independent experiment directory should record its baseline before running analysis. -B prevents bytecode writes into imported external and existing source. JAX/Matplotlib caches are directed into this stage2 directory.

painting_tools_adapter.py executes unmodified JAX core files through a private import namespace to bypass unrelated package initializers. pigmento_adapter.py extracts only the licensed forward math using documented Python3/NumPy compatibility changes. stable_reference.py is a separate numerically stable reference. It is not an unchanged upstream implementation. Full image optimization pipelines, automatic differentiation and real CSP parameter calibration are outside the executed scope.

The result is feasibility branch C. All forward examples are synthetic. The data audit contains actual record checks and candidate substrate spectra. No calibrated real CSP finite-layer predictions have been generated.
