# Directory migration and five-seed Git handoff

Date: 2026-11-18. This task moved research packages into the main repository and added a portable evaluation handoff. No training occurred.

- 16 experiment/report/audit/reproduction packages were relocated according to `migration_map.json`.
- 1,867 research files were hashed before and immediately after relocation. All moved bytes matched. `files_before.json` and `files_after.json` retain the mapping.
- 19 active Python files received project-root/cross-package path adjustments. `script_changes.json` records before/after hashes, and `original_scripts/` preserves their previous contents. Frozen training source, data, model tensors, checkpoints and prediction tables were not changed.
- The existing baseline plotting script received a separate path/provenance resolver repair, recorded in `additional_changes.json`. Its loader verifies the original source hashes through the relocation map, including preserved originals of path-adjusted source files.
- Historical integrity inventories retain their original paths and conclusions. Some historical protection runners intentionally refuse reuse after a layout change; do not overwrite their baselines to bypass that check. The new portable recomputation command is documented in `docs/FIVE_SEED_HANDOFF.md`.
- Installed environments and nested external Git metadata remain outside the repository where directory-level Windows moves were denied. Research content was moved individually. Local reproduction copies are under the ignored `archive/`; external source and caches are not staged.

## Verification

`verify_git_export.py` exported the staged index to an independent temporary directory. It required no outer workspace, archive, or older reviewer-analysis driver. From that export it:

1. Recomputed both colour differences and all reported statistics for 30 formal training runs.
2. Reloaded the full CSP-Net and three ablation variants for five seeds each (20 checkpoints); maximum Lab prediction difference was zero in the current CPU runtime.
3. Reproduced the three numerical result CSV files byte-for-byte.
4. Verified the baseline plotting loader's 112 provenance sources.
5. Confirmed no tracked file is 50 MiB or larger.

Frozen artifact directories have `-text` Git attributes, preventing CRLF conversion from invalidating raw-byte scientific hashes on another machine. The staged whitespace check has four historical artifact diagnostics (six output lines): one report's trailing space, two frozen source files' terminal blank lines, and trailing whitespace in a historical compiler-build log. These files remain unchanged to preserve provenance. New handoff code and documentation have no such diagnostics.

The commit excludes pre-existing local changes to historical `outputs/` checkpoints, unrelated analysis scripts and `reviewer_analysis/`. It also excludes environments, cache, archive copies and external upstream repositories. `git_scope_verification.json` describes the staging boundary. No remote push is performed by this task.
