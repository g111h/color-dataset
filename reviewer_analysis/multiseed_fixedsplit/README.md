# Fixed-split multi-seed evaluation

The driver calls byte-for-byte archived CSP-Net and baseline trainers. It creates
a new output directory on each invocation and never overwrites formal results.

From the workspace root:

```powershell
./.venv/Scripts/python.exe -B -u color-dataset/reviewer_analysis/multiseed_fixedsplit/run_multiseed.py
```

The minimal preregistered set is five training seeds: **0, 1, 2, 3, 42**.
All three trainable models are reset separately before initialization.
The partition seed is always 42. All 15 runs use the same CPU environment.
No run is selected, omitted or added based on test performance.

The archived data hash is
`004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`.
Splits contain 628 training, 134 validation and 134 test combinations.
Only validation mean CIE 1976 color difference selects the checkpoint.
Original scheduler, early stopping, training epochs and model definitions are retained.

Each completed batch includes:

- `SOURCE_AND_HISTORY_AUDIT.md`, historical checkpoint inventory and audit evidence;
- `protocol.json`, environment, source/input snapshots and protected-file hashes;
- `multi_seed_run_summary.csv` and `per_seed_test_metrics.csv`;
- one per-model per-seed test-metrics CSV;
- `mean_sd_summary.csv`, `mean_plus_minus_sd_table.csv`, `ci95_summary.csv`;
- `paired_seed_differences.csv`, using the same five seed labels;
- `seed42_vs_previous_results.csv`, preserving the old formal and sequential-RNG identities;
- `REPORT.md`, `SECTION_4_2_ADDITION_EN.md`, `REVIEWER_02_RESPONSE_EN.md`;
- individual configurations, RNG states, histories, best weights and final validation/test predictions;
- a single deterministic CIELAB-mean reference, without artificial repeated seeds;
- `verification.json` confirming completed checks.

All nine metrics are calculated separately within each training seed. Their five
values are then summarized using sample SD (`ddof=1`) and a Student t interval
for the seed mean (`df=4`). These intervals describe training-seed uncertainty
conditional on one split and runtime. They do not measure test-sample or
data-partition uncertainty. Paired intervals are descriptive and unadjusted for
multiple comparisons; no significance claim is made.

Independent read-only verification after completion:

```powershell
./.venv/Scripts/python.exe -B color-dataset/reviewer_analysis/multiseed_fixedsplit/verify_completed.py <completed_run_directory>
```

Two setup-only attempts are retained for transparency:
`fixedsplit42_5seeds_20261110_204705_0754a0` and
`fixedsplit42_5seeds_20261110_204754_52727d`.
Both stopped before any training. They exposed default CSV parser/formatter
rounding in strict preflight checks; explicit round-trip input parsing and
17-significant-digit numeric CSV output resolved this without changing data or
relaxing verification tolerances. They are not independent training runs.

The subsequent experiment is
`fixedsplit42_5seeds_20261110_204832_bc5039`.
Use its status and verification files to determine completion.
