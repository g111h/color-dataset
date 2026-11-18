# Fixed-split multi-seed results

All values below are newly computed. Old formal results remain separate.

Five independent training seeds: 0, 1, 2, 3, 42. Split seed=42; 628/134/134; archived dataset SHA-256: 004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb.
All 15 runs use the same CPU runtime. Each model is reseeded separately. No seed was selected or omitted based on test results.

## Test metrics across training seeds

| Model | Metric | n | Mean | Sample SD | 95% CI of seed mean |
|---|---|---:|---:|---:|---|
| CSP-Net | mae_Lab | 5 | 2.8019 | 0.0523 | [2.7369, 2.8668] |
| CSP-Net | de76_mean | 5 | 5.6434 | 0.0911 | [5.5303, 5.7565] |
| CSP-Net | de76_median | 5 | 5.0414 | 0.2492 | [4.7320, 5.3508] |
| CSP-Net | de76_p95 | 5 | 12.0880 | 0.4021 | [11.5887, 12.5873] |
| CSP-Net | de76_lt5_percent | 5 | 50.0000 | 3.6560 | [45.4605, 54.5395] |
| CSP-Net | de00_mean | 5 | 4.1583 | 0.1056 | [4.0272, 4.2895] |
| CSP-Net | de00_median | 5 | 3.6451 | 0.1750 | [3.4278, 3.8625] |
| CSP-Net | de00_p95 | 5 | 9.0766 | 0.4312 | [8.5411, 9.6120] |
| CSP-Net | de00_lt5_percent | 5 | 69.2537 | 1.9317 | [66.8552, 71.6522] |
| Optical-only symmetric MLP | mae_Lab | 5 | 3.3339 | 0.0268 | [3.3006, 3.3671] |
| Optical-only symmetric MLP | de76_mean | 5 | 6.6710 | 0.1068 | [6.5384, 6.8036] |
| Optical-only symmetric MLP | de76_median | 5 | 5.6082 | 0.0988 | [5.4856, 5.7309] |
| Optical-only symmetric MLP | de76_p95 | 5 | 14.0899 | 0.7069 | [13.2122, 14.9676] |
| Optical-only symmetric MLP | de76_lt5_percent | 5 | 42.3881 | 3.9979 | [37.4240, 47.3522] |
| Optical-only symmetric MLP | de00_mean | 5 | 4.7905 | 0.1433 | [4.6125, 4.9684] |
| Optical-only symmetric MLP | de00_median | 5 | 4.0673 | 0.0844 | [3.9625, 4.1721] |
| Optical-only symmetric MLP | de00_p95 | 5 | 10.3500 | 0.4965 | [9.7335, 10.9665] |
| Optical-only symmetric MLP | de00_lt5_percent | 5 | 62.8358 | 0.9730 | [61.6277, 64.0440] |
| Asymmetric-concatenation MLP | mae_Lab | 5 | 2.9709 | 0.0308 | [2.9327, 3.0091] |
| Asymmetric-concatenation MLP | de76_mean | 5 | 5.9209 | 0.0568 | [5.8503, 5.9915] |
| Asymmetric-concatenation MLP | de76_median | 5 | 4.9722 | 0.1181 | [4.8256, 5.1188] |
| Asymmetric-concatenation MLP | de76_p95 | 5 | 13.3785 | 0.3532 | [12.9399, 13.8170] |
| Asymmetric-concatenation MLP | de76_lt5_percent | 5 | 50.4478 | 1.8731 | [48.1220, 52.7735] |
| Asymmetric-concatenation MLP | de00_mean | 5 | 4.3199 | 0.0571 | [4.2489, 4.3908] |
| Asymmetric-concatenation MLP | de00_median | 5 | 3.6046 | 0.1079 | [3.4706, 3.7386] |
| Asymmetric-concatenation MLP | de00_p95 | 5 | 9.9523 | 0.0867 | [9.8446, 10.0599] |
| Asymmetric-concatenation MLP | de00_lt5_percent | 5 | 70.7463 | 2.4411 | [67.7152, 73.7773] |

## Deterministic reference

CIELAB-mean is evaluated once, not five independent runs:

| Metric | Value |
|---|---:|
| mae_Lab | 6.9056 |
| de76_mean | 13.6312 |
| de76_median | 12.6490 |
| de76_p95 | 27.2489 |
| de76_lt5_percent | 8.9552 |
| de00_mean | 10.0714 |
| de00_median | 9.3156 |
| de00_p95 | 20.3050 |
| de00_lt5_percent | 17.1642 |

## Seed 42 versus previous runs

| Model | Reference | Metric | Old | New seed 42 | New minus old |
|---|---|---|---:|---:|---:|
| CSP-Net | old_formal_original_float32_aggregation | delta_e76_mean | 5.199316 | 5.712732 | +0.513416 |
| CSP-Net | old_formal_saved_predictions | de76_mean | 5.199317 | 5.712732 | +0.513415 |
| CSP-Net | old_formal_saved_predictions | de00_mean | 3.809270 | 4.237880 | +0.428610 |
| Optical-only symmetric MLP | old_formal_original_float32_aggregation | delta_e76_mean | 6.819819 | 6.819819 | +0.000000 |
| Optical-only symmetric MLP | previous_seed42_sequential_rng_reproduction | de76_mean | 6.819819 | 6.819819 | +0.000000 |
| Optical-only symmetric MLP | previous_seed42_sequential_rng_reproduction | de00_mean | 4.982087 | 4.982087 | +0.000000 |
| Asymmetric-concatenation MLP | old_formal_original_float32_aggregation | delta_e76_mean | 6.014380 | 5.930364 | -0.084016 |
| Asymmetric-concatenation MLP | previous_seed42_sequential_rng_reproduction | de76_mean | 6.014380 | 5.930363 | -0.084017 |
| Asymmetric-concatenation MLP | previous_seed42_sequential_rng_reproduction | de00_mean | 4.408006 | 4.375588 | -0.032418 |

The original CSP-Net checkpoint recorded CUDA; the new batch uses CPU. Its seed-42 difference is an observed reproduction difference, not evidence attributable only to reseeding. Optical-only originally started from seed42; concatenation originally inherited RNG after optical training. New concatenation instead starts from seed42 itself. All original results are preserved; no old Delta E76 is paired with new Delta E00.

## Scope and interpretation

SD is computed over five per-seed metric values (ddof=1), not 670 pooled errors. The two-sided 95% interval is mean +/- t(0.975,4)*SD/sqrt(5), an approximate CI for the mean across training seeds. It does not quantify test-sample, data-split or cross-environment uncertainty. Small n and the t approximation limit precision. Paired differences use identical seed labels and fixed test IDs, without claims of statistical significance or multiplicity correction.

These experiments quantify observed variability under training randomness conditional on ONE fixed split; they do not assess data-partition variability or establish a universal stability guarantee.

All original network and training definitions were copied byte-for-byte. Original checkpoint selection and early stopping are replay-verified. CIEDE2000 was never used for model selection. MAE_Lab is mean absolute coordinate error over N x 3. Prediction metrics use raw archived float32 ground truth and denormalized float32 predictions converted to float64; original-function float32 metrics are retained separately for reproduction comparisons. Numerical target normalize/inverse-normalize rounding in the CSP trainer is not changed.

See SOURCE_AND_HISTORY_AUDIT.md, protocol.json, verification.json and per-run config/RNG/checkpoint/prediction files for provenance.


## Execution notes

All 15 scheduled independent runs completed; no completed run was discarded or replaced. Two setup attempts stopped before training because of strict CSV floating-point round-trip checks; their failed status directories remain outside this completed batch. Explicit 17-significant-digit CSV export and round-trip parsing resolved the issue without relaxing tolerances.

The original progress log is preserved. Its generic `validation_progress` label can also occur on the original trainer's final test evaluation when the call counter is a multiple of 25. `progress_with_evaluation_phase.jsonl` adds the exact phase using the saved training length and the original N training-validation plus final-validation plus final-test call order. This diagnostic labeling issue did not affect checkpoint selection, predictions or metrics. The reusable wrapper now labels val/test explicitly; `run_multiseed_driver.py` remains the exact as-executed wrapper snapshot.

Independent read-only verification passed: 15 checkpoint configurations and initial torch RNG states, all 135 test statistic values, all 27 mean/SD/CI rows, identical test IDs and truths, and hashes of 498 original artifacts.

The old formal CSP-Net result (mean Delta E76 5.1993) and the new five-seed CPU mean (5.6434 +/- 0.0911) are distinct experiments and should be presented separately. The new SD must not be attached to the old single-run point estimate. CSP-Net has lower seed-averaged mean errors and P95 than either learned baseline in this batch; concatenation has lower seed-averaged medians and higher below-5 percentages. No claim of superiority on every statistic or statistical significance is made.
