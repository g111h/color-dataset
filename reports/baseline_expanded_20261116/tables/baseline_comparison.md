# Prediction performance

## ΔE*ab

| Model | Mean | Median | P95 | <5 (%) |
| --- | --- | --- | --- | --- |
| CIELAB mean | 13.63 | 12.65 | 27.25 | 8.96 |
| Optical-only symmetric MLP | 6.67 ± 0.11 | 5.61 ± 0.10 | 14.09 ± 0.71 | 42.39 ± 4.00 |
| Asymmetric-concatenation MLP | 5.92 ± 0.06 | 4.97 ± 0.12 | 13.38 ± 0.35 | 50.45 ± 1.87 |
| Simplified single-constant K–M | 14.91 | 12.81 | 31.37 | 14.18 |
| Reflectance mean | 16.26 | 14.77 | 32.18 | 11.19 |
| CSP-Net | 5.64 ± 0.09 | 5.04 ± 0.25 | 12.09 ± 0.40 | 50.00 ± 3.66 |

## ΔE00

| Model | Mean | Median | P95 | <5 (%) |
| --- | --- | --- | --- | --- |
| CIELAB mean | 10.07 | 9.32 | 20.31 | 17.16 |
| Optical-only symmetric MLP | 4.79 ± 0.14 | 4.07 ± 0.08 | 10.35 ± 0.50 | 62.84 ± 0.97 |
| Asymmetric-concatenation MLP | 4.32 ± 0.06 | 3.60 ± 0.11 | 9.95 ± 0.09 | 70.75 ± 2.44 |
| Simplified single-constant K–M | 11.26 | 9.57 | 25.50 | 25.37 |
| Reflectance mean | 11.49 | 10.34 | 21.66 | 17.91 |
| CSP-Net | 4.16 ± 0.11 | 3.65 ± 0.18 | 9.08 ± 0.43 | 69.25 ± 1.93 |

Learning-based methods report the arithmetic mean ± sample SD (ddof=1) of the five per-seed statistics on one fixed 134-sample test set. Deterministic methods are evaluated once and training-seed SD is N/A. P95 uses linear interpolation. Threshold percentages use strictly <5. Percentage SD is in percentage points.
