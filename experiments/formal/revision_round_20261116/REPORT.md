# Fresh fixed-split model comparison and ablation experiments

## Protocol

All 30 formal runs were newly trained. Six configurations each use seeds 0, 1, 2, 3, 42 and fixed split seed 42. The shared partition is 628/134/134. A two-epoch smoke run is excluded from statistics. Each configuration is independently reseeded and initialized from scratch. The archived formal architecture and training functions are reused through an independent wrapper. Three ablations exactly reproduce the existing drop-mesh, drop-dilution, and drop-pigment-property definitions. Metadata fields are removed through the original feature encoder.

CPU training uses Python 3.10.9, PyTorch 2.13.0+cpu, six threads, AdamW lr0.002/wd0.001, batch64, max300 epochs, dropout0.02, MSE, gradient clip5, ReduceLROnPlateau factor0.5/patience20, early stopping80, min_delta0.0001. Validation mean Delta E76 selects checkpoints. Test labels are excluded from fitting and selection. Input and output scalers are independently checked against training-only fits.

## Baseline results

| Model | Mean Delta E76 | Mean Delta E00 | Median Delta E76 | P95 Delta E76 |
|---|---:|---:|---:|---:|
| CSP-Net | 5.643 +/- 0.091 | 4.158 +/- 0.106 | 5.041 +/- 0.249 | 12.088 +/- 0.402 |
| Optical-only symmetric MLP | 6.671 +/- 0.107 | 4.790 +/- 0.143 | 5.608 +/- 0.099 | 14.090 +/- 0.707 |
| Asymmetric-concatenation MLP | 5.921 +/- 0.057 | 4.320 +/- 0.057 | 4.972 +/- 0.118 | 13.378 +/- 0.353 |
| CIELAB-mean | 13.631 | 10.071 | 12.649 | 27.249 |

CIELAB-mean is parameter-free and evaluated once. Its seed SD and seed-mean CI are not applicable.

## Ablation results

| Model | Mean Delta E76 | Mean Delta E00 | Median Delta E76 | P95 Delta E76 |
|---|---:|---:|---:|---:|
| CSP-Net | 5.643 +/- 0.091 | 4.158 +/- 0.106 | 5.041 +/- 0.249 | 12.088 +/- 0.402 |
| Without particle-size feature | 5.795 +/- 0.164 | 4.154 +/- 0.107 | 4.857 +/- 0.284 | 12.918 +/- 0.307 |
| Without dilution feature | 5.679 +/- 0.152 | 4.157 +/- 0.154 | 4.985 +/- 0.290 | 11.986 +/- 0.295 |
| Without pigment-property feature | 5.961 +/- 0.373 | 4.449 +/- 0.341 | 5.287 +/- 0.539 | 12.142 +/- 0.540 |

All entries are mean +/- sample SD over five per-seed metric values. Tables include all nine metrics and approximate 95% Student t intervals of the seed mean (n=5, df=4). These intervals condition on a fixed partition and CPU runtime. Group summaries provide MM/MN/NN statistics. Paired ablation differences align seed labels. Five repeats of the earlier baseline batch are computational reproduction checks, and do not increase the number of distinct seed values beyond five.

## Interpretation

Removing mesh changes mean Delta E76 by +0.1515 relative to the complete model. Removing dilution changes mean Delta E76 by +0.0358 relative to the complete model. Removing pigment_property changes mean Delta E76 by +0.3174 relative to the complete model. 

Feature-removal results describe these specific configurations. Dropping an input changes first-layer dimensions and the sequence of initialization draws, so paired seed labels do not establish an isolated causal effect of the metadata field. Full per-seed distributions and differences should guide claims about feature contribution. No superiority or significance claim is inferred solely from point estimates.

## Historical results and integrity

The original 5.1993 checkpoint and all original experiments are protected by SHA-256 inventories and Git state comparison. The original weights reproduce 5.1993 on reevaluation. The discrepancy in retraining remains unresolved. This CPU batch supplies new results with explicit runtime records. Historical RTX3090/Python3.11.15 information was supplied by the user and was not independently inspected. The full-model comparison to the earlier CPU batch is in repeat_vs_previous_batch.csv. Integrity verification covers the original project, the archived project, and the completed state-holdout experiment.

## Reproducibility

Actual commands from the workspace root are `.venv/Scripts/python.exe -B revision_round_20261116/run.py` followed by `.venv/Scripts/python.exe -B revision_round_20261116/summarize.py`. For a fresh rerun, copy only these two scripts to a new sibling directory under the workspace root. Keep the original and archived projects in place. The run refuses an existing initial integrity manifest. Source and input snapshots and hashes are stored in comparison/protocol.json. All run folders contain configurations, RNG states, weights, histories, validation/test predictions, and metrics.
