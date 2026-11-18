# Evaluation reconciliation report

## Scope and provenance

This task reuses completed experiments and performs read-only verification. The formal main evaluation is revision_round_20261116/comparison, comprising five seeds per learned model. State-held-out and matched controls are state_holdout_20261116/held_1--5 and control_1--5. Data, weights, prior results, and manuscript fragments remain protected by the initial inventory and Git-state comparison. All new artifacts are collected in this directory.

## Main five-seed verification

Seeds 0,1,2,3,42 share the exact 628/134/134 unordered-pair partition and 134 test IDs in identical order, with equal ground truths. Saved training hyperparameters are identical after excluding seed and output location. All requested metrics were independently recomputed from predictions. Learned-baseline predictions and per-seed results were also verified. Scalers were independently refitted on training data. Formal result files are referenced explicitly, preventing inclusion of historical single-run metrics.

Mean Delta E76 is 5.643 ± 0.091, mean Delta E00 is 4.158 ± 0.106, and MAE_Lab is 2.802 ± 0.052. The approximate seed-mean 95% t interval for mean Delta E76 is [5.530345, 5.756511]. All requested main metrics, additional quartiles, threshold proportions and their SDs are in main_five_seed_summary.csv.

## Held-out and control verification

All 896 unique unordered combinations and 48 measured states were reconstructed. Each held-out run excludes its six held states from training and validation, uses all incident combinations as test, and contains no unordered-pair overlap between subsets. Saved split states and prediction states were checked against raw combination records. Models and 107-feature schemas match the formal main model. Training hyperparameters match after excluding path, seed and split-routing fields. Training input and target scaler fits were independently reproduced exactly. Validation-based checkpoint selection was replayed from histories. Run logs and source show fresh constructors before optimization. Historical initial parameter hashes are unavailable. One/two-held-out classifications include identical-state self-pairs as Type II. Each control exactly matches its corresponding held-out subset counts and training seed.

| Run | Seed | Held states | Train | Validation | Test | One unseen | Two unseen |
|---|---:|---|---:|---:|---:|---:|---:|
| 1 | 101 | C11-4 C12-2 C2-1 C3-2 C5-1 C9-3 | 590 | 126 | 180 | 168 | 12 |
| 2 | 102 | C1-3 C10-2 C11-1 C12-3 C6-1 C7-3 | 562 | 120 | 214 | 196 | 18 |
| 3 | 103 | C11-3 C12-1 C2-2 C3-4 C4-4 C8-4 | 562 | 120 | 214 | 196 | 18 |
| 4 | 104 | C1-4 C11-2 C12-4 C5-4 C6-2 C9-2 | 562 | 120 | 214 | 196 | 18 |
| 5 | 105 | C10-1 C11-4 C12-2 C2-4 C4-2 C7-2 | 576 | 123 | 197 | 182 | 15 |

## Reconciled comparison

| Evaluation | Mean Delta E76 | Uncertainty source |
|---|---:|---|
| Combination level | 5.643 ± 0.091 | Training seeds on a fixed partition |
| State held out | 7.424 ± 1.085 | State partitions and training seeds |
| Matched-size random | 5.984 ± 0.348 | Random partitions and training seeds |

Paired held-out-minus-control mean difference is 1.440125, with sample SD 1.205115, computed from five actual within-round differences. Pairing uses seed and exact subset-count correspondence, while test identities differ. Type I mean error is 7.386 ± 0.998 and Type II is 7.855 ± 2.160. All repeated summaries average per-run metrics equally. Group and state tables retain per-run counts and avoid interpreting shared observations as independent. No interval for a held-out/control difference or statistical significance claim is supplied.

## Model input audit and source locations

Both evaluations use 107 features per state. Their exact schema is saved in feature_audit.json. The schema contains Lab (3), mesh/dilution/pigment property (3), pigment-class indicators (12), and reflectance bands (89). C11/C12 class indicators identify the classes, and measured state Lab/spectra represent observed differences among preparation states. There is no explicit formulation-ratio field in the tested checkpoint schema. Source support includes color-dataset/src/color_mix/features.py:185 (class versus composition modes), :291 (raw features), :299 (metadata), and :315 (branch selection), plus model.py:212 and :265 (shared residual network and symmetric fusion). Train.py:502 sets seeds, :510 builds the encoder, :523 fits target scaling, :590 constructs a fresh model, :695 selects the best validation score, and :717 restores that run's selected checkpoint. State-holdout run.py:122 onward provides the split wrapper and calls the trainer. Source files are identical after line-ending normalization. features.py has five CRLF/LF differences that change its byte hash, with identical normalized content. Per-file evidence is in source_comparison.csv. CPU and CUDA performance differences are not causally explained by these checks.

## Environment

Both evaluations record Python3.10.9, torch2.13.0+cpu, NumPy2.2.6, CPU and six threads. Exact recorded environments are in verification.json. Historical user-supplied GPU environment details do not describe the formal results used in the new text.

## Manuscript and reviewer deliverables

The six-paragraph reviewer02_response.txt follows acknowledgment, split clarification, main evaluation, additional experiment, interpretation and proposed revisions. methods.tex, results.tex, discussion.tex, abstract_sentence.tex, comparison_table.tex, input_feature_correction.tex and overall_performance.tex are copyable source text. A complete manuscript was unavailable, so Abstract and other full-text changes are conditional proposals. consistency_audit.csv records accessible file positions, observed content, recommendations, rationale and evidence. All new manuscript and response text uses five-seed main results. Remaining limitations are recorded separately.

## Reproducibility and integrity

From the workspace root, run `.venv/Scripts/python.exe -B reviewer02_reconciled_20261116/reconcile.py --recheck`, followed by `.venv/Scripts/python.exe -B reviewer02_reconciled_20261116/build_documents.py`. The first command reuses the initial protection manifest and recomputes all verification tables. It performs no training. A fresh audit can be performed by copying the two scripts into a new sibling directory and omitting --recheck. integrity_result.json contains the final file/Git verification.
