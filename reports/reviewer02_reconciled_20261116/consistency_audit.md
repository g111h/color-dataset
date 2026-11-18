# Manuscript consistency audit

The accessible LaTeX files are suggestion fragments. A full manuscript, main document, or original abstract was not located. The audit covers these fragments and the overall-performance paragraph supplied in the conversation.

- color-dataset\reviewer_analysis\hue_chroma_audit\hue_chroma_20261110_214542\SECTION_3_3_SUGGESTION.tex
- revision_round_20261116\manuscript_table.tex
- state_holdout_20261116\manuscript_suggestions.tex

### 1. Overall predictive performance

File `Conversation-supplied manuscript paragraph`.

Observed content — Single-run MAE 2.62; mean Delta E76 5.20; single-run medians, P95 and threshold proportions.

Recommended revision — Use overall_performance.tex, including per-run statistics averaged over five seeds.

Reason — Formal reporting decision uses fixed-split five-seed results.

Evidence — main_five_seed_summary.csv.

### 2. line 5, Results

File `state_holdout_20261116/manuscript_suggestions.tex`.

Observed content — Original checkpoint comparison uses historical single-run performance.

Recommended revision — Use results.tex and comparison_table.tex.

Reason — Main reference is now the verified five-seed combination-level result.

Evidence — evaluation_comparison.csv.

### 3. earlier response draft

File `state_holdout_20261116/reviewer_response.txt`.

Observed content — Earlier draft lacks the new six-paragraph integrated main-evaluation clarification.

Recommended revision — Use reviewer02_response.txt.

Reason — Distinguish fixed-split seed variability from repeated-partition variability.

Evidence — verification.json; paired_difference_summary.csv.

### 4. performance table

File `revision_round_20261116/manuscript_table.tex`.

Observed content — Verified five-seed baseline and ablation table.

Recommended revision — Retain verified values; clarify deterministic CIELAB-mean is evaluated once.

Reason — Values agree with independently recomputed baseline summaries.

Evidence — baseline_summary.csv.

### 5. Abstract

File `Full manuscript unavailable`.

Observed content — Original abstract sentence unavailable.

Recommended revision — If performance is stated, substitute abstract_sentence.tex as appropriate.

Reason — Exact wording preservation requires the original abstract.

Evidence — main_five_seed_summary.csv.

### 6. Methods input features

File `Full manuscript unavailable`.

Observed content — User reports an explicit formulation-ratio input claim; exact manuscript wording unavailable.

Recommended revision — Use input_feature_correction.tex and retain preparation-state definitions.

Reason — Verified 107-feature encoder uses class indicators and measured state inputs; explicit ratio field is absent.

Evidence — feature_audit.json; features.py:185,291,315; model.py:212,265.

### 7. Methods computing environment

File `Full manuscript unavailable`.

Observed content — User-supplied historical Python3.11.15/RTX3090 description.

Recommended revision — Report Python3.10.9, torch2.13.0+cpu and CPU for the formal evaluations summarized here.

Reason — Actual runtime files confirm the formal five-seed and held-out environments.

Evidence — verification.json.

### 8. Main result, baseline, MAE, median, P95 and threshold tables

File `Full manuscript unavailable`.

Observed content — Full manuscript table contents unavailable.

Recommended revision — Compare each cell with main_five_seed_summary.csv and baseline_summary.csv.

Reason — Each metric is aggregated per run; global numeric replacement would be inappropriate.

Evidence — baseline_per_seed.csv; main_five_seed_summary.csv.

### 9. Discussion and generalization claims

File `Full manuscript unavailable`.

Observed content — Full discussion wording unavailable.

Recommended revision — Use discussion.tex and qualify measured-input and C1–C12 scope.

Reason — Tests characterize state exclusion within the studied material system.

Evidence — stratified_summary.csv; leakage_audit.csv.