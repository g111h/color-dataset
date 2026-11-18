# Pigment-state-held-out evaluation

## Objective
Characterize prediction for pigment states excluded from combination-model training in response to Reviewer 02.

## Dataset and protocol
The archived data contain 896 unique unordered combinations of 48 measured states from C1--C12. Six states from six pigment classes are held out per run. Three represent mineral particle-size grades, one dilution, and two formulation ratios. Selection schedules were fixed before training using seed 20261116. Training and partition seeds are 101--105. Exact state IDs and file hashes are in protocol.json. Every combination involving a held-out state is tested, including self-pairs. Validation uses 15/85 of the remaining pool. Actual split and material distributions are in split_distributions.csv. Original splitting groups unordered state pairs, then randomly assigns 628/134/134 combinations. Original split state coverage is recorded in original_split_audit.json.

## Training configuration
The original color_mix.train.train and ResidualSymmetricMixNet implementations are imported read-only. The independent wrapper temporarily supplies in-memory partitions. Network configuration matches the formal checkpoint exactly. The 107 inputs comprise single-state Lab, mesh, dilution, pigment_property, 12 pigment-class indicators and 89 reflectance bands from 340 to 780 nm at 5-nm spacing. Shared residual pigment towers feed symmetric mean, absolute difference and elementwise product fusion, followed by separate prediction heads. The formal encoder has no explicit formulation-ratio feature. C11--C12 formulation states retain their measured Lab and spectra and original metadata. Training uses AdamW, lr0.002, weight decay0.001, batch64, max300 epochs, MSE, gradient clip5, dropout0.02, ReduceLROnPlateau factor0.5/patience20, early stopping80, min_delta0.0001. Validation mean Delta E76 selects the checkpoint. CPU runtime details are in environment.json. The smoke run is excluded from all tables.

## Leakage prevention
Each run asserts unordered-pair disjointness and held-state exclusion from training and validation before and after training. Input scaler parameters are independently refitted from training states and compared exactly with the saved checkpoint. Target scaler parameters are independently refitted from training targets. The original checkpoint supplies configuration and the original reference evaluation. Every additional model starts with the original trainer's fresh initialization. Test resultant-color labels are used for final evaluation. Source loading extracts measured single-state inputs separately. Held-out single-state measurements remain available.

## Observed quantitative results
| Evaluation | Runs | Mean test n | Mean Delta E76 | SD of mean Delta E76 | Mean median | Mean P95 |
|---|---:|---:|---:|---:|---:|---:|
| Original random split | 1 | 134.0 | 5.199 | N/A | 4.599 | 11.440 |
| State-held-out | 5 | 203.8 | 7.424 | 1.085 | 6.202 | 16.731 |
| Matched-size random control | 5 | 203.8 | 5.984 | 0.348 | 4.843 | 13.599 |
| one_unseen | 5 | 187.6 | 7.386 | 0.998 | 6.124 | 16.335 |
| two_unseen | 5 | 16.2 | 7.855 | 2.160 | 6.845 | 16.006 |

All repeated-experiment entries average the corresponding per-run statistic with equal run weights. Test n is a mean count. Median and P95 columns average per-run medians and percentiles.

## Error analysis

State-held-out per-run mean errors range from 6.343 to 8.993. Across-run material-group mean errors (mean +/- sample SD) are MM 6.990 +/- 1.334, MN 8.206 +/- 1.690, NN 6.966 +/- 1.443.

Type II has only 12--18 samples per run, including held-state self-pairs. These small groups have unstable tail statistics. The formulation categories account for two held states per run by design. The eight C11--C12 states are all covered before two repeat in run 5. The overall schedule covers 28 distinct held states and all 12 pigment classes. Per-state errors are listed in Table C, with each combination counted once per implicated held state.

All five held-out runs and five matched-size controls completed. State-held-out mean test error across runs was 7.424 (SD 1.085). Matched-size random controls yielded 5.984 (SD 0.348). Table B reports every run. Tables C--E provide held-state, unseen-type, and material-group analyses. Table F contains leakage checks.

## Interpretation and limitations
The original random split evaluates combinations whose component states occur during training. State-held-out results measure exclusion from combination training while retaining measured single-state inputs. Errors vary with state selection, sample count, group distribution, and training randomness. Matched-size controls match counts and share training settings but have different test combinations. Original CUDA and current CPU experiments have different environments. Their training discrepancy remains unresolved. The five partitions have overlapping test samples, so no independent-run confidence interval or significance claim is provided. Two-unseen samples can be sparse. State-specific rows can share combinations and should not be pooled as independent observations. The pooled boxplots show run-sample occurrences, including repeated combinations. Results support conclusions within C1--C12 with measured state inputs. The mineral, dilution, and formulation labels describe material preparation; actual model input fields retain the original implementation.

## Reproducibility and integrity
The actual commands from the workspace root were `.venv/Scripts/python.exe -B state_holdout_20261116/run.py` and `.venv/Scripts/python.exe -B state_holdout_20261116/summarize.py`. To repeat training, create a fresh sibling directory under the workspace root and copy only run.py and summarize.py into it, then execute those scripts using the same interpreter. Keep the original project and archived inputs in place. The runner refuses to replace an existing integrity manifest. Required dependencies are the original project's environment plus pandas, numpy, matplotlib and colour-science. Git state and SHA-256 inventories before and after training are preserved. integrity_result.json records original-project protection. All experimental files are outside the original project. Copyable manuscript suggestions and a reviewer response are provided as separate files. Manuscript edits have not been applied.
