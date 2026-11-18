"""Generate reviewer and manuscript text exclusively from reconciled results."""
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import pandas as pd

OUT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
main = pd.read_csv(OUT/'main_five_seed_summary.csv').set_index('metric')
comparison = pd.read_csv(OUT/'evaluation_comparison.csv')
strata = pd.read_csv(OUT/'stratified_summary.csv')
paired = pd.read_csv(OUT/'paired_difference_summary.csv', index_col=0)
verification = json.loads((OUT/'verification.json').read_text(encoding='utf-8'))


def value(evaluation, metric='de76_mean'):
    return comparison[(comparison.evaluation==evaluation)&(comparison.metric==metric)].iloc[0]


def formatted(row, latex=False):
    return f"{row['mean']:.3f}" + (r' \pm ' if latex else ' ± ') + f"{row['sample_sd']:.3f}"


full, held, control = [value(x) for x in ['combination_level','state_held_out','matched_random']]
one = strata[(strata.stratum=='one_unseen')&(strata.metric=='de76_mean')].iloc[0]
two = strata[(strata.stratum=='two_unseen')&(strata.metric=='de76_mean')].iloc[0]
delta = paired.loc['de76_mean']
methods = r'''\subsection{Combination-level and pigment-state-held-out evaluation}
For the main evaluation, the 896 retained binary combinations were grouped by unordered pigment-state pair and randomly partitioned into training, validation, and test subsets containing 628, 134, and 134 samples. Each unordered pair occurred in one subset. The same pigment state could occur in different subsets through different combinations. CSP-Net and the learned baselines were trained independently using seeds 0, 1, 2, 3, and 42 while holding this partition fixed (split seed 42). Each model was initialized from scratch, and checkpoints were selected using validation mean $\Delta E_{ab}^{\ast}$.

We additionally evaluated five prespecified pigment-state-held-out partitions. Each partition excluded six states from six pigment classes, comprising three mineral particle-size states, one dilution state, and two formulation states. Across the five partitions, 28 distinct states and all 12 pigment classes were covered. Every retained combination containing at least one held-out state was assigned to testing. Combinations containing neither held-out state formed the training/validation pool, of which $15/85$ was allocated to validation. Partition and training seeds were 101--105. The state-selection schedule was fixed using seed 20261116 before training.

Each held-out partition had a corresponding random-combination control with exactly matched training, validation, and test counts and the same training seed and hyperparameters. All supplementary models were initialized from scratch. Input scaling was fitted using states appearing in training combinations, and target scaling used training resultant-color labels. Measured single-state CIELAB coordinates and reflectance spectra remained available for held-out states. Test combinations were classified as containing one or two held-out inputs, with a self-pair of a held-out state assigned to the latter category.

Metrics were calculated separately for each run and summarized using their unweighted mean and sample standard deviation. For the fixed-partition main evaluation, an approximate 95\% Student's $t$ confidence interval for the across-seed mean was calculated with four degrees of freedom. State-held-out and matched-control standard deviations describe variation across both partitions and training seeds. Their test sets overlap across rounds. All experiments summarized here used Python 3.10.9 and PyTorch 2.13.0+cpu on CPU with six threads.
'''
results = rf'''\subsection{{Predictive performance and generalization scope}}
On the fixed 134-sample test set, CSP-Net achieved an $\mathrm{{MAE}}_{{\mathrm{{Lab}}}}$ of ${formatted(main.loc['mae_Lab'],True)}$, a mean $\Delta E_{{ab}}^{{\ast}}$ of ${formatted(full,True)}$, and a mean $\Delta E_{{00}}$ of ${formatted(main.loc['de00_mean'],True)}$ across five training seeds. The approximate 95\% confidence interval for the across-seed mean $\Delta E_{{ab}}^{{\ast}}$ was $[{main.loc['de76_mean','ci95_low']:.3f}, {main.loc['de76_mean','ci95_high']:.3f}]$. All 48 states represented in the test set also occurred in training combinations.

Across five state-held-out partitions, the mean of the per-run mean $\Delta E_{{ab}}^{{\ast}}$ values was ${formatted(held,True)}$, compared with ${formatted(control,True)}$ for the matched-size random controls (Table~\ref{{tab:generalization-evaluation}}). The mean paired difference, calculated separately within each round as state-held-out minus control, was ${delta['mean']:.3f} \pm {delta['std']:.3f}$. These contrasts are descriptive. The matched controls account for sample counts while the test combinations and material distributions differ.

The corresponding errors were ${formatted(one,True)}$ for one held-out input and ${formatted(two,True)}$ for two held-out inputs. The latter group contained only 12--18 samples per round, including six held-state self-pairs. Median, P95, threshold proportions, material-group results, held-state IDs, and per-round sample counts are provided in the accompanying supplementary tables. Median and P95 summaries are averages of per-run statistics.
'''
discussion = r'''\subsection{Generalization scope and limitations}
The combination-level evaluation characterizes prediction of unseen combinations of previously characterized pigment states. The state-held-out experiments impose an additional requirement by excluding selected states from combination-model training and validation. Their higher errors relative to matched-size random controls indicate reduced performance under this evaluation condition. Sample composition, state selection, and training randomness also vary, limiting attribution of the observed difference to state exclusion alone.

This evaluation assumes that single-state CIELAB coordinates, reflectance spectra, and the implemented metadata are available at inference. Its scope is the studied C1--C12 pigment system. Prediction for unmeasured states or additional pigment classes requires further evaluation. Sparse two-held-out-input subsets and overlapping test combinations across repeated partitions limit precision and statistical interpretation.
'''
abstract = rf'''% Candidate replacement for the performance sentence. The full original abstract was unavailable for inspection.
Across five independent training seeds on a fixed 134-sample test set, CSP-Net achieved a mean $\Delta E_{{ab}}^{{\ast}}$ of ${formatted(full,True)}$ and a mean $\Delta E_{{00}}$ of ${formatted(main.loc['de00_mean'],True)}$ (mean $\pm$ sample standard deviation).
'''
table = r'''\begin{table}[ht]
\centering
\caption{Comparison of combination-level and pigment-state-held-out evaluations. Each row summarizes five runs.}
\label{tab:generalization-evaluation}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccc}
\hline
Evaluation & Training/validation $n$ & Test $n$ & Mean $\Delta E_{ab}^{\ast}$ \\
\hline
'''
for name, counts, test, row in [('Combination-level','628/134','134',full),
                               ('State-held-out','562--590/120--126','180--214',held),
                               ('Matched-size random','562--590/120--126','180--214',control)]:
    table += name+' & '+counts+' & '+test+' & $'+formatted(row,True)+'$ '+r'\\'+'\n'
table += r'''\hline
\end{tabular}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize
Values are the mean $\pm$ sample standard deviation of per-run mean errors. The combination-level row varies training seeds on one fixed partition. The other rows vary partitions and training seeds, with exactly matched subset counts within each round. Their test samples overlap across rounds.
\end{minipage}
\end{table}
'''
feature = r'''Each pigment-state input comprised 107 features, including measured CIELAB coordinates, particle-size grade, dilution, pigment property, 12 pigment-class indicators, and 89 reflectance bands from 340 to 780~nm at 5-nm intervals. For the C11--C12 formulation states, state-dependent variation was represented through the measured CIELAB and reflectance inputs. The two state inputs were processed by a shared residual encoder and combined using symmetric mean, absolute-difference, and elementwise-product features.
'''
overall = rf'''% Replacement for the supplied overall-performance paragraph.
CSP-Net was evaluated on the same 134-sample held-out test set across five independent training seeds (0, 1, 2, 3, and 42). Values are reported as the mean $\pm$ sample standard deviation of per-run statistics. The $\mathrm{{MAE}}_{{\mathrm{{Lab}}}}$ was ${formatted(main.loc['mae_Lab'],True)}$. For CIE 1976, the mean $\Delta E_{{ab}}^{{\ast}}$ was ${formatted(full,True)}$, the median was ${formatted(main.loc['de76_median'],True)}$, and the P95 was ${formatted(main.loc['de76_p95'],True)}$. The proportion with $\Delta E_{{ab}}^{{\ast}}<5$ was $({main.loc['de76_lt5_percent','mean']:.2f} \pm {main.loc['de76_lt5_percent','sample_sd']:.2f})\%$.

For CIEDE2000, the mean $\Delta E_{{00}}$ was ${formatted(main.loc['de00_mean'],True)}$, the median was ${formatted(main.loc['de00_median'],True)}$, and the P95 was ${formatted(main.loc['de00_p95'],True)}$. The first and third quartiles were ${formatted(main.loc['de00_q25'],True)}$ and ${formatted(main.loc['de00_q75'],True)}$, respectively. The proportions with $\Delta E_{{00}}<2$ and $\Delta E_{{00}}<5$ were $({main.loc['de00_lt2_percent','mean']:.2f} \pm {main.loc['de00_lt2_percent','sample_sd']:.2f})\%$ and $({main.loc['de00_lt5_percent','mean']:.2f} \pm {main.loc['de00_lt5_percent','sample_sd']:.2f})\%$, respectively.
'''
for filename,text in [('methods.tex',methods),('results.tex',results),('discussion.tex',discussion),
                      ('abstract_sentence.tex',abstract),('comparison_table.tex',table),
                      ('input_feature_correction.tex',feature),('overall_performance.tex',overall)]:
    (OUT/filename).write_text(text,encoding='utf-8')
response = f'''We thank the reviewer for highlighting the distinction between combination-level and pigment-state-level generalization.

The random-combination evaluation measures prediction of unseen combinations of previously characterized pigment states. Splitting is performed by unordered pigment-state pair, so each combination belongs to one subset. A given state can occur in multiple subsets through different combinations. Our audit confirmed that all 48 test states were represented in training combinations.

The formal main results now use five independently initialized trainings with seeds 0, 1, 2, 3, and 42 on the same 628/134/134 training/validation/test partition. CSP-Net achieved a mean CIE 1976 color difference of {formatted(full)} (mean ± sample SD across training seeds), with an approximate 95% Student's t interval of [{main.loc['de76_mean','ci95_low']:.3f}, {main.loc['de76_mean','ci95_high']:.3f}] for the across-seed mean under this fixed partition.

We completed five additional pigment-state-held-out evaluations. Each round held out six states, and every retained combination involving a held-out state was excluded from training and validation and assigned to testing. The five rounds covered 28 distinct states and all 12 pigment classes. Each model was initialized from scratch, and preprocessing was fitted using training data. Mean CIE 1976 color difference was {formatted(held)} across held-out rounds and {formatted(control)} across five corresponding random-combination controls with exactly matched training, validation, and test counts. The mean of the five paired differences was {delta['mean']:.3f} ± {delta['std']:.3f}. Here, SD describes variation across partitions and training seeds. Test combinations overlap across rounds, and these differences are reported descriptively.

The higher errors under state exclusion indicate reduced performance when predicting combinations involving states excluded from combination-model training. These experiments retain measured single-state CIELAB coordinates, reflectance spectra, and the implemented metadata as inputs. The matched controls account for sample counts, while differences in material and test-set composition remain. The evaluation characterizes the studied C1–C12 pigment system. Generalization to additional pigment classes or unmeasured states remains to be evaluated. Subsets with two held-out inputs contain only 12–18 samples per round.

The accompanying proposed Methods, Results, and Discussion revisions clarify the splitting protocols, distinguish the sources of variability, report the additional evaluation and matched controls, and define the scope of generalization. We also provide corrected input-feature wording and a replacement performance sentence for the abstract. These texts are supplied for incorporation into the manuscript.
'''
(OUT/'reviewer02_response.txt').write_text(response,encoding='utf-8')
checklist = [
 {'file':'Conversation-supplied manuscript paragraph','location':'Overall predictive performance','original':'Single-run MAE 2.62; mean Delta E76 5.20; single-run medians, P95 and threshold proportions',
  'recommended':'Use overall_performance.tex, including per-run statistics averaged over five seeds','reason':'Formal reporting decision uses fixed-split five-seed results','source':'main_five_seed_summary.csv'},
 {'file':'experiments/holdout/state_holdout_20261116/manuscript_suggestions.tex','location':'line 5, Results','original':'Original checkpoint comparison uses historical single-run performance',
  'recommended':'Use results.tex and comparison_table.tex','reason':'Main reference is now the verified five-seed combination-level result','source':'evaluation_comparison.csv'},
 {'file':'experiments/holdout/state_holdout_20261116/reviewer_response.txt','location':'earlier response draft','original':'Earlier draft lacks the new six-paragraph integrated main-evaluation clarification',
  'recommended':'Use reviewer02_response.txt','reason':'Distinguish fixed-split seed variability from repeated-partition variability','source':'verification.json; paired_difference_summary.csv'},
 {'file':'experiments/formal/revision_round_20261116/manuscript_table.tex','location':'performance table','original':'Verified five-seed baseline and ablation table',
  'recommended':'Retain verified values; clarify deterministic CIELAB-mean is evaluated once','reason':'Values agree with independently recomputed baseline summaries','source':'baseline_summary.csv'},
 {'file':'Full manuscript unavailable','location':'Abstract','original':'Original abstract sentence unavailable',
  'recommended':'If performance is stated, substitute abstract_sentence.tex as appropriate','reason':'Exact wording preservation requires the original abstract','source':'main_five_seed_summary.csv'},
 {'file':'Full manuscript unavailable','location':'Methods input features','original':'User reports an explicit formulation-ratio input claim; exact manuscript wording unavailable',
  'recommended':'Use input_feature_correction.tex and retain preparation-state definitions','reason':'Verified 107-feature encoder uses class indicators and measured state inputs; explicit ratio field is absent','source':'feature_audit.json; features.py:185,291,315; model.py:212,265'},
 {'file':'Full manuscript unavailable','location':'Methods computing environment','original':'User-supplied historical Python3.11.15/RTX3090 description',
  'recommended':'Report Python3.10.9, torch2.13.0+cpu and CPU for the formal evaluations summarized here','reason':'Actual runtime files confirm the formal five-seed and held-out environments','source':'verification.json'},
 {'file':'Full manuscript unavailable','location':'Main result, baseline, MAE, median, P95 and threshold tables','original':'Full manuscript table contents unavailable',
  'recommended':'Compare each cell with main_five_seed_summary.csv and baseline_summary.csv','reason':'Each metric is aggregated per run; global numeric replacement would be inappropriate','source':'baseline_per_seed.csv; main_five_seed_summary.csv'},
 {'file':'Full manuscript unavailable','location':'Discussion and generalization claims','original':'Full discussion wording unavailable',
  'recommended':'Use discussion.tex and qualify measured-input and C1–C12 scope','reason':'Tests characterize state exclusion within the studied material system','source':'stratified_summary.csv; leakage_audit.csv'},
]
pd.DataFrame(checklist).to_csv(OUT/'consistency_audit.csv',index=False,encoding='utf-8-sig')
tex_files = [str(p.relative_to(WORK)) for p in WORK.rglob('*.tex')
             if OUT not in p.parents and '.git' not in p.parts and '.venv' not in p.parts]
(OUT/'consistency_audit.md').write_text('# Manuscript consistency audit\n\nThe accessible LaTeX files are suggestion fragments. A full manuscript, main document, or original abstract was not located. The audit covers these fragments and the overall-performance paragraph supplied in the conversation.\n\n'+
 '\n'.join('- '+p for p in tex_files)+'\n\n'+
 '\n\n'.join(f"### {i+1}. {r['location']}\n\nFile `{r['file']}`.\n\nObserved content — {r['original']}.\n\nRecommended revision — {r['recommended']}.\n\nReason — {r['reason']}.\n\nEvidence — {r['source']}." for i,r in enumerate(checklist)),encoding='utf-8')
limitations = '''# Remaining limitations

- The original CUDA training environment has incomplete independently verifiable records. Cross-environment retraining differences remain unresolved. All formal results in the new manuscript and reviewer texts use the verified CPU five-seed evaluation.
- Explicit C11–C12 formulation-ratio inputs are absent from the tested 107-feature encoder. State-dependent measured Lab and spectra provide observed preparation information. Recovery of formulation ratios or their isolated effects has not been evaluated. The paper's input description should follow the tested implementation.
- Main SD and t intervals condition on one fixed split and CPU runtime. Held-out/control SD includes partition and training-seed variation. These quantities have different uncertainty scopes.
- Two-held-out-input test subsets contain 12–18 samples, including six held-state self-pairs per run. Tail estimates and comparisons have limited precision.
- Repeated partitions share test combinations. Paired differences are descriptive and do not establish statistical significance. Matched counts leave differences in material composition and test identities.
- Fresh initialization in held-out runs is supported by the preserved runner and trainer call sequence. Held-out initial parameter hashes and pre-training RNG snapshots were not saved, so this aspect cannot be retrospectively verified from such artifacts. Saved normalization parameters were independently refitted and verified exactly.
- A full manuscript was not available. Exact Abstract/Methods/Discussion line-by-line checks remain pending the source text. Local suggestion fragments and the user-supplied results paragraph were inspected.
'''
(OUT/'remaining_limitations.md').write_text(limitations,encoding='utf-8')
counts = pd.read_csv(OUT/'held_states_and_counts.csv')
report = '# Evaluation reconciliation report\n\n## Scope and provenance\n\nThis task reuses completed experiments and performs read-only verification. The formal main evaluation is revision_round_20261116/comparison, comprising five seeds per learned model. State-held-out and matched controls are state_holdout_20261116/held_1--5 and control_1--5. Data, weights, prior results, and manuscript fragments remain protected by the initial inventory and Git-state comparison. All new artifacts are collected in this directory.\n\n'
report += '## Main five-seed verification\n\nSeeds 0,1,2,3,42 share the exact 628/134/134 unordered-pair partition and 134 test IDs in identical order, with equal ground truths. Saved training hyperparameters are identical after excluding seed and output location. All requested metrics were independently recomputed from predictions. Learned-baseline predictions and per-seed results were also verified. Scalers were independently refitted on training data. Formal result files are referenced explicitly, preventing inclusion of historical single-run metrics.\n\n'
report += f"Mean Delta E76 is {formatted(full)}, mean Delta E00 is {formatted(main.loc['de00_mean'])}, and MAE_Lab is {formatted(main.loc['mae_Lab'])}. The approximate seed-mean 95% t interval for mean Delta E76 is [{main.loc['de76_mean','ci95_low']:.6f}, {main.loc['de76_mean','ci95_high']:.6f}]. All requested main metrics, additional quartiles, threshold proportions and their SDs are in main_five_seed_summary.csv.\n\n"
report += '## Held-out and control verification\n\nAll 896 unique unordered combinations and 48 measured states were reconstructed. Each held-out run excludes its six held states from training and validation, uses all incident combinations as test, and contains no unordered-pair overlap between subsets. Saved split states and prediction states were checked against raw combination records. Models and 107-feature schemas match the formal main model. Training hyperparameters match after excluding path, seed and split-routing fields. Training input and target scaler fits were independently reproduced exactly. Validation-based checkpoint selection was replayed from histories. Run logs and source show fresh constructors before optimization. Historical initial parameter hashes are unavailable. One/two-held-out classifications include identical-state self-pairs as Type II. Each control exactly matches its corresponding held-out subset counts and training seed.\n\n'
report += '| Run | Seed | Held states | Train | Validation | Test | One unseen | Two unseen |\n|---|---:|---|---:|---:|---:|---:|---:|\n'
for row in counts.itertuples():
    report += f'| {row.run} | {row.seed} | {row.held_states} | {row.train_n} | {row.val_n} | {row.test_n} | {row.one_unseen_n} | {row.two_unseen_n} |\n'
report += '\n## Reconciled comparison\n\n| Evaluation | Mean Delta E76 | Uncertainty source |\n|---|---:|---|\n'
for name,row,scope in [('Combination level',full,'Training seeds on a fixed partition'),('State held out',held,'State partitions and training seeds'),('Matched-size random',control,'Random partitions and training seeds')]:
    report += f'| {name} | {formatted(row)} | {scope} |\n'
report += f"\nPaired held-out-minus-control mean difference is {delta['mean']:.6f}, with sample SD {delta['std']:.6f}, computed from five actual within-round differences. Pairing uses seed and exact subset-count correspondence, while test identities differ. Type I mean error is {formatted(one)} and Type II is {formatted(two)}. All repeated summaries average per-run metrics equally. Group and state tables retain per-run counts and avoid interpreting shared observations as independent. No interval for a held-out/control difference or statistical significance claim is supplied.\n\n"
report += '## Model input audit and source locations\n\nBoth evaluations use 107 features per state. Their exact schema is saved in feature_audit.json. The schema contains Lab (3), mesh/dilution/pigment property (3), pigment-class indicators (12), and reflectance bands (89). C11/C12 class indicators identify the classes, and measured state Lab/spectra represent observed differences among preparation states. There is no explicit formulation-ratio field in the tested checkpoint schema. Source support includes color-dataset/src/color_mix/features.py:185 (class versus composition modes), :291 (raw features), :299 (metadata), and :315 (branch selection), plus model.py:212 and :265 (shared residual network and symmetric fusion). Train.py:502 sets seeds, :510 builds the encoder, :523 fits target scaling, :590 constructs a fresh model, :695 selects the best validation score, and :717 restores that run\'s selected checkpoint. State-holdout run.py:122 onward provides the split wrapper and calls the trainer. Source files are identical after line-ending normalization. features.py has five CRLF/LF differences that change its byte hash, with identical normalized content. Per-file evidence is in source_comparison.csv. CPU and CUDA performance differences are not causally explained by these checks.\n\n'
report += '## Environment\n\nBoth evaluations record Python3.10.9, torch2.13.0+cpu, NumPy2.2.6, CPU and six threads. Exact recorded environments are in verification.json. Historical user-supplied GPU environment details do not describe the formal results used in the new text.\n\n'
report += '## Manuscript and reviewer deliverables\n\nThe six-paragraph reviewer02_response.txt follows acknowledgment, split clarification, main evaluation, additional experiment, interpretation and proposed revisions. methods.tex, results.tex, discussion.tex, abstract_sentence.tex, comparison_table.tex, input_feature_correction.tex and overall_performance.tex are copyable source text. A complete manuscript was unavailable, so Abstract and other full-text changes are conditional proposals. consistency_audit.csv records accessible file positions, observed content, recommendations, rationale and evidence. All new manuscript and response text uses five-seed main results. Remaining limitations are recorded separately.\n\n'
report += '## Reproducibility and integrity\n\nFrom the workspace root, run `.venv/Scripts/python.exe -B reviewer02_reconciled_20261116/reconcile.py --recheck`, followed by `.venv/Scripts/python.exe -B reviewer02_reconciled_20261116/build_documents.py`. The first command reuses the initial protection manifest and recomputes all verification tables. It performs no training. A fresh audit can be performed by copying the two scripts into a new sibling directory and omitting --recheck. integrity_result.json contains the final file/Git verification.\n'
(OUT/'REPORT.md').write_text(report,encoding='utf-8')
print('Generated reviewer response, seven LaTeX fragments, consistency audit, report and limitations.')
