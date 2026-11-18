"""Recalculate tables and publication figures from exported predictions."""
import json
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def metrics(f):
    return {'n': len(f), 'mean_de76': f.de76.mean(), 'median_de76': f.de76.median(),
            'p95_de76': f.de76.quantile(.95), 'mae_Lab': f.mae_Lab.mean(),
            'de76_lt5_percent': (f.de76 < 5).mean() * 100, 'mean_de00': f.de00.mean()}


def family(code):
    return int(code.split('-')[0][1:])


def category(code):
    return 'particle-size grade' if family(code) <= 7 else ('dilution' if family(code) <= 10 else 'formulation ratio')


f = pd.read_csv(ROOT / 'all_predictions.csv')
true = f[['true_L', 'true_a', 'true_b']].to_numpy()
pred = f[['pred_L', 'pred_a', 'pred_b']].to_numpy()
np.testing.assert_allclose(np.linalg.norm(pred-true, axis=1), f.de76, atol=1e-10)
np.testing.assert_allclose(np.abs(pred-true).mean(axis=1), f.mae_Lab, atol=1e-10)
per_run = pd.DataFrame([{'run_id': run, **metrics(part)} for run, part in f.groupby('run_id')])
per_run.to_csv(ROOT / 'table_B_per_run.csv', index=False)
tables = []
for field, filename in [('unseen_type', 'table_D_unseen_type.csv'), ('group', 'table_E_groups.csv')]:
    table = pd.DataFrame([{'run_id': run, field: label, **metrics(part)}
                          for (run, label), part in f.groupby(['run_id', field])])
    table.to_csv(ROOT / filename, index=False)
    tables.append(table)
protocol = json.loads((ROOT / 'protocol.json').read_text(encoding='utf-8'))
state_rows = []
for i, held in enumerate(protocol['held_states'], 1):
    part = f[f.run_id == f'held_{i}']
    for state in held:
        chosen = part[(part.state_a == state) | (part.state_b == state)]
        state_rows.append({'run_id': f'held_{i}', 'held_state': state, 'preparation_variable': category(state), **metrics(chosen)})
pd.DataFrame(state_rows).to_csv(ROOT / 'table_C_states.csv', index=False)
comparison = []
for label, rows in [('Original random split', per_run[per_run.run_id == 'original_random']),
                    ('State-held-out', per_run[per_run.run_id.str.startswith('held_')]),
                    ('Matched-size random control', per_run[per_run.run_id.str.startswith('control_')])]:
    comparison.append({'evaluation': label, 'runs': len(rows),
                       **{key: rows[key].mean() for key in metrics(f)},
                       **{key+'_sd': rows[key].std(ddof=1) if len(rows)>1 else np.nan for key in metrics(f)}})
for label in ['one_unseen', 'two_unseen']:
    rows = tables[0][(tables[0].run_id.str.startswith('held_')) & (tables[0].unseen_type == label)]
    comparison.append({'evaluation': label, 'runs': len(rows),
                       **{key: rows[key].mean() for key in metrics(f)},
                       **{key+'_sd': rows[key].std(ddof=1) for key in metrics(f)}})
comp = pd.DataFrame(comparison)
comp.to_csv(ROOT / 'table_A_comparison.csv', index=False)
distributions = []
import run as experiment
formal = experiment.torch.load(experiment.BATCH / 'inputs/formal_cspnet_reference.pt', map_location='cpu', weights_only=False)
args = formal['training_args'].copy()
args.update(lab_csv=str(experiment.BATCH / 'inputs/archived_training_table.csv'))
original_parts = experiment.trainer._load_record_splits(argparse.Namespace(**args))[:3]
original_split = pd.DataFrame([{'split': label, 'sample_id': r.label, 'state_a': r.color_a,
                               'state_b': r.color_b, 'group': experiment.group(r)}
                              for label, part in zip(['train', 'val', 'test'], original_parts) for r in part])
original_split.to_csv(ROOT / 'original_split.csv', index=False)
for folder in [ROOT] + sorted(ROOT.glob('held_*')) + sorted(ROOT.glob('control_*')):
    if folder == ROOT:
        split = original_split
    else:
        split = pd.read_csv(folder / 'split.csv')
    for label, part in split.groupby('split'):
        codes = set(part.state_a) | set(part.state_b)
        distributions.append({'run_id': folder.name, 'split': label, 'n': len(part), 'states': len(codes),
                              **{g: (part.group == g).sum() for g in ['MM', 'MN', 'NN']},
                              **{v: sum(category(c) == v for c in codes) for v in ['particle-size grade', 'dilution', 'formulation ratio']}})
pd.DataFrame(distributions).to_csv(ROOT / 'split_distributions.csv', index=False)
write_manifest = {'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (experiment.PROJECT / 'src/color_mix').glob('*.py')},
                  'packages': {name: importlib.metadata.version(name) for name in
                   ['torch', 'numpy', 'pandas', 'scipy', 'colour-science', 'matplotlib', 'tqdm']},
                  'self_pairs': sum(r.color_a == r.color_b for part in original_parts for r in part),
                  'duplicate_pairs': 896-len({r.pair_key for part in original_parts for r in part}),
                  'held_type_counts': f[f.run_id.str.startswith('held_')].groupby(['run_id', 'unseen_type']).size().reset_index(name='n').to_dict('records')}
(ROOT / 'reproducibility.json').write_text(json.dumps(write_manifest, indent=2), encoding='utf-8')
verification = []
for folder in sorted(ROOT.glob('held_*')) + sorted(ROOT.glob('control_*')):
    cp = experiment.torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    recorded = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    best, epoch = float('inf'), -1
    for row in recorded['history']:
        if row['val']['delta_e76_mean'] < best - cp['training_args']['min_delta']:
            best, epoch = row['val']['delta_e76_mean'], row['epoch']
    assert epoch == cp['best_epoch'] and best == cp['best_val_delta_e76']
    predictions = pd.read_csv(folder / 'predictions.csv')
    split = pd.read_csv(folder / 'split.csv')
    assert set(predictions.combination_id) == set(split.loc[split.split == 'test', 'sample_id'])
    assert abs(metrics(predictions)['mean_de76'] - recorded['test']['delta_e76_mean']) < 1e-4
    verification.append({'run_id': folder.name, 'best_epoch': epoch, 'trained_epochs': len(recorded['history']),
                         'test_predictions_complete': True, 'selection_replayed': True,
                         'metrics_recomputed': True})
pd.DataFrame(verification).to_csv(ROOT / 'independent_verification.csv', index=False)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(6.8, 3.8))
for i, prefix in enumerate(['original_random', 'held_', 'control_']):
    values = per_run[per_run.run_id.str.startswith(prefix)].mean_de76
    ax.scatter(np.full(len(values), i), values, color=['#555555', '#287C8E', '#B87531'][i], s=36)
ax.set_xticks([0, 1, 2], ['Original random', 'State held out', 'Matched-size random'])
ax.set_ylabel(r'Mean $\Delta E_{ab}^{\ast}$')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(ROOT / f'comparison.{ext}', dpi=220)
plt.close(fig)
held = f[f.run_id.str.startswith('held_')]
for column, labels, name in [('unseen_type', ['one_unseen', 'two_unseen'], 'unseen_types'),
                              ('group', ['MM', 'MN', 'NN'], 'pigment_groups')]:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    display_labels = ['One unseen state', 'Two unseen states'] if column == 'unseen_type' else labels
    ax.boxplot([held.loc[held[column] == label, 'de76'] for label in labels], tick_labels=display_labels,
               showfliers=False, widths=.5)
    ax.set_ylabel(r'$\Delta E_{ab}^{\ast}$')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(ROOT / f'{name}.{ext}', dpi=220)
    plt.close(fig)
original, state, control, one, two = comparison
summary = lambda row: f"{row['mean_de76']:.3f} (SD {row.get('mean_de76_sd', float('nan')):.3f})"
latex = rf'''\subsection{{Pigment-state-held-out evaluation}}
We evaluated five prespecified state-held-out partitions. Each partition held out six states from six pigment classes, comprising three mineral states, one dilution state, and two formulation states. All combinations containing at least one held-out state were assigned to the test set. The remaining combinations were divided into training and validation sets using a validation fraction of $15/85$. Training and partition seeds were 101--105. The original CSP-Net architecture and training settings were retained, and each model was initialized from scratch. Input scaling was fitted using states represented in training combinations, and output scaling used training targets. Measured single-state features remained available for held-out states. Five random-combination controls used exactly matched subset sizes.

\subsection{{Results of state-held-out evaluation}}
The original checkpoint achieved a test mean $\Delta E_{{ab}}^{{\ast}}$ of {original['mean_de76']:.3f}. Across five state-held-out runs, the mean of the per-run test means was {state['mean_de76']:.3f} $\pm$ {state['mean_de76_sd']:.3f}, compared with {control['mean_de76']:.3f} $\pm$ {control['mean_de76_sd']:.3f} for matched-size random controls (mean $\pm$ sample SD). The corresponding errors were {one['mean_de76']:.3f} $\pm$ {one['mean_de76_sd']:.3f} for one held-out input and {two['mean_de76']:.3f} $\pm$ {two['mean_de76_sd']:.3f} for two held-out inputs. A self-pair of a held-out state was assigned to the latter category.

\subsection{{Generalization scope}}
The original random-combination evaluation measures prediction of held-out combinations of states represented during training. The additional evaluation characterizes generalization to states excluded from combination-model training, conditional on their measured single-state inputs. Training set size and composition also change under state exclusion. Matched-size controls account for sample count while residual composition differences remain. The repeated test sets overlap, and the reported SD describes variability across partitions and training seeds. Generalization to unmeasured states or pigment classes beyond C1--C12 remains untested.
'''
(ROOT / 'manuscript_suggestions.tex').write_text(latex, encoding='utf-8')
response = f'''We thank the reviewer for highlighting the distinction between combination-level and pigment-state-level generalization. Our audit confirms that the original test states were represented in training combinations. We completed five additional evaluations, each excluding six prespecified states from both training and validation combinations. Models were initialized from scratch, and all combinations involving held-out states were tested. The across-run mean test Delta E76 was {state['mean_de76']:.3f} +/- {state['mean_de76_sd']:.3f}, compared with {control['mean_de76']:.3f} +/- {control['mean_de76_sd']:.3f} for five matched-size random controls. One-held-out-input and two-held-out-input errors were {one['mean_de76']:.3f} and {two['mean_de76']:.3f}, respectively. Single-state measurements were available as inputs. These results characterize generalization within the studied pigment system. Test sets overlap across runs, so the SD is descriptive. Proposed Methods, Results, and Discussion additions are supplied alongside this response for incorporation into the manuscript. Original training used CUDA, whereas the additional runs used CPU, and the original retraining discrepancy remains unresolved.'''
(ROOT / 'reviewer_response.txt').write_text(response, encoding='utf-8')
report = f'''# Pigment-state-held-out evaluation

## Objective
Characterize prediction for pigment states excluded from combination-model training in response to Reviewer 02.

## Dataset and protocol
The archived data contain 896 unique unordered combinations of 48 measured states from C1--C12. Six states from six pigment classes are held out per run. Three represent mineral particle-size grades, one dilution, and two formulation ratios. Selection schedules were fixed before training using seed 20261116. Training and partition seeds are 101--105. Exact state IDs and file hashes are in protocol.json. Every combination involving a held-out state is tested, including self-pairs. Validation uses 15/85 of the remaining pool. Actual split and material distributions are in split_distributions.csv. Original splitting groups unordered state pairs, then randomly assigns 628/134/134 combinations. Original split state coverage is recorded in original_split_audit.json.

## Training configuration
The original color_mix.train.train and ResidualSymmetricMixNet implementations are imported read-only. The independent wrapper temporarily supplies in-memory partitions. Network configuration matches the formal checkpoint exactly. The 107 inputs comprise single-state Lab, mesh, dilution, pigment_property, 12 pigment-class indicators and 89 reflectance bands from 340 to 780 nm at 5-nm spacing. Shared residual pigment towers feed symmetric mean, absolute difference and elementwise product fusion, followed by separate prediction heads. The formal encoder has no explicit formulation-ratio feature. C11--C12 formulation states retain their measured Lab and spectra and original metadata. Training uses AdamW, lr0.002, weight decay0.001, batch64, max300 epochs, MSE, gradient clip5, dropout0.02, ReduceLROnPlateau factor0.5/patience20, early stopping80, min_delta0.0001. Validation mean Delta E76 selects the checkpoint. CPU runtime details are in environment.json. The smoke run is excluded from all tables.

## Leakage prevention
Each run asserts unordered-pair disjointness and held-state exclusion from training and validation before and after training. Input scaler parameters are independently refitted from training states and compared exactly with the saved checkpoint. Target scaler parameters are independently refitted from training targets. The original checkpoint supplies configuration and the original reference evaluation. Every additional model starts with the original trainer's fresh initialization. Test resultant-color labels are used for final evaluation. Source loading extracts measured single-state inputs separately. Held-out single-state measurements remain available.

## Observed quantitative results
'''
report += '| Evaluation | Runs | Mean test n | Mean Delta E76 | SD of mean Delta E76 | Mean median | Mean P95 |\n|---|---:|---:|---:|---:|---:|---:|\n'
for row in comparison:
    sd = row.get('mean_de76_sd', float('nan'))
    sd_text = f'{sd:.3f}' if np.isfinite(sd) else 'N/A'
    report += f"| {row['evaluation']} | {row['runs']} | {row['n']:.1f} | {row['mean_de76']:.3f} | {sd_text} | {row['median_de76']:.3f} | {row['p95_de76']:.3f} |\n"
report += '\nAll repeated-experiment entries average the corresponding per-run statistic with equal run weights. Test n is a mean count. Median and P95 columns average per-run medians and percentiles.\n\n'
group_stats = tables[1][tables[1].run_id.str.startswith('held_')].groupby('group').mean_de76.agg(['mean', 'std'])
report += '## Error analysis\n\n'
report += 'State-held-out per-run mean errors range from ' + f"{per_run[per_run.run_id.str.startswith('held_')].mean_de76.min():.3f} to {per_run[per_run.run_id.str.startswith('held_')].mean_de76.max():.3f}. "
report += 'Across-run material-group mean errors (mean +/- sample SD) are ' + ', '.join(f'{g} {row["mean"]:.3f} +/- {row["std"]:.3f}' for g, row in group_stats.iterrows()) + '.\n\n'
report += 'Type II has only 12--18 samples per run, including held-state self-pairs. These small groups have unstable tail statistics. The formulation categories account for two held states per run by design. The eight C11--C12 states are all covered before two repeat in run 5. The overall schedule covers 28 distinct held states and all 12 pigment classes. Per-state errors are listed in Table C, with each combination counted once per implicated held state.\n\n'
report += f'''All five held-out runs and five matched-size controls completed. State-held-out mean test error across runs was {summary(state)}. Matched-size random controls yielded {summary(control)}. Table B reports every run. Tables C--E provide held-state, unseen-type, and material-group analyses. Table F contains leakage checks.

## Interpretation and limitations
The original random split evaluates combinations whose component states occur during training. State-held-out results measure exclusion from combination training while retaining measured single-state inputs. Errors vary with state selection, sample count, group distribution, and training randomness. Matched-size controls match counts and share training settings but have different test combinations. Original CUDA and current CPU experiments have different environments. Their training discrepancy remains unresolved. The five partitions have overlapping test samples, so no independent-run confidence interval or significance claim is provided. Two-unseen samples can be sparse. State-specific rows can share combinations and should not be pooled as independent observations. The pooled boxplots show run-sample occurrences, including repeated combinations. Results support conclusions within C1--C12 with measured state inputs. The mineral, dilution, and formulation labels describe material preparation; actual model input fields retain the original implementation.

## Reproducibility and integrity
The actual commands from the workspace root were `.venv/Scripts/python.exe -B state_holdout_20261116/run.py` and `.venv/Scripts/python.exe -B state_holdout_20261116/summarize.py`. To repeat training, create a fresh sibling directory under the workspace root and copy only run.py and summarize.py into it, then execute those scripts using the same interpreter. Keep the original project and archived inputs in place. The runner refuses to replace an existing integrity manifest. Required dependencies are the original project's environment plus pandas, numpy, matplotlib and colour-science. Git state and SHA-256 inventories before and after training are preserved. integrity_result.json records original-project protection. All experimental files are outside the original project. Copyable manuscript suggestions and a reviewer response are provided as separate files. Manuscript edits have not been applied.
'''
(ROOT / 'REPORT.md').write_text(report, encoding='utf-8')
print(comp.to_string(index=False))
