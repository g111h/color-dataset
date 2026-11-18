"""Verify this fresh batch and generate replacement comparison artifacts."""
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('round_runner', ROOT / 'run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
d = runner.driver
np, pd, torch = d.np, d.pd, d.torch
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = {**d.NAMES, 'without_mesh': 'Without particle-size feature',
         'without_dilution': 'Without dilution feature', 'without_pigment_property': 'Without pigment-property feature'}
BASELINES = list(d.MODELS)
ABLATIONS = ['cspnet', 'without_mesh', 'without_dilution', 'without_pigment_property']


def group(a, b):
    minerals = sum(int(c.split('-')[0][1:]) <= 7 for c in [a, b])
    return {2: 'MM', 1: 'MN', 0: 'NN'}[minerals]


def aggregate(frame, by):
    rows = []
    for key, part in frame.groupby(by):
        labels = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for metric in d.METRICS:
            values = part[metric].to_numpy(float)
            sd = values.std(ddof=1)
            half = t.ppf(.975, len(values)-1)*sd/np.sqrt(len(values))
            rows.append({**labels, 'metric': metric, 'n_seeds': len(values), 'mean': values.mean(),
                         'sample_sd': sd, 'ci95_low': values.mean()-half, 'ci95_high': values.mean()+half})
    return pd.DataFrame(rows)


def readable_table(frame, variants):
    lines = ['| Model | Mean Delta E76 | Mean Delta E00 | Median Delta E76 | P95 Delta E76 |',
             '|---|---:|---:|---:|---:|']
    for variant in variants:
        rows = frame[frame.variant == variant].set_index('metric')
        cells = []
        for m in ['de76_mean', 'de00_mean', 'de76_median', 'de76_p95']:
            row = rows.loc[m]
            cells.append(f'{row["mean"]:.3f} +/- {row["sample_sd"]:.3f}' if row.n_seeds else f'{row["mean"]:.3f}')
        lines.append('| ' + NAMES[variant] + ' | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    source = pd.read_csv(ROOT / 'per_seed_metrics.csv')
    assert len(source) == 30 and not source.duplicated(['variant', 'training_seed']).any()
    assert set(source.variant) == set(BASELINES + ABLATIONS[1:])
    manifest = pd.read_csv(ROOT / 'comparison/split_manifest.csv')
    expected = manifest[manifest.split == 'test'].sample_id.tolist()
    verification, rows, grouped, historical = [], [], [], []
    for record in source.to_dict('records'):
        folder = ROOT / record['experiment_path']
        cp = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
        result = d.read_json(folder / 'original_function_result.json')
        options = d.read_json(folder / 'config.json')['train_options']
        best = d.check_selection(result, record['model'], options)
        assert cp['best_epoch'] == result['best_epoch']
        frame = pd.read_csv(folder / 'predictions_test.csv', float_precision='round_trip')
        assert frame.sample_id.tolist() == expected
        true = frame[['true_L', 'true_a', 'true_b']].to_numpy()
        pred = frame[['pred_L', 'pred_a', 'pred_b']].to_numpy()
        values, de76, de00 = d.numerical_metrics(pred, true)
        np.testing.assert_allclose(frame.de76, de76, atol=1e-10, rtol=0)
        np.testing.assert_allclose(frame.de00, de00, atol=1e-10, rtol=0)
        for metric, value in values.items():
            assert abs(value-record[metric]) < 1e-10
        assert set(frame.checkpoint_sha256) == {d.sha(folder / 'best.pt')}
        assert cp['data_sha256'] == d.DATA_SHA
        rows.append({'variant': record['variant'], 'training_seed': record['training_seed'], **values})
        frame['group'] = [group(a, b) for a, b in zip(frame.color_a, frame.color_b)]
        for label, part in frame.groupby('group'):
            summary, _, _ = d.numerical_metrics(part[['pred_L', 'pred_a', 'pred_b']].to_numpy(),
                                               part[['true_L', 'true_a', 'true_b']].to_numpy())
            grouped.append({'variant': record['variant'], 'training_seed': record['training_seed'],
                            'group': label, 'n_test': len(part), **summary})
        verification.append({'variant': record['variant'], 'seed': record['training_seed'],
                             'best_epoch': cp['best_epoch'], 'best_validation_de76': best,
                             'trained_epochs': len(result['history']), 'test_n': len(frame),
                             'selection_replay': True, 'metric_roundtrip': True, 'checkpoint_hash': True})
        if record['variant'] in BASELINES:
            old = pd.read_csv(runner.OLD / f'runs/{record["variant"]}/seed_{record["training_seed"]}/predictions_test.csv',
                              float_precision='round_trip').set_index('sample_id')
            difference = pred-old.loc[expected, ['pred_L', 'pred_a', 'pred_b']].to_numpy()
            historical.append({'variant': record['variant'], 'seed': record['training_seed'],
                               'max_abs_lab_difference': np.abs(difference).max(),
                               'mean_de76_difference': values['de76_mean']-np.linalg.norm(
                                   old.loc[expected, ['pred_L', 'pred_a', 'pred_b']].to_numpy()-true, axis=1).mean()})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ROOT / 'verified_per_seed_metrics.csv', index=False)
    summary = aggregate(metrics, ['variant'])
    deterministic = d.read_json(ROOT / 'deterministic_reference/metrics.json')
    summary = pd.concat([summary, pd.DataFrame([{'variant': 'cielab_arithmetic_mean', 'metric': metric,
        'n_seeds': 0, 'mean': deterministic[metric], 'sample_sd': np.nan,
        'ci95_low': np.nan, 'ci95_high': np.nan} for metric in d.METRICS])], ignore_index=True)
    summary.to_csv(ROOT / 'all_model_summary.csv', index=False)
    summary[summary.variant.isin(BASELINES + ['cielab_arithmetic_mean'])].to_csv(ROOT / 'baseline_comparison.csv', index=False)
    summary[summary.variant.isin(ABLATIONS)].to_csv(ROOT / 'ablation_comparison.csv', index=False)
    pd.DataFrame(grouped).to_csv(ROOT / 'per_seed_group_metrics.csv', index=False)
    aggregate(pd.DataFrame(grouped), ['variant', 'group']).to_csv(ROOT / 'group_summary.csv', index=False)
    pd.DataFrame(verification).to_csv(ROOT / 'independent_verification.csv', index=False)
    pd.DataFrame(historical).to_csv(ROOT / 'repeat_vs_previous_batch.csv', index=False)
    run_sequence = [{'variant': 'smoke_without_mesh', 'experiment_path': 'smoke/runs/cspnet/seed_42'}] + source.to_dict('records')
    run_index = -1
    corrected_events = []
    for line in (ROOT / 'progress.jsonl').read_text(encoding='utf-8').splitlines():
        entry = json.loads(line)
        if entry['event'] == 'training_started':
            run_index += 1
            run_info = run_sequence[run_index]
            epochs = len(d.read_json(ROOT / run_info['experiment_path'] / 'original_function_result.json')['history'])
            calls = iter([1] + list(range(25, epochs+3, 25)))
        if 0 <= run_index < len(run_sequence):
            entry['variant'] = run_sequence[run_index]['variant']
        if entry['event'] == 'validation_progress':
            call = next(calls)
            entry['evaluation_call'] = call
            entry['phase'] = 'training_validation' if call <= epochs else ('final_validation' if call == epochs+1 else 'final_test')
            entry['mean_de76'] = entry.pop('validation_mean_de76')
        corrected_events.append(entry)
    with (ROOT / 'progress_with_phases.jsonl').open('w', encoding='utf-8') as stream:
        for entry in corrected_events:
            stream.write(json.dumps(entry)+'\n')
    paired = []
    full = metrics[metrics.variant == 'cspnet'].set_index('training_seed')
    for variant in ABLATIONS[1:]:
        other = metrics[metrics.variant == variant].set_index('training_seed')
        for metric in d.METRICS:
            delta = other.loc[full.index, metric] - full[metric]
            paired.append({'variant': variant, 'metric': metric, 'mean_ablated_minus_full': delta.mean(),
                           'sample_sd_of_paired_differences': delta.std(ddof=1), 'n_seeds': 5,
                           'direction': 'positive is worse for error metrics; negative is worse for below-5 percentages'})
    pd.DataFrame(paired).to_csv(ROOT / 'paired_ablation_differences.csv', index=False)
    held_path = runner.WORK / 'experiments/holdout/state_holdout_20261116/table_A_comparison.csv'
    if held_path.exists():
        held = pd.read_csv(held_path)
        scoped = [{'evaluation': 'Fresh combination-level CSP-Net', 'mean_de76': summary[
                    (summary.variant == 'cspnet') & (summary.metric == 'de76_mean')]['mean'].iloc[0],
                   'sample_sd': summary[(summary.variant == 'cspnet') & (summary.metric == 'de76_mean')].sample_sd.iloc[0],
                   'n_runs': 5, 'test_n_mean': 134, 'uncertainty': 'training seeds, fixed split'}]
        for row in held[held.evaluation.isin(['State-held-out', 'Matched-size random control'])].to_dict('records'):
            scoped.append({'evaluation': row['evaluation'], 'mean_de76': row['mean_de76'],
                           'sample_sd': row['mean_de76_sd'], 'n_runs': row['runs'], 'test_n_mean': row['n'],
                           'uncertainty': 'partition and training seeds, overlapping tests'})
        pd.DataFrame(scoped).to_csv(ROOT / 'evaluation_scope_comparison.csv', index=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    for variants, title in [(BASELINES + ['cielab_arithmetic_mean'], 'baseline'), (ABLATIONS, 'ablation')]:
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
        data = summary[summary.metric == 'de76_mean'].set_index('variant').loc[variants]
        positions = np.arange(len(variants))
        ax.barh(positions, data['mean'], color='#397C8C')
        repeated = data.sample_sd.notna().to_numpy()
        ax.errorbar(data.loc[repeated, 'mean'], positions[repeated], xerr=data.loc[repeated, 'sample_sd'],
                    fmt='none', ecolor='black', capsize=3)
        ax.set_yticks(positions, [NAMES[v] for v in variants])
        ax.invert_yaxis()
        ax.set_xlabel(r'Mean $\Delta E_{ab}^{\ast}$ (error bars show SD across seeds)')
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(ROOT / f'{title}_comparison.{ext}', dpi=220)
        plt.close(fig)
    scatter = pd.read_csv(ROOT / 'comparison/runs/cspnet/seed_42/predictions_test.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, label in zip(axes, ['L', 'a', 'b']):
        x, y = scatter[f'true_{label}'], scatter[f'pred_{label}']
        ax.scatter(x, y, s=13, alpha=.65, color='#397C8C')
        limits = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(limits, limits, color='.4', linewidth=1)
        ax.set_xlabel(f'Measured {label}*')
        ax.set_ylabel(f'Predicted {label}*')
        ax.set_title(f'{label}*, seed 42')
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(ROOT / f'cspnet_seed42_scatter.{ext}', dpi=220)
    plt.close(fig)
    full_mean = summary[(summary.variant == 'cspnet') & (summary.metric == 'de76_mean')].iloc[0]
    report = '# Fresh fixed-split model comparison and ablation experiments\n\n'
    report += '## Protocol\n\nAll 30 formal runs were newly trained. Six configurations each use seeds 0, 1, 2, 3, 42 and fixed split seed 42. The shared partition is 628/134/134. A two-epoch smoke run is excluded from statistics. Each configuration is independently reseeded and initialized from scratch. The archived formal architecture and training functions are reused through an independent wrapper. Three ablations exactly reproduce the existing drop-mesh, drop-dilution, and drop-pigment-property definitions. Metadata fields are removed through the original feature encoder.\n\n'
    report += 'CPU training uses Python '+d.read_json(ROOT/'environment.json')['python']+', PyTorch '+d.read_json(ROOT/'environment.json')['torch']+', six threads, AdamW lr0.002/wd0.001, batch64, max300 epochs, dropout0.02, MSE, gradient clip5, ReduceLROnPlateau factor0.5/patience20, early stopping80, min_delta0.0001. Validation mean Delta E76 selects checkpoints. Test labels are excluded from fitting and selection. Input and output scalers are independently checked against training-only fits.\n\n'
    report += '## Baseline results\n\n'+readable_table(summary, BASELINES + ['cielab_arithmetic_mean'])+'\n\nCIELAB-mean is parameter-free and evaluated once. Its seed SD and seed-mean CI are not applicable.\n\n'
    report += '## Ablation results\n\n'+readable_table(summary, ABLATIONS)+'\n\n'
    report += 'All entries are mean +/- sample SD over five per-seed metric values. Tables include all nine metrics and approximate 95% Student t intervals of the seed mean (n=5, df=4). These intervals condition on a fixed partition and CPU runtime. Group summaries provide MM/MN/NN statistics. Paired ablation differences align seed labels. Five repeats of the earlier baseline batch are computational reproduction checks, and do not increase the number of distinct seed values beyond five.\n\n'
    report += '## Interpretation\n\n'
    for row in paired:
        if row['metric'] == 'de76_mean':
            report += f"Removing {row['variant'].replace('without_', '')} changes mean Delta E76 by {row['mean_ablated_minus_full']:+.4f} relative to the complete model. "
    report += '\n\nFeature-removal results describe these specific configurations. Dropping an input changes first-layer dimensions and the sequence of initialization draws, so paired seed labels do not establish an isolated causal effect of the metadata field. Full per-seed distributions and differences should guide claims about feature contribution. No superiority or significance claim is inferred solely from point estimates.\n\n'
    report += '## Historical results and integrity\n\nThe original 5.1993 checkpoint and all original experiments are protected by SHA-256 inventories and Git state comparison. The original weights reproduce 5.1993 on reevaluation. The discrepancy in retraining remains unresolved. This CPU batch supplies new results with explicit runtime records. Historical RTX3090/Python3.11.15 information was supplied by the user and was not independently inspected. The full-model comparison to the earlier CPU batch is in repeat_vs_previous_batch.csv. Integrity verification covers the original project, the archived project, and the completed state-holdout experiment.\n\n'
    report += '## Reproducibility\n\nActual commands from the workspace root are `.venv/Scripts/python.exe -B revision_round_20261116/run.py` followed by `.venv/Scripts/python.exe -B revision_round_20261116/summarize.py`. For a fresh rerun, copy only these two scripts to a new sibling directory under the workspace root. Keep the original and archived projects in place. The run refuses an existing initial integrity manifest. Source and input snapshots and hashes are stored in comparison/protocol.json. All run folders contain configurations, RNG states, weights, histories, validation/test predictions, and metrics.\n'
    (ROOT / 'REPORT.md').write_text(report, encoding='utf-8')
    # Supply a compact replacement table and copyable discussion grounded in the new runs.
    tex = '\\begin{table}[ht]\n\\centering\n\\caption{Fixed-partition predictive performance across five training seeds. Learned-model values are mean $\\pm$ sample standard deviation. CIELAB-mean is evaluated once.}\n\\begin{tabular}{lcc}\n\\hline\nModel & Mean $\\Delta E_{ab}^{\\ast}$ & Mean $\\Delta E_{00}$ \\\\\n\\hline\n'
    for variant in BASELINES + ABLATIONS[1:]:
        part = summary[summary.variant == variant].set_index('metric')
        values = [f"${part.loc[m,'mean']:.3f} \\pm {part.loc[m,'sample_sd']:.3f}$" for m in ['de76_mean','de00_mean']]
        tex += NAMES[variant]+' & '+' & '.join(values)+' \\\\\n'
    reference_rows = summary[summary.variant == 'cielab_arithmetic_mean'].set_index('metric')
    tex += 'CIELAB-mean & '+f"${reference_rows.loc['de76_mean','mean']:.3f}$ & ${reference_rows.loc['de00_mean','mean']:.3f}$"+' \\\\\n'
    tex += '\\hline\n\\end{tabular}\n\\end{table}\n'
    tex += '\nEach learned model was trained independently using seeds 0, 1, 2, 3, and 42 on the same 628/134/134 training/validation/test partition. Input and target scaling used training data. Checkpoints were selected by validation mean $\\Delta E_{ab}^{\\ast}$. All additional experiments used the recorded CPU environment.\n'
    (ROOT / 'manuscript_table.tex').write_text(tex, encoding='utf-8')
    d.write_json(ROOT / 'verification.json', {'completed_formal_trainings': 30, 'smoke_excluded': True,
        'all_metric_roundtrips_passed': True, 'all_selection_replays_passed': True,
        'same_test_ids': True, 'n_distinct_seeds_per_configuration': 5,
        'full_model_mean_de76': full_mean['mean'], 'full_model_sd_de76': full_mean['sample_sd']})
    print(readable_table(summary, BASELINES + ['cielab_arithmetic_mean']))
    print(readable_table(summary, ABLATIONS))
