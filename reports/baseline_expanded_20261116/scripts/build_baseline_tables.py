"""Recompute six-method tables from frozen predictions without training or plotting."""
from pathlib import Path
import ast
import hashlib
import json
import os
import platform
import runpy
import sys
import warnings

OUT = Path(__file__).resolve().parents[1]
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
os.environ['MPLCONFIGDIR'] = str(OUT / 'cache/matplotlib')
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
import colour
from colour.utilities import domain_range_scale
from protect import check, sha

FORMAL = WORK / 'experiments/formal/revision_round_20261116'
COMPARISON = FORMAL / 'comparison'
PHYSICAL = WORK / 'experiments/physical/physical_baseline_km_20261116'
RECONCILED = WORK / 'reports/reviewer02_reconciled_20261116'
SNAPSHOT = COMPARISON / 'source_snapshot/archive_project'
SEEDS = [0, 1, 2, 3, 42]
MODELS = {
    'cielab_arithmetic_mean': 'CIELAB mean',
    'optical_only_symmetric_mlp': 'Optical-only symmetric MLP',
    'non_symmetric_concat_mlp': 'Asymmetric-concatenation MLP',
    'simplified_km': 'Simplified single-constant K–M',
    'reflectance_mean': 'Reflectance mean',
    'cspnet': 'CSP-Net',
}
LEARNED = ['optical_only_symmetric_mlp', 'non_symmetric_concat_mlp', 'cspnet']
STATISTICS = ['mean', 'median', 'p95', 'lt5_percent']
METRICS = ['de76', 'de00']
TRUE = ['true_L', 'true_a', 'true_b']
PRED = ['pred_L', 'pred_a', 'pred_b']
SOURCES = set()
VALIDATIONS = []


def relative(path):
    return Path(path).relative_to(WORK).as_posix()


def source(path):
    path = Path(path)
    SOURCES.add(path)
    return path


def read_csv(path):
    return pd.read_csv(source(path), encoding='utf-8-sig', float_precision='round_trip')


def read_json(path):
    return json.loads(source(path).read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(OUT / path, index=False, encoding='utf-8-sig',
                            float_format='%.17g', na_rep='N/A')


def write_json(path, value):
    (OUT / path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def validate(name, actual, expected, tolerance=1e-9, file='', **context):
    error = float(np.max(np.abs(np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float))))
    passed = bool(np.isfinite(error) and error <= tolerance)
    VALIDATIONS.append({'check': name, 'max_abs_difference': error, 'tolerance': tolerance,
                        'passed': passed, 'source_file': file, **context})
    if not passed:
        raise AssertionError(VALIDATIONS[-1])


def markdown(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    return '\n'.join(lines + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def load_metrics_function():
    """Execute the exact audited metric function without the experiment driver."""
    path = source(COMPARISON / 'run_multiseed_driver.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'numerical_metrics')
    namespace = {'np': np, 'delta_E_CIE2000': colour.difference.delta_E_CIE2000,
                 'domain_range_scale': domain_range_scale}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['numerical_metrics']


def main():
    if (OUT / 'audit/integrity_before.json').exists():
        raise SystemExit('Historical report is protected. Rebuild with: python -B scripts/rebuild_report.py baseline --output reports/recomputed_baseline')
    for directory in ['tables/latex', 'audit']:
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    check()
    numerical_metrics = load_metrics_function()
    protocol = read_json(COMPARISON / 'protocol.json')
    data_path = COMPARISON / 'inputs/archived_training_table.csv'
    assert sha(source(data_path)) == protocol['data_sha256']
    frozen = read_csv(data_path)
    assert len(frozen) == 944 and frozen.Label.is_unique
    singles = frozen[~frozen.Label.str.contains('+', regex=False)].set_index('Label')
    mixtures = frozen[frozen.Label.str.contains('+', regex=False)].set_index('Label')
    assert len(singles) == 48 and len(mixtures) == 896
    split = read_csv(COMPARISON / 'split_manifest.csv')
    assert split.groupby('split').size().to_dict() == {'train': 628, 'val': 134, 'test': 134}
    assert split.sample_id.is_unique and set(split.sample_id) == set(mixtures.index)
    assert split.data_sha256.eq(protocol['data_sha256']).all()
    test = split[split.split == 'test'].sort_values('position')
    ids = test.sample_id.tolist()
    reference = read_csv(COMPARISON / 'runs/cspnet/seed_0/predictions_test.csv').set_index('sample_id').loc[ids]
    validate('frozen target float32 compatibility', reference[TRUE],
             mixtures.loc[ids, ['L', 'a', 'b']].to_numpy(np.float32), tolerance=0,
             file=relative(data_path))
    mapping = read_csv(PHYSICAL / 'audit/combination_mapping.csv').set_index('sample_id').loc[ids]
    assert np.array_equal(mapping.state_a, test.color_a) and np.array_equal(mapping.state_b, test.color_b)
    assert mapping.groupby('group').size().to_dict() == {'MM': 56, 'MN': 51, 'NN': 27}
    group_lookup = mapping.group.to_dict()

    # Establish the executed scope and latest reconciled source before integration.
    reviewed = [PHYSICAL / 'REPORT.md', PHYSICAL / 'README.md', PHYSICAL / 'src/km_baseline.py',
                WORK / 'experiments/physical/physical_layer_km_20261116/REPORT.md',
                WORK / 'experiments/physical/physical_layer_km_20261116/REVIEWER02_TECHNICAL_SUMMARY.md',
                RECONCILED / 'REPORT.md', RECONCILED / 'consistency_audit.md',
                FORMAL / 'comparison/SOURCE_AND_HISTORY_AUDIT.md']
    for path in reviewed:
        source(path).read_text(encoding='utf-8-sig')
    for path in sorted(RECONCILED.glob('*.tex')):
        source(path).read_text(encoding='utf-8-sig')
    formal_verification = read_json(FORMAL / 'verification.json')
    read_json(RECONCILED / 'verification.json')
    assert formal_verification['all_metric_roundtrips_passed'] and formal_verification['same_test_ids']

    sys.path.insert(0, str(SNAPSHOT / 'src'))
    module = runpy.run_path(str(source(SNAPSHOT / 'scripts/evaluate_baselines.py')))
    from color_mix.model import ResidualSymmetricMixNet
    from color_mix.features import PigmentFeatureEncoder, StandardScaler
    from color_mix.spectrum_lab import reflectance_to_lab
    for path in (SNAPSHOT / 'src/color_mix').glob('*.py'):
        source(path)
    formal_per_seed = read_csv(FORMAL / 'per_seed_metrics.csv')
    formal_per_seed = formal_per_seed[formal_per_seed.variant.isin(LEARNED)]
    reconciled_per_seed = read_csv(RECONCILED / 'baseline_per_seed.csv')
    formal_summary = read_csv(FORMAL / 'baseline_comparison.csv')
    reconciled_summary = read_csv(RECONCILED / 'baseline_summary.csv')
    physical_summary = read_csv(PHYSICAL / 'summaries/overall_metrics.csv')
    physical_group_summary = read_csv(PHYSICAL / 'summaries/group_metrics.csv')
    read_csv(PHYSICAL / 'summaries/comparison_with_official.csv')
    read_json(PHYSICAL / 'audit/data_audit.json')
    read_csv(PHYSICAL / 'audit/split_verification.csv')

    alignment = []
    per_run = []
    per_group_run = []
    sample_errors = []
    model_sources = {name: [] for name in MODELS}
    parameter_rows = []
    counts = {}
    canonical = {}
    original_precision = []

    def ingest(name, seed, path):
        frame = read_csv(path)
        assert len(frame) == 134 and frame.sample_id.is_unique
        assert set(frame.sample_id) == set(ids)
        same_order = frame.sample_id.tolist() == ids
        frame = frame.set_index('sample_id').loc[ids]
        context = {'model': MODELS[name], 'seed': seed, 'source_file': relative(path)}
        validate('target alignment', frame[TRUE], reference[TRUE], tolerance=0,
                 file=relative(path), model=MODELS[name], seed=seed)
        a, b = ('state_a', 'state_b') if 'state_a' in frame else ('color_a', 'color_b')
        assert np.array_equal(frame[a], test.color_a) and np.array_equal(frame[b], test.color_b)
        assert np.isfinite(frame[PRED].to_numpy(float)).all()
        if 'data_sha256' in frame:
            assert frame.data_sha256.eq(protocol['data_sha256']).all()
            assert frame.split.eq('test').all() and frame.split_seed.eq(42).all()
        if 'group' in frame:
            assert np.array_equal(frame.group, mapping.group)
        metrics, de76, de00 = numerical_metrics(frame[PRED], frame[TRUE])
        for metric, values in [('de76', de76), ('de00', de00)]:
            validate('saved sample error', frame[metric], values, file=relative(path),
                     model=MODELS[name], seed=seed, metric=metric)
        alignment.append({**context, 'n_test': len(frame), 'unique_ids': frame.index.nunique(),
                          'same_id_set': True, 'same_order': same_order, 'same_state_ids': True,
                          'max_target_difference': 0, 'finite_predictions': True})
        if name in canonical and name not in LEARNED:
            validate('deterministic predictions identical', frame[PRED], canonical[name][PRED],
                     tolerance=0, file=relative(path), model=MODELS[name], seed=seed)
            return frame, metrics
        canonical[name] = frame
        model_sources[name].append(relative(path))
        per_run.append({'model': MODELS[name], 'seed': seed, 'deterministic': name not in LEARNED,
                        'n_test': 134, 'source_file': relative(path), **metrics})
        for group in ['MM', 'MN', 'NN']:
            mask = mapping.group.eq(group).to_numpy()
            group_metrics, _, _ = numerical_metrics(frame[PRED].to_numpy()[mask], frame[TRUE].to_numpy()[mask])
            per_group_run.append({'model': MODELS[name], 'seed': seed, 'group': group,
                                  'n_test': int(mask.sum()), 'source_file': relative(path), **group_metrics})
        for i, sample_id in enumerate(ids):
            sample_errors.append({'model': MODELS[name], 'seed': seed, 'sample_id': sample_id,
                                  'group': group_lookup[sample_id],
                                  **frame.loc[sample_id, TRUE + PRED].to_dict(),
                                  'de76': float(de76[i]), 'de00': float(de00[i]),
                                  'source_file': relative(path)})
        return frame, metrics

    for name in LEARNED:
        model_counts = []
        for seed in SEEDS:
            folder = COMPARISON / 'runs' / name / f'seed_{seed}'
            config = read_json(folder / 'config.json')
            assert config['training_seed'] == seed and config['split_seed'] == 42
            assert config['data_sha256'] == protocol['data_sha256']
            checkpoint_path = source(folder / 'best.pt')
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            assert checkpoint['training_seed'] == seed and checkpoint['data_sha256'] == protocol['data_sha256']
            assert checkpoint['split_sizes'] == {'train': 628, 'val': 134, 'test': 134}
            assert 'validation' in checkpoint['selection_metric'].lower()
            cls = ResidualSymmetricMixNet if name == 'cspnet' else module[
                'OpticalOnlySymmetricMLP' if name == 'optical_only_symmetric_mlp' else 'NonSymmetricConcatMLP']
            model = cls(**checkpoint['model_kwargs'])
            model.load_state_dict(checkpoint['model_state'], strict=True)
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            model_counts.append(count)
            recorded = formal_per_seed[(formal_per_seed.model == name) & (formal_per_seed.training_seed == seed)].iloc[0]
            assert count == recorded.parameters
            assert sha(checkpoint_path) == recorded.checkpoint_sha256
            frame, values = ingest(name, seed, folder / 'predictions_test.csv')
            assert frame.training_seed.eq(seed).all()
            assert frame.checkpoint_sha256.eq(sha(checkpoint_path)).all()
            peer = reconciled_per_seed[(reconciled_per_seed.model == name) & (reconciled_per_seed.seed == seed)].iloc[0]
            for metric, value in values.items():
                validate('formal per-seed metric', value, recorded[metric], file=relative(FORMAL / 'per_seed_metrics.csv'),
                         model=MODELS[name], seed=seed, metric=metric)
                validate('reconciled per-seed metric', value, peer[metric], file=relative(RECONCILED / 'baseline_per_seed.csv'),
                         model=MODELS[name], seed=seed, metric=metric)
            native_path = folder / ('metrics.json' if name == 'cspnet' else 'original_function_result.json')
            native = read_json(native_path)['test']
            native_target = frame[TRUE].to_numpy(np.float32)
            if name == 'cspnet':
                scaler = StandardScaler.from_dict(checkpoint['target_scaler'])
                native_target = scaler.inverse_transform(scaler.transform(native_target))
            reproduced_native = module['aggregate_metrics'](
                np.ascontiguousarray(frame[PRED].to_numpy(np.float32)), np.ascontiguousarray(native_target))
            for old_key, new_key in [('mae_Lab', 'mae_Lab'), ('delta_e76_mean', 'de76_mean'),
                                     ('delta_e76_median', 'de76_median'), ('delta_e76_p95', 'de76_p95')]:
                validate('original trainer precision reproduced', reproduced_native[old_key], native[old_key],
                         tolerance=0, file=relative(native_path), model=MODELS[name], seed=seed, metric=new_key)
                original_precision.append({'model': MODELS[name], 'seed': seed, 'metric': new_key,
                                           'original_float32': native[old_key], 'recomputed_float64': values[new_key],
                                           'difference': float(values[new_key] - native[old_key]),
                                           'reproduced_original': reproduced_native[old_key],
                                           'max_target_decode_difference': float(np.max(np.abs(native_target - frame[TRUE].to_numpy())))})
            parameter_rows.append({'model': MODELS[name], 'seed': seed, 'trainable_parameters': count,
                                   'model_kwargs': json.dumps(checkpoint['model_kwargs']),
                                   'checkpoint_file': relative(checkpoint_path), 'checkpoint_sha256': sha(checkpoint_path),
                                   'selection_metric': checkpoint['selection_metric'],
                                   'feature_names': json.dumps(checkpoint['encoder']['feature_names']),
                                   'spectrum_min_nm': 340, 'spectrum_max_nm': 780, 'spectrum_step_nm': 5})
        assert len(set(model_counts)) == 1
        counts[name] = model_counts[0]

    ingest('cielab_arithmetic_mean', 'N/A', FORMAL / 'deterministic_reference/predictions_test.csv')
    lab_lookup = PigmentFeatureEncoder.from_dict(checkpoint['encoder']).lab_by_code
    lab_means = np.stack([(lab_lookup[a] + lab_lookup[b]) * 0.5
                         for a, b in zip(test.color_a, test.color_b)])
    validate('CIELAB arithmetic rule', lab_means, canonical['cielab_arithmetic_mean'][PRED], tolerance=0,
             file=relative(FORMAL / 'deterministic_reference/predictions_test.csv'))
    for name, filename in [('simplified_km', 'predictions.csv'), ('reflectance_mean', 'reflectance_mean_predictions.csv')]:
        for seed in SEEDS:
            ingest(name, seed, PHYSICAL / 'runs' / f'seed_{seed}' / filename)
        # Seed denotes a duplicate stored evaluation only. Retain one deterministic evaluation.
        per_run[-1]['seed'] = 'N/A'
        for row in per_group_run[-3:]:
            row['seed'] = 'N/A'
        for row in sample_errors[-134:]:
            row['seed'] = 'N/A'

    # Verify the saved spectra against the same frozen single-state inputs for both rules.
    wavelengths = np.arange(360, 781)
    raw_cols = [f'{w}nm_reflectance' for w in wavelengths]
    baseline_cols = [f'{w}nm_baseline' for w in wavelengths]
    spectra = singles[raw_cols].to_numpy(float) / singles[baseline_cols].to_numpy(float)
    assert np.isfinite(spectra).all() and ((spectra >= 0) & (spectra <= 1)).all()
    spectral_lookup = dict(zip(singles.index, spectra))
    # Reuse original transform functions by extracting their definitions without import-time cache changes.
    km_path = source(PHYSICAL / 'src/km_baseline.py')
    nodes = ast.parse(km_path.read_text(encoding='utf-8')).body
    selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in
                {'validate_reflectance', 'km_transform', 'km_inverse', 'mix_km', 'mix_reflectance_mean'}]
    km_namespace = {'np': np, 'EPSILON': 1e-8}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(km_path), 'exec'), km_namespace)
    spectral_checks = []
    colour_warnings = []
    for name, function, filename in [('simplified_km', 'mix_km', 'simplified_km_predicted_spectra.npz'),
                                     ('reflectance_mean', 'mix_reflectance_mean', 'reflectance_mean_predicted_spectra.npz')]:
        with np.load(source(PHYSICAL / 'audit' / filename)) as stored:
            assert stored['sample_ids'].tolist() == ids and np.array_equal(stored['wavelengths'], wavelengths)
            computed = np.stack([km_namespace[function](spectral_lookup[a], spectral_lookup[b])
                                 for a, b in zip(test.color_a, test.color_b)])
            validate('frozen input spectral rule', computed, stored['reflectance'], tolerance=1e-14,
                     file=relative(PHYSICAL / 'audit' / filename), model=MODELS[name])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with domain_range_scale('reference'):
                labs = np.stack([reflectance_to_lab(wavelengths, r, illuminant='D65',
                                  observer='CIE 1931 2 Degree Standard Observer', smooth=False) for r in computed])
            colour_warnings.extend(sorted({str(w.message) for w in caught}))
        validate('spectral conversion matches saved Lab', labs, canonical[name][PRED], tolerance=1e-9,
                 file=relative(km_path), model=MODELS[name])
        spectral_checks.append({'model': MODELS[name], 'n_test': 134, 'same_input_states': True,
                                'input_data_sha256': sha(data_path), 'min_nm': 360, 'max_nm': 780,
                                'step_nm': 1, 'n_channels': 421,
                                'max_saved_lab_difference': float(np.max(np.abs(labs - canonical[name][PRED].to_numpy())))})

    run_frame = pd.DataFrame(per_run)
    group_frame = pd.DataFrame(per_group_run)
    assert len(run_frame) == 18 and len(group_frame) == 54
    long_rows = []
    group_rows = []
    for name, display in MODELS.items():
        deterministic = name not in LEARNED
        rows = run_frame[run_frame.model == display]
        for metric in METRICS:
            for statistic in STATISTICS:
                key = f'{metric}_{statistic}'
                values = rows[key].to_numpy(float)
                mean = float(values.mean())
                sd = float(values.std(ddof=1)) if not deterministic else None
                long_rows.append({'model': display, 'metric': 'ΔE*ab' if metric == 'de76' else 'ΔE00',
                                  'statistic': statistic, 'mean': mean, 'sd': sd,
                                  'n_seeds': 5 if not deterministic else 0, 'n_test': 134,
                                  'deterministic': deterministic,
                                  'source_file': '|'.join(model_sources[name])})
                if name in LEARNED or name == 'cielab_arithmetic_mean':
                    formal_row = formal_summary[(formal_summary.variant == name) & (formal_summary.metric == key)].iloc[0]
                    validate('formal summary mean', mean, formal_row['mean'], metric=key, model=display,
                             file=relative(FORMAL / 'baseline_comparison.csv'))
                    if not deterministic:
                        peer = reconciled_summary[(reconciled_summary.model == name) & (reconciled_summary.metric == key)].iloc[0]
                        validate('reconciled summary mean', mean, peer['mean'], metric=key, model=display,
                                 file=relative(RECONCILED / 'baseline_summary.csv'))
                        validate('formal summary sample SD', sd, formal_row.sample_sd, metric=key, model=display,
                                 file=relative(FORMAL / 'baseline_comparison.csv'))
                        validate('reconciled summary sample SD', sd, peer.sample_sd, metric=key, model=display,
                                 file=relative(RECONCILED / 'baseline_summary.csv'))
                if name in ['simplified_km', 'reflectance_mean']:
                    old = physical_summary[(physical_summary.model == name) & (physical_summary.metric == key)].iloc[0]
                    validate('physical summary mean', mean, old['mean'], metric=key, model=display,
                             file=relative(PHYSICAL / 'summaries/overall_metrics.csv'))
        for group in ['MM', 'MN', 'NN']:
            subset = group_frame[(group_frame.model == display) & (group_frame.group == group)]
            row = {'model': display, 'group': group, 'n_test': int(subset.n_test.iloc[0]),
                   'n_seeds': 0 if deterministic else 5, 'deterministic': deterministic}
            for metric in METRICS:
                for statistic in STATISTICS:
                    key = f'{metric}_{statistic}'
                    row[key] = float(subset[key].mean())
                    row[key + '_sd'] = None if deterministic else float(subset[key].std(ddof=1))
                    if name != 'cielab_arithmetic_mean':
                        old = physical_group_summary[(physical_group_summary.model == name) &
                                                     (physical_group_summary.group == group) &
                                                     (physical_group_summary.metric == key)]
                        assert len(old) == 1
                        validate('physical group summary', row[key], old.iloc[0]['mean'], metric=key,
                                 model=display, group=group, file=relative(PHYSICAL / 'summaries/group_metrics.csv'))
            group_rows.append(row)

    long_frame = pd.DataFrame(long_rows)
    tables = {}
    for metric, filename in [('ΔE*ab', 'cie1976'), ('ΔE00', 'ciede2000')]:
        output = []
        for name, display in MODELS.items():
            subset = long_frame[(long_frame.model == display) & (long_frame.metric == metric)].set_index('statistic')
            row = {'Model': display}
            for statistic, label in zip(STATISTICS, ['Mean', 'Median', 'P95', '<5 (%)']):
                row[label] = float(subset.loc[statistic, 'mean'])
                row[label + ' SD'] = None if name not in LEARNED else float(subset.loc[statistic, 'sd'])
            row.update(n_seeds=0 if name not in LEARNED else 5, n_test=134, deterministic=name not in LEARNED)
            output.append(row)
        write_csv(f'tables/baseline_comparison_{filename}.csv', output)
        tables[metric] = output

    network_input = 'CIELAB, mesh, dilution, pigment property, 12 pigment-class indicators, reflectance 340–780 nm at 5 nm (107 features per state)'
    configurations = [
        [MODELS['cielab_arithmetic_mean'], 'Measured single-state CIELAB', 'Arithmetic mean of the two CIELAB vectors', 0],
        [MODELS['optical_only_symmetric_mlp'], 'CIELAB and reflectance 340–780 nm at 5 nm (92 features per state)',
         'Shared MLP encoder, symmetric mean/absolute-difference/product fusion, CIELAB head', counts['optical_only_symmetric_mlp']],
        [MODELS['non_symmetric_concat_mlp'], network_input, 'Ordered A/B concatenation (214 inputs), MLP CIELAB prediction', counts['non_symmetric_concat_mlp']],
        [MODELS['simplified_km'], 'Measured single-state reflectance 360–780 nm at 1 nm (421 channels)',
         'Fixed equal-weight K–M transform averaging, inverse transform, D65/2° CIELAB conversion', 0],
        [MODELS['reflectance_mean'], 'Measured single-state reflectance 360–780 nm at 1 nm (421 channels)',
         'Direct equal-weight reflectance averaging, D65/2° CIELAB conversion', 0],
        [MODELS['cspnet'], network_input,
         'Shared residual encoder, symmetric mean/absolute-difference/product fusion, split CIELAB heads', counts['cspnet']],
    ]
    headers = ['Model', 'Input', 'Prediction strategy', 'Trainable parameters']
    write_csv('tables/baseline_configuration.csv', pd.DataFrame(configurations, columns=headers))
    write_csv('tables/baseline_comparison_all_metrics.csv', long_rows)
    write_csv('tables/baseline_group_comparison.csv', group_rows)
    write_csv('tables/baseline_per_seed_metrics.csv', per_run)
    write_csv('tables/baseline_group_per_seed_metrics.csv', per_group_run)
    write_csv('audit/reevaluated_sample_errors.csv', sample_errors)
    write_csv('audit/split_alignment.csv', alignment)
    write_csv('audit/model_parameter_audit.csv', parameter_rows)
    write_csv('audit/spectral_input_validation.csv', spectral_checks)
    write_csv('audit/original_precision_comparison.csv', original_precision)

    def readable(rows):
        result = []
        for row in rows:
            values = [row['Model']]
            for key in ['Mean', 'Median', 'P95', '<5 (%)']:
                value = f'{row[key]:.2f}'
                if row[key + ' SD'] is not None:
                    value += f' ± {row[key + " SD"]:.2f}'
                values.append(value)
            result.append(values)
        return result

    note = ('Learning-based methods report the arithmetic mean ± sample SD (ddof=1) of the five per-seed statistics '
            'on one fixed 134-sample test set. Deterministic methods are evaluated once and training-seed SD is N/A. '
            'P95 uses linear interpolation. Threshold percentages use strictly <5. Percentage SD is in percentage points.')
    config_md = '# Baseline configuration\n\n' + markdown(headers, configurations)
    config_md += '\n\nParameter counts were verified by reconstructing the saved architectures, loading each of the 15 checkpoints strictly, '
    config_md += 'and counting requires_grad parameters. Spectral channel counts describe inputs.\n'
    (OUT / 'tables/baseline_configuration.md').write_text(config_md, encoding='utf-8')
    performance_md = '# Prediction performance\n\n'
    for metric in ['ΔE*ab', 'ΔE00']:
        performance_md += f'## {metric}\n\n' + markdown(['Model', 'Mean', 'Median', 'P95', '<5 (%)'], readable(tables[metric])) + '\n\n'
    performance_md += note + '\n'
    (OUT / 'tables/baseline_comparison.md').write_text(performance_md, encoding='utf-8')

    def tex_escape(value):
        return str(value).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('–', '--').replace('°', r'$^{\circ}$')

    config_tex = [r'\begin{table}[ht]', r'\centering', r'\caption{Baseline and CSP-Net configurations.}',
                  r'\label{tab:expanded-baseline-configuration}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
                  r'\begin{tabular}{@{}p{0.20\linewidth}p{0.28\linewidth}p{0.34\linewidth}r@{}}', r'\hline',
                  r'Model & Input & Prediction strategy & Parameters \\', r'\hline']
    config_tex.extend(' & '.join(tex_escape(v) for v in row) + r' \\' for row in configurations)
    config_tex += [r'\hline', r'\end{tabular}', r'\par\smallskip',
                   r'\begin{minipage}{\linewidth}\footnotesize Counts indicate trainable parameters. Input dimensions are per state unless indicated.\end{minipage}',
                   r'\end{table}']
    (OUT / 'tables/latex/baseline_configuration.tex').write_text('\n'.join(config_tex) + '\n', encoding='utf-8')
    latex_parts = []
    for metric, key, symbol in [('ΔE*ab', 'cie1976', r'\Delta E_{ab}^{*}'), ('ΔE00', 'ciede2000', r'\Delta E_{00}')]:
        lines = [r'\begin{table}[ht]', r'\centering', f'\\caption{{Prediction performance measured by ${symbol}$.}}',
                 f'\\label{{tab:expanded-baseline-{key}}}', r'\small', r'\begin{tabular}{lrrrr}', r'\hline',
                 r'Model & Mean & Median & P95 & $<5$ (\%) \\', r'\hline']
        for row in readable(tables[metric]):
            lines.append(tex_escape(row[0]) + ' & ' + ' & '.join('$' + v.replace(' ± ', r' \pm ') + '$' for v in row[1:]) + r' \\')
        lines += [r'\hline', r'\end{tabular}', r'\par\smallskip',
                  r'\begin{minipage}{\linewidth}\footnotesize ' + tex_escape(note.replace('±', r'$\pm$')) + r'\end{minipage}', r'\end{table}']
        text = '\n'.join(lines) + '\n'
        (OUT / f'tables/latex/baseline_comparison_{key}.tex').write_text(text, encoding='utf-8')
        latex_parts.append(text)
    (OUT / 'tables/latex/baseline_comparison.tex').write_text('\n'.join(latex_parts), encoding='utf-8')

    # Precision-aware verification of the user-supplied three-decimal checkpoints.
    expected = {'cspnet': (5.643, 4.158), 'optical_only_symmetric_mlp': (6.671, 4.790),
                'non_symmetric_concat_mlp': (5.921, 4.320), 'cielab_arithmetic_mean': (13.631, 10.071),
                'simplified_km': (14.907, 11.265), 'reflectance_mean': (16.258, 11.491)}
    for name, pair in expected.items():
        for metric, value in zip(['ΔE*ab', 'ΔE00'], pair):
            actual = long_frame[(long_frame.model == MODELS[name]) & (long_frame.metric == metric) &
                                (long_frame.statistic == 'mean')]['mean'].iloc[0]
            validate('user rounded reference', actual, value, tolerance=0.00050000001, model=MODELS[name], metric=metric)
    write_csv('audit/metrics_validation.csv', VALIDATIONS)
    write_csv('audit/source_manifest.csv', [{'source_file': relative(p), 'sha256': sha(p), 'bytes': p.stat().st_size}
                                            for p in sorted(SOURCES)])
    write_json('audit/environment.json', {'python': platform.python_version(), 'executable': sys.executable,
               'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__, 'colour': colour.__version__,
               'new_training_runs': 0, 'plot_generation_calls': 0,
               'colour_conversion_warnings': sorted(set(colour_warnings))})
    check()
    integrity = json.loads((OUT / 'audit/integrity_result.json').read_text(encoding='utf-8'))
    max_precision = max(abs(r['difference']) for r in original_precision)
    english = ('On the same frozen 134-combination test set, CSP-Net achieved mean CIE 1976 and CIEDE2000 errors '
               'of 5.643 ± 0.091 and 4.158 ± 0.106, respectively, across five training seeds. '
               'The corresponding deterministic errors were 13.631 and 10.071 for CIELAB mean, '
               '14.907 and 11.265 for the simplified single-constant K–M approximation, and 16.258 and 11.491 '
               'for reflectance mean. All statistics were recomputed from saved predicted and target CIELAB values. '
               'Seed SD quantifies training variability conditional on the fixed partition. The K–M approximation '
               'uses measured reflectance proxies and fixed equal weights, with material calibration and finite-layer effects '
               'remaining limitations of its physical interpretation.')
    report = '# 六种方法正式评估整合报告\n\n'
    report += '## 数据来源与核验\n\n'
    report += f'采用 comparison 冻结数据，SHA-256 为 `{protocol["data_sha256"]}`。944 行含 48 个单状态与 896 个组合。'
    report += '正式划分为 628/134/134，训练种子为 0、1、2、3、42。六种方法均与正式 134 个测试 ID、输入状态及保存的 float32 目标 Lab 逐值一致。'
    report += f'共核对 {len(alignment)} 份预测文件，含 15 份学习型模型、1 份 CIELAB mean 和两种光谱规则各 5 份重复记录。\n\n'
    report += '正式逐样本来源为 revision_round_20261116/comparison/runs、revision_round_20261116/deterministic_reference 和 physical_baseline_km_20261116/runs。'
    report += 'reports/reviewer02_reconciled_20261116/baseline_per_seed.csv 与 baseline_summary.csv 覆盖三个学习型方法，数值与正式记录一致。CIELAB mean 的正式结果保存在 revision_round_20261116/deterministic_reference。现有独立表格还涉及状态留出分析。此次新增目录提供完整六方法版本。\n\n'
    report += '两种光谱规则的输入均从同一冻结单状态记录读取原始读数及配对 baseline，按读数/baseline 得到小数反射率。'
    report += '按原函数重算 360–780 nm、1 nm 光谱后与保存 NPZ 核对，再用原 D65/1931 2°转换器复算 Lab，与保存预测一致。输入波段有效值范围内无需裁剪。\n\n'
    report += '## 配置与参数量\n\n' + config_md.split('\n\n', 1)[1] + '\n'
    report += '参数量由 15 个 checkpoint 对应实际模型的 requires_grad 参数逐项计数，严格加载权重并核对正式记录。'
    report += 'Optical-only 模型每状态有 92 个特征，完整特征模型每状态有 107 个特征，其中网络光谱为 89 个通道。\n\n'
    report += '## 统计口径\n\n'
    report += '每个学习型模型分别对五种子的 134 个预测计算 Mean、Median、P95 和严格小于 5 的百分比，再计算各统计量的种子算术均值及样本标准差（ddof=1）。'
    report += '确定性方法验证重复记录一致后保留单次指标，n_seeds=0，SD=N/A；五份保存记录对应一个独特测试集。'
    report += 'P95 沿用 NumPy linear 分位数。百分比标准差单位为百分点。MAE_Lab 保留在逐种子辅助表。\n\n'
    report += performance_md.split('\n\n', 1)[1] + '\n'
    report += '## 分组结果\n\n'
    group_display = []
    for row in group_rows:
        if row['model'] in [MODELS['simplified_km'], MODELS['reflectance_mean']]:
            group_display.append([row['model'], row['group'], row['n_test'], f'{row["de76_mean"]:.3f}', f'{row["de00_mean"]:.3f}'])
    report += markdown(['Model', 'Group', 'N', 'Mean ΔE*ab', 'Mean ΔE00'], group_display) + '\n\n'
    report += '六种方法的全部分组统计及对应种子 SD 保存在 baseline_group_comparison.csv，另保留逐种子分组表。K–M 的 MM/MN/NN 数量及均值与第一阶段记录一致。\n\n'
    report += '## 数值一致性与模型适用性\n\n'
    report += f'全部 {len(VALIDATIONS)} 项数值检查通过。主表所有指标均从保存的预测和目标 Lab 复算，复用正式 driver 的 numerical_metrics 函数。'
    report += 'CIEDE2000 采用 Colour 0.4.6 默认参考尺度、textiles=False。正式及最新审稿核验汇总均只作为交叉核对来源。'
    report += '配置、参数量、划分和 checkpoint 选择规则来自已核验的正式配置与实际权重。\n\n'
    report += f'各 run 的原训练器 metrics.json 或 original_function_result.json 使用 float32 汇总，与此次 float64 逐样本复算之间的最大绝对差为 {max_precision:.12g}。'
    report += 'CSP-Net 原训练器还将标准化目标逆变换后用于计算误差，存在 float32 往返舍入。按原精度和目标解码路径重算，60 项原训练器统计均逐值复现。'
    report += '差异记录在 original_precision_comparison.csv；正式 per_seed_metrics.csv 使用保存原始目标和 float64 指标，与当前复算一致。'
    report += '用户提供的三位小数核对表全部匹配，未发现测试版本或标签差异。第一阶段确定性方法的重复评估 SD=0 已按本次要求显示为 N/A。\n\n'
    report += 'Simplified single-constant K–M 使用实测单状态反射率作为无限厚度代理，固定等权 K–M 变换对应等有效散射贡献的近似，缺少独立材料标定。'
    report += 'Reflectance mean 直接平均反射率后进行色度积分。两者可在当前记录上确定性计算，参数需求与统计性质已单独注明。'
    report += '第二阶段情况 C 的独立 K/S、厚度、匹配基底与真实层序约束仍不充分，完整有限厚度或分层模型的真实样本精度尚待标定后验证。\n\n'
    report += '## 输出与文件保护\n\n'
    report += 'tables 包含配置、两种色差性能、统一长格式、逐种子、分组及逐种子分组 CSV，并提供两位小数 Markdown 和独立 LaTeX 片段。'
    report += 'audit 包含来源哈希、26 份记录对齐、逐样本误差、参数计数、光谱核对及汇总一致性证据。README 提供复算命令。\n\n'
    report += f'最终 SHA-256 校验通过，{integrity["protected_file_count"]} 个受保护既有文件保持一致，既有目录新增文件数为 0。'
    report += '保护范围为既有项目文件，排除隐藏环境目录、cache、__pycache__ 和 node_modules；保护清单及结果保存在 audit。'
    report += '本次执行为已有记录重算与表格输出，训练次数为 0，绘图调用次数为 0。\n\n'
    report += '## Technical implications for Reviewer 02\n\n' + english + '\n'
    (OUT / 'REPORT.md').write_text(report, encoding='utf-8')
    (OUT / 'README.md').write_text(
        '# Expanded baseline evaluation\n\n'
        'Run from the workspace root with the existing scientific Python environment.\n\n'
        '```powershell\n.venv/Scripts/python.exe -B baseline_expanded_20261116/scripts/build_baseline_tables.py\n```\n\n'
        'The builder reads frozen predictions and trusted local checkpoints, reconstructs architectures to count trainable parameters, '
        'recomputes errors and spectral-rule checks, and writes only inside this directory. '
        'The first run records a protection manifest. Subsequent runs verify that same manifest. '
        'CSV files use UTF-8 BOM and 17 significant digits. N/A denotes inapplicable training-seed SD. '
        'n_seeds=0 identifies deterministic methods, with one evaluation of 134 unique test cases. '
        'Displayed values use two decimals. SD is calculated across per-seed statistics.\n\n'
        'tables/baseline_configuration.csv contains the six model definitions. '
        'baseline_comparison_cie1976.csv and baseline_comparison_ciede2000.csv contain four statistics and four corresponding SDs. '
        'baseline_comparison_all_metrics.csv contains 48 rows with units and source paths. '
        'baseline_per_seed_metrics.csv contains 15 learned runs and three deterministic evaluations. '
        'baseline_group_comparison.csv covers all six models in MM/MN/NN. '
        'Markdown and independent LaTeX tables are provided for display. audit/ retains alignment, provenance, '
        'checkpoint parameter counts, precision differences, numerical checks and integrity evidence. '
        'REPORT.md contains the results and English technical summary.\n', encoding='utf-8')
    write_json('audit/completion.json', {'all_checks_passed': True, 'n_models': 6, 'n_unique_test': 134,
               'n_prediction_files_checked': len(alignment), 'n_learning_runs': 15, 'n_deterministic_evaluations': 3,
               'n_long_format_rows': len(long_rows), 'n_group_rows': len(group_rows),
               'n_numeric_checks': len(VALIDATIONS), 'protected_files': integrity['protected_file_count']})
    print(json.dumps({'completed': True, 'parameters': counts, 'checks': len(VALIDATIONS),
                      'output': str(OUT)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
