"""Simulated spectral perturbations and retraining through the archived trainer."""
import argparse
import ast
import contextlib
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
FORMAL = WORK / 'experiments/formal/revision_round_20261116'
SNAPSHOT = FORMAL / 'comparison/source_snapshot/archive_project/src'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'cache/matplotlib')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(SNAPSHOT))

import colour
import numpy as np
import pandas as pd
import torch
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale
from color_mix import train as trainer
from color_mix.features import PigmentFeatureEncoder, StandardScaler
from color_mix.model import ResidualSymmetricMixNet
from color_mix.spectrum_lab import reflectance_to_lab, xyz_basis_matrix
from protect import protect, sha

LEVELS = [0, 1, 3, 5]
SEEDS = [0, 1, 2, 3, 42]
MC_REPLICATES = 100
MASTER_SEED = 20261117
WAVELENGTHS = np.arange(360, 781, dtype=float)
AXES = ['L', 'a', 'b']
PRED = ['pred_' + a for a in AXES]
TRUE = ['true_' + a for a in AXES]
METRIC_NAMES = ['mae_Lab', 'de76_mean', 'de76_median', 'de76_p95', 'de76_lt5_percent',
                'de00_mean', 'de00_median', 'de00_p95', 'de00_lt5_percent']
SOURCE_CSV = FORMAL / 'comparison/inputs/archived_training_table.csv'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    return pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip')


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def write_csv(path, values):
    pd.DataFrame(values).to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g', na_rep='N/A')


def event(kind, **values):
    row = {'event': kind, 'unix_time': time.time(), **values}
    with (ROOT / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row) + '\n')
    write_json(ROOT / 'progress.json', row)
    if kind != 'validation_evaluation':
        print(json.dumps(row), flush=True)


def original_functions():
    path = FORMAL / 'comparison/run_multiseed_driver.py'
    nodes = [n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef)
             and n.name in {'infer', 'numerical_metrics', 'check_selection'}]
    namespace = {'torch': torch, 'np': np, 'delta_E_CIE2000': delta_E_CIE2000,
                 'domain_range_scale': domain_range_scale}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


ORIGINAL = original_functions()


def perturb(reflectance, epsilon):
    reflectance = np.asarray(reflectance, float)
    epsilon = np.asarray(epsilon, float)
    assert reflectance.ndim == 2 and epsilon.shape == (reflectance.shape[0],)
    assert np.isfinite(reflectance).all() and ((reflectance >= 0) & (reflectance <= 1)).all()
    return np.clip(reflectance * (1 + epsilon[:, None]), 0, 1)


def coefficients(percent, n, scenario, index):
    sequence = np.random.SeedSequence([MASTER_SEED, scenario, percent, index])
    return np.random.default_rng(sequence).uniform(-percent/100, percent/100, n)


def convert_batch(reflectance, basis):
    """Use the project's XYZ basis and the identical D65 XYZ-to-Lab conversion."""
    with domain_range_scale('reference'):
        xyz = np.asarray(reflectance, float) @ basis
        whitepoint = colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
        return np.asarray(colour.XYZ_to_Lab(xyz/100, illuminant=whitepoint), float)


def injected_splits(splits, target_by_id):
    train, val, test, tables = splits
    noisy_train = [replace(r, target_lab=np.asarray(target_by_id[r.label], np.float32)) for r in train]
    return noisy_train, val, test, tables


def base_args(seed=0):
    values = read_json(FORMAL / f'comparison/runs/cspnet/seed_{seed}/resolved_training_args.json')
    # Saved configurations are provenance, not portable absolute input paths.
    values.update(seed=seed, split_seed=42, device='cpu',
                  lab_csv=str(SOURCE_CSV), train_csv=str(SOURCE_CSV),
                  rules_csv=str(FORMAL / 'comparison/inputs/rules_0.csv'),
                  extra_rules_csv=[str(FORMAL / 'comparison/inputs/rules_1.csv')])
    return argparse.Namespace(**values)


def get_splits():
    splits = trainer._load_record_splits(base_args())
    manifest = read_csv(FORMAL / 'comparison/split_manifest.csv')
    for name, records in zip(['train', 'val', 'test'], splits[:3]):
        ids = manifest[manifest.split == name].sort_values('position').sample_id.tolist()
        assert [r.label for r in records] == ids
    assert [len(r) for r in splits[:3]] == [628, 134, 134]
    return splits


def configure():
    for folder in ['audit', 'inputs', 'runs', 'figures', 'tests']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    sources = [SOURCE_CSV, FORMAL / 'comparison/split_manifest.csv', FORMAL / 'comparison/protocol.json',
               FORMAL / 'comparison/run_multiseed_driver.py']
    sources += list((SNAPSHOT / 'color_mix').glob('*.py'))
    for seed in SEEDS:
        sources += [FORMAL / f'comparison/runs/cspnet/seed_{seed}' / name for name in
                    ['best.pt', 'predictions_test.csv', 'resolved_training_args.json']]
    config = {'experiment': 'sample-wise multiplicative reflectance perturbation',
              'levels_percent': LEVELS, 'training_seeds': SEEDS, 'mc_replicates': MC_REPLICATES,
              'master_seed': MASTER_SEED, 'split_seed': 42, 'split_sizes': [628, 134, 134],
              'raw_grid_nm': [200, 800, 1], 'colour_conversion_grid_nm': [360, 780, 1],
              'network_input_spectral_grid_nm': [340, 780, 5],
              'illuminant': 'D65', 'observer': 'CIE 1931 2 Degree Standard Observer', 'smooth': False,
              'units': 'decimal reflectance = raw sample reading / paired baseline reading',
              'simulation_interval': 'empirical 2.5th and 97.5th percentiles of 100 MC replicate statistics',
              'training_statistics': 'five seed means, sample SD ddof=1, paired differences; Student t 95% CI df=4',
              'input_scaling': 'unchanged training-state feature fit, verified against formal checkpoint',
              'target_scaling': 'original StandardScaler fitted only to each run training targets',
              'training_target_policy': 'one independent perturbation instance per condition and training seed, fixed throughout training',
              'reference_labels': 'original measured labels for validation and test',
              'sources_sha256': {p.relative_to(WORK).as_posix(): sha(p) for p in sources}}
    path = ROOT / 'config.json'
    if path.exists():
        assert config == read_json(path), 'Configuration/source drift detected.'
    else:
        write_json(path, config)
    write_json(ROOT / 'audit/environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
               'numpy': np.__version__, 'pandas': pd.__version__, 'colour': colour.__version__,
               'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(), 'device': 'cpu'})
    reference = torch.load(FORMAL / 'comparison/runs/cspnet/seed_0/best.pt', map_location='cpu', weights_only=False)
    write_json(ROOT / 'audit/model_training_protocol.json', {
               'model_config': reference['model_config'],
               'trainable_parameters': sum(t.numel() for t in reference['model_state'].values()),
               'features': reference['encoder']['feature_names'],
               'training_args_reference': vars(base_args()), 'optimizer': 'torch.optim.AdamW',
               'scheduler': {'class':'ReduceLROnPlateau','mode':'min','factor':0.5,'patience':20},
               'selection_metric': 'validation mean CIE 1976 color difference',
               'input_scaler_fitting': 'training-state inputs only',
               'target_scaler_fitting': 'training targets for each condition only'})
    dependencies = subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True)
    (ROOT / 'audit/pip_freeze.txt').write_text(dependencies.stdout,encoding='utf-8')
    (ROOT / 'audit/torch_build.txt').write_text(torch.__config__.show(),encoding='utf-8')
    return config


def audit_inputs():
    data = read_csv(SOURCE_CSV)
    mixtures = data[data.Label.str.contains('+', regex=False)].copy()
    assert len(mixtures) == 896 and mixtures.Label.is_unique
    raw = mixtures[[f'{w}nm_reflectance' for w in range(200, 801)]].to_numpy(float)
    baseline = mixtures[[f'{w}nm_baseline' for w in range(200, 801)]].to_numpy(float)
    assert np.isfinite(raw).all() and np.isfinite(baseline).all() and (baseline > 0).all()
    complete_reflectance = raw / baseline
    invalid_rows, invalid_bands = np.nonzero((complete_reflectance < 0) | (complete_reflectance > 1))
    write_csv(ROOT / 'audit/full_grid_out_of_range.csv',
              [{'sample_id': mixtures.Label.iloc[i], 'wavelength_nm': int(j+200),
                'normalized_ratio': float(complete_reflectance[i,j]),
                'used_for_colour_conversion': bool(360 <= j+200 <= 780)}
               for i,j in zip(invalid_rows, invalid_bands)])
    reflectance = complete_reflectance[:, 160:581]
    assert reflectance.shape == (896, 421) and ((reflectance >= 0) & (reflectance <= 1)).all()
    labels = mixtures[['L', 'a', 'b']].to_numpy(float)
    with warnings.catch_warnings(record=True) as caught, domain_range_scale('reference'):
        warnings.simplefilter('always')
        direct = np.stack([reflectance_to_lab(WAVELENGTHS, r, illuminant='D65',
                           observer='CIE 1931 2 Degree Standard Observer', smooth=False) for r in reflectance])
        basis = xyz_basis_matrix(WAVELENGTHS, illuminant='D65', observer='CIE 1931 2 Degree Standard Observer')
    difference = np.linalg.norm(direct - labels, axis=1)
    assert difference.max() < 1e-7, 'Unperturbed spectral conversion differs from saved labels.'
    batch = convert_batch(reflectance, basis)
    np.testing.assert_allclose(batch, direct, atol=1e-9, rtol=0)
    groups = []
    for a, b in mixtures.Label.str.split('+', regex=False):
        minerals = sum(int(code.split('-')[0][1:]) <= 7 for code in [a, b])
        groups.append({2: 'MM', 1: 'MN', 0: 'NN'}[minerals])
    write_csv(ROOT / 'audit/colour_conversion_consistency.csv',
              [{'sample_id': code, 'group': group, 'de76_recomputed_vs_original': float(error),
                **{f'recomputed_{axis}': float(direct[i,j]) for j,axis in enumerate(AXES)}}
               for i,(code,group,error) in enumerate(zip(mixtures.Label, groups, difference))])
    np.savez_compressed(ROOT / 'inputs/verified_spectra.npz', sample_ids=mixtures.Label.to_numpy(str),
                        groups=np.array(groups), wavelengths=WAVELENGTHS, reflectance=reflectance,
                        original_labels=labels, lab_base=direct, xyz_basis=basis)
    write_json(ROOT / 'audit/data_audit.json', {'n_combinations': 896, 'n_single_states': 48,
               'raw_grid_nm': [200, 800, 1], 'conversion_grid_nm': [360, 780, 1],
               'reflectance_min': float(reflectance.min()), 'reflectance_max': float(reflectance.max()),
               'invalid_values_conversion_grid': 0,
               'out_of_range_readings_full_200_800_grid': int(((complete_reflectance < 0) | (complete_reflectance > 1)).sum()),
               'unperturbed_label_mean_de76_difference': float(difference.mean()),
               'unperturbed_label_max_de76_difference': float(difference.max()),
               'batch_basis_max_abs_lab_difference': float(np.abs(batch-direct).max()),
               'group_counts': {g: groups.count(g) for g in ['MM', 'MN', 'NN']},
               'colour_warnings': sorted({str(w.message) for w in caught})})
    baselines = []
    for seed in SEEDS:
        source = FORMAL / f'comparison/runs/cspnet/seed_{seed}/predictions_test.csv'
        frame = read_csv(source)
        values, _, _ = ORIGINAL['numerical_metrics'](frame[PRED], frame[TRUE])
        baselines.append({'seed': seed, **values})
    write_csv(ROOT / 'audit/formal_baseline_recomputed.csv', baselines)
    assert abs(np.mean([r['de76_mean'] for r in baselines])-5.643428048120251) < 1e-10
    event('audit_complete', max_label_difference=float(difference.max()))


def experiment_a():
    with np.load(ROOT / 'inputs/verified_spectra.npz') as stored:
        data = {k: stored[k] for k in stored.files}
    source_ids = data['sample_ids'].tolist()
    test_frames = {seed: read_csv(FORMAL / f'comparison/runs/cspnet/seed_{seed}/predictions_test.csv') for seed in SEEDS}
    test_ids = test_frames[0].sample_id.tolist()
    test_positions = np.array([source_ids.index(code) for code in test_ids])
    test_groups = data['groups'][test_positions]
    target_rows, fixed_rows = [], []
    epsilon_array = np.zeros((len(LEVELS), MC_REPLICATES, len(source_ids)))
    clipping = []
    batch_checks = []
    for level_index, percent in enumerate(LEVELS):
        for mc in range(MC_REPLICATES):
            epsilon = coefficients(percent, len(source_ids), 1, mc)
            epsilon_array[level_index,mc] = epsilon
            spectra = perturb(data['reflectance'], epsilon)
            labels = data['lab_base'].copy() if percent == 0 else convert_batch(spectra, data['xyz_basis'])
            if mc == 0:
                with warnings.catch_warnings(), domain_range_scale('reference'):
                    warnings.simplefilter('ignore')
                    selected = np.linspace(0,895,20,dtype=int)
                    reference = np.stack([reflectance_to_lab(WAVELENGTHS, spectra[i], smooth=False) for i in selected])
                error = float(np.abs(reference-labels[selected]).max())
                assert error < 1e-9
                batch_checks.append({'percent': percent, 'n_direct_checks': 20, 'max_abs_lab_difference': error})
            clipping.append({'percent': percent, 'mc': mc,
                             'clipped_channels': int((data['reflectance'] * (1+epsilon[:,None]) > 1).sum()),
                             'affected_samples': int((data['reflectance'] * (1+epsilon[:,None]) > 1).any(axis=1).sum())})
            for group in ['All', 'MM', 'MN', 'NN']:
                mask = np.ones(896,dtype=bool) if group == 'All' else data['groups'] == group
                values, _, _ = ORIGINAL['numerical_metrics'](labels[mask], data['lab_base'][mask])
                target_rows.append({'percent': percent, 'mc': mc, 'group': group, 'n_samples': int(mask.sum()), **values})
                test_mask = np.ones(134,dtype=bool) if group == 'All' else test_groups == group
                for seed, frame in test_frames.items():
                    targets = frame[TRUE].to_numpy() if percent == 0 else labels[test_positions]
                    original_values, _, _ = ORIGINAL['numerical_metrics'](frame[PRED].to_numpy()[test_mask], frame[TRUE].to_numpy()[test_mask])
                    values, _, _ = ORIGINAL['numerical_metrics'](frame[PRED].to_numpy()[test_mask], targets[test_mask])
                    fixed_rows.append({'percent': percent, 'mc': mc, 'training_seed': seed, 'group': group,
                                       'n_test': int(test_mask.sum()), **values,
                                       **{f'change_{key}': values[key]-original_values[key] for key in values}})
        event('target_mc_level_complete', percent=percent, mc_replicates=MC_REPLICATES)
    np.savez_compressed(ROOT / 'inputs/experiment_a_coefficients.npz', coefficients=epsilon_array,
                        levels_percent=np.array(LEVELS), sample_ids=data['sample_ids'])
    write_csv(ROOT / 'target_perturbation_results.csv', target_rows)
    write_csv(ROOT / 'fixed_model_sensitivity.csv', fixed_rows)
    write_csv(ROOT / 'audit/experiment_a_clipping.csv', clipping)
    write_csv(ROOT / 'audit/perturbed_conversion_checks.csv', batch_checks)


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_one(percent, seed, smoke=False):
    folder = ROOT / ('smoke' if smoke else 'runs') / f'p{percent}' / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / 'completed.json'
    if completed.exists():
        prior = read_json(completed)
        assert prior['checkpoint_sha256'] == sha(folder / 'best.pt')
        assert prior['training_targets_sha256'] == sha(folder / 'training_targets.csv')
        return prior
    with np.load(ROOT / 'inputs/verified_spectra.npz') as stored:
        ids = stored['sample_ids'].tolist()
        reflectance, basis = stored['reflectance'], stored['xyz_basis']
    splits = get_splits()
    positions = np.array([ids.index(r.label) for r in splits[0]])
    epsilon = coefficients(percent, 628, 2, seed)
    spectra = perturb(reflectance[positions], epsilon)
    labels = np.stack([r.target_lab for r in splits[0]]) if percent == 0 else convert_batch(spectra, basis).astype(np.float32)
    target_by_id = {r.label: lab for r, lab in zip(splits[0], labels)}
    noisy = injected_splits(splits, target_by_id)
    assert noisy[1] is splits[1] and noisy[2] is splits[2]
    for original, modified in zip(splits[0], noisy[0]):
        assert original.color_a == modified.color_a and original.color_b == modified.color_b
    target_rows = [{'sample_id': r.label, 'epsilon': float(epsilon[i]),
                    **{f'original_{a}': float(r.target_lab[j]) for j,a in enumerate(AXES)},
                    **{f'perturbed_{a}': float(labels[i,j]) for j,a in enumerate(AXES)}} for i,r in enumerate(splits[0])]
    write_csv(folder / 'training_targets.csv', target_rows)
    args = base_args(seed)
    args.output_dir = str(folder)
    if smoke:
        args.epochs = 2
    write_json(folder / 'resolved_training_args.json', vars(args))
    write_json(folder / 'perturbation.json', {'percent': percent, 'training_seed': seed,
               'noise_seed_sequence': [MASTER_SEED, 2, percent, seed], 'train_n': 628,
               'val_n': 134, 'test_n': 134, 'noise_fixed_during_training': True,
               'target_scaler_fitted_to': 'perturbed training targets only',
               'raw_validation_and_test_records_unchanged': True, 'smoke': smoke,
               'clipped_channels': int((reflectance[positions]*(1+epsilon[:,None]) > 1).sum()),
               'clipped_samples': int((reflectance[positions]*(1+epsilon[:,None]) > 1).any(axis=1).sum())})
    original_loader, original_model, original_evaluate = trainer._load_record_splits, trainer.ResidualSymmetricMixNet, trainer.evaluate
    initial = {}
    evaluations = 0

    def model_factory(*args, **kwargs):
        model = original_model(*args, **kwargs)
        initial['model_sha256'] = state_hash(model)
        return model

    def observed_evaluate(*args, **kwargs):
        nonlocal evaluations
        values = original_evaluate(*args, **kwargs)
        evaluations += 1
        if evaluations == 1 or evaluations % 10 == 0:
            event('validation_evaluation', percent=percent, seed=seed, smoke=smoke,
                  evaluation_call=evaluations, validation_mean_de76=values['delta_e76_mean'])
        return values

    trainer._load_record_splits = lambda unused: noisy
    trainer.ResidualSymmetricMixNet = model_factory
    trainer.evaluate = observed_evaluate
    event('training_started', percent=percent, seed=seed, smoke=smoke)
    start = time.monotonic()
    try:
        with (folder / 'training_stderr.log').open('w', encoding='utf-8') as stream, contextlib.redirect_stderr(stream):
            result = trainer.train(args)
    finally:
        trainer._load_record_splits, trainer.ResidualSymmetricMixNet, trainer.evaluate = original_loader, original_model, original_evaluate
    cp = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    formal = torch.load(FORMAL / f'comparison/runs/cspnet/seed_{seed}/best.pt', map_location='cpu', weights_only=False)
    assert cp['model_config'] == formal['model_config'] and cp['encoder'] == formal['encoder']
    fitted = StandardScaler.fit(np.stack([r.target_lab for r in noisy[0]]))
    for key in ['mean', 'std']:
        np.testing.assert_array_equal(cp['target_scaler'][key], getattr(fitted,key))
    ORIGINAL['check_selection'](result, 'cspnet', {'min_delta': args.min_delta, 'patience': args.patience, 'epochs': args.epochs})
    model = original_model(**formal['model_kwargs'])
    model.load_state_dict(cp['model_state'], strict=True)
    encoder = PigmentFeatureEncoder.from_dict(cp['encoder'])
    scaler = StandardScaler.from_dict(cp['target_scaler'])
    values = None
    baseline_max_difference = None
    for name, records in [('val', splits[1]), ('test', splits[2])]:
        pred = ORIGINAL['infer'](model, 'cspnet', records, encoder, scaler, None, {'batch_size': args.batch_size})
        true = np.stack([r.target_lab for r in records])
        current, de76, de00 = ORIGINAL['numerical_metrics'](pred, true)
        write_csv(folder / f'predictions_{name}.csv', [{'sample_id': r.label,
                  **{f'true_{a}': float(true[i,j]) for j,a in enumerate(AXES)},
                  **{f'pred_{a}': float(pred[i,j]) for j,a in enumerate(AXES)},
                  'de76': float(de76[i]), 'de00': float(de00[i])} for i,r in enumerate(records)])
        if name == 'test':
            values = current
            if percent == 0 and not smoke:
                official = read_csv(FORMAL / f'comparison/runs/cspnet/seed_{seed}/predictions_test.csv')
                np.testing.assert_array_equal(pred, official[PRED])
                baseline_max_difference = float(np.abs(pred-official[PRED].to_numpy()).max())
    if percent > 0 and not smoke:
        paired = read_json(ROOT / f'runs/p0/seed_{seed}/completed.json')
        assert paired['initial_model_sha256'] == initial['model_sha256']
    row = {'percent': percent, 'seed': seed, 'smoke': smoke, 'n_test': 134,
           'best_epoch': cp['best_epoch'], 'trained_epochs': len(result['history']),
           'seconds': time.monotonic()-start, 'checkpoint_sha256': sha(folder / 'best.pt'),
           'training_targets_sha256': sha(folder / 'training_targets.csv'),
           'initial_model_sha256': initial['model_sha256'], 'selection_replayed': True,
           'input_features_exactly_match_formal': True, 'baseline_prediction_max_difference': baseline_max_difference,
           **values}
    write_json(completed, row)
    event('training_finished', percent=percent, seed=seed, smoke=smoke,
          trained_epochs=row['trained_epochs'], mean_de76=row['de76_mean'], seconds=row['seconds'])
    return row


def experiment_b():
    train_one(3, 0, smoke=True)
    rows = []
    for percent in LEVELS:
        for seed in SEEDS:
            rows.append(train_one(percent, seed))
            write_csv(ROOT / 'training_target_robustness.csv', rows)
    assert len(rows) == 20 and all(not r['smoke'] for r in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['audit', 'a', 'b', 'all'], default='all')
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    protect()
    configure()
    if args.phase in ['audit', 'all']:
        audit_inputs()
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'tests/test_perturbation.py')],
                                capture_output=True, text=True, encoding='utf-8')
        (ROOT / 'audit/unit_tests.txt').write_text(result.stdout + result.stderr, encoding='utf-8')
        assert result.returncode == 0, result.stdout + result.stderr
    if args.phase in ['a', 'all']:
        experiment_a()
    if args.phase in ['b', 'all']:
        experiment_b()
    if args.phase == 'all':
        from build_report import main as report
        report()
    protect()


if __name__ == '__main__':
    main()
