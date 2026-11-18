"""Fresh fixed-partition comparison and ablation batch in an isolated directory."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
PROJECT = WORK
ARCHIVE = WORK / 'archive/reproduction/color-dataset_reproduce_520_currentcode_olddata'
OLD = PROJECT / 'reviewer_analysis/multiseed_fixedsplit/fixedsplit42_5seeds_20261110_204832_bc5039'
spec = importlib.util.spec_from_file_location('existing_driver', OLD / 'run_multiseed_driver.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
driver.PROJECT = PROJECT
driver.WORKSPACE = WORK
driver.ARCHIVE = ARCHIVE
driver.PREVIOUS = PROJECT / 'reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b'
torch = driver.torch
np = driver.np
SEEDS = [0, 1, 2, 3, 42]


def inventory():
    paths = [p for root in (PROJECT, ARCHIVE, WORK / 'experiments/holdout/state_holdout_20261116') for p in root.rglob('*')
             if p.is_file() and '.git' not in p.parts]
    return {str(p.relative_to(WORK)): driver.sha(p) for p in paths}


def git_status():
    return subprocess.run(['git', '-C', str(PROJECT), 'status', '--porcelain=v1', '-uall'],
                          capture_output=True, text=True, encoding='utf-8').stdout


def event(kind, **values):
    row = {'event': kind, 'elapsed_seconds': round(time.monotonic() - START, 2), **values}
    with (ROOT / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row) + '\n')
    if kind != 'validation_progress':
        print(json.dumps(row), flush=True)


def verify_scalers(folder, records):
    from color_mix.features import PigmentFeatureEncoder, StandardScaler
    cp = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    expected = StandardScaler.fit(np.stack([r.target_lab for r in records]))
    for key in ('mean', 'std'):
        np.testing.assert_array_equal(getattr(expected, key), cp['target_scaler'][key])
    encoder = PigmentFeatureEncoder.from_dict(cp['encoder'])
    original = encoder.numeric_scaler.to_dict()
    encoder.fit_numeric_scaler(sorted({c for r in records for c in (r.color_a, r.color_b)}))
    for key in ('mean', 'std'):
        np.testing.assert_array_equal(original[key], getattr(encoder.numeric_scaler, key))


if __name__ == '__main__':
    START = time.monotonic()
    assert not (ROOT / 'integrity_before.json').exists(), 'Use a fresh sibling directory.'
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    driver.write_json(ROOT / 'integrity_before.json', inventory())
    (ROOT / 'git_before.txt').write_text(git_status(), encoding='utf-8')
    main = ROOT / 'comparison'
    main.mkdir(exist_ok=False)
    module, trainer, formal, cfg, splits, encoder, scaler, options, env = driver.prepare(main, SEEDS, 6)
    driver.write_json(ROOT / 'environment.json', env)
    variants = {}
    from color_mix.data import build_feature_encoder
    for feature in ['mesh', 'dilution', 'pigment_property']:
        cp = torch.load(PROJECT / f'outputs/aaa_ablation_drop_{feature}_step5/best.pt',
                        map_location='cpu', weights_only=False)
        assert cp['training_args']['drop_input_feature'] == [feature]
        differences = {k for k, v in formal['training_args'].items() if cp['training_args'].get(k) != v}
        assert differences <= {'drop_input_feature', 'output_dir'}, differences
        enc = build_feature_encoder([cfg['lab_csv']], module['existing_rule_paths'](cfg), train_records=splits[0],
            use_spectrum=True, use_lab_features=True, spectrum_min=340, spectrum_max=780, spectrum_step=5,
            drop_input_features=[feature], spectrum_feature_mode='reflectance')
        folder = ROOT / f'without_{feature}'
        folder.mkdir(exist_ok=False)
        variants[feature] = (folder, cp, enc)
    driver.write_json(ROOT / 'protocol.json', {'training_seeds': SEEDS, 'split_seed': 42,
        'split_sizes': [628, 134, 134], 'planned_trainings': 30,
        'variants': ['cspnet', 'optical_only_symmetric_mlp', 'non_symmetric_concat_mlp'] + [f'without_{f}' for f in variants],
        'ablation_definitions': {f: cp['training_args'] for f, (_, cp, _) in variants.items()},
        'selection': 'validation mean Delta E76, min_delta=0.0001; test excluded from selection',
        'initialization': 'fresh model, independent reseeding before every model and seed',
        'source': str(OLD / 'run_multiseed_driver.py'), 'source_sha256': driver.sha(OLD / 'run_multiseed_driver.py'),
        'historical_results': 'retained; this batch uses new outputs only'})
    # A separate two-epoch ablation checks the modified encoder and the full export path.
    smoke = ROOT / 'smoke'
    smoke.mkdir()
    smoke_formal = copy.deepcopy(variants['mesh'][1])
    smoke_formal['training_args']['epochs'] = 2
    smoke_options = options.copy()
    smoke_options['epochs'] = 2
    driver.train_one(smoke, 'cspnet', 42, module, trainer, smoke_formal, cfg, splits,
                     variants['mesh'][2], scaler, smoke_options, env, event)
    rows = []
    for seed in SEEDS:
        for name in driver.MODELS:
            row = driver.train_one(main, name, seed, module, trainer, formal, cfg, splits,
                                   encoder, scaler, options, env, event)
            verify_scalers(main / 'runs' / name / f'seed_{seed}', splits[0])
            row.update(variant=name, experiment_path=str((main / 'runs' / name / f'seed_{seed}').relative_to(ROOT)))
            rows.append(row)
            driver.write_csv(ROOT / 'per_seed_metrics.csv', rows)
        for feature, (folder, cp, enc) in variants.items():
            row = driver.train_one(folder, 'cspnet', seed, module, trainer, cp, cfg, splits,
                                   enc, scaler, options, env, event)
            verify_scalers(folder / 'runs/cspnet' / f'seed_{seed}', splits[0])
            saved = torch.load(folder / 'runs/cspnet' / f'seed_{seed}/best.pt', map_location='cpu', weights_only=False)
            assert saved['model_config'] == cp['model_config']
            row.update(variant=f'without_{feature}', experiment_path=str((folder / 'runs/cspnet' / f'seed_{seed}').relative_to(ROOT)))
            rows.append(row)
            driver.write_csv(ROOT / 'per_seed_metrics.csv', rows)
        driver.write_json(ROOT / 'status.json', {'completed_trainings': len(rows), 'planned_trainings': 30})
    refdir = ROOT / 'deterministic_reference'
    refdir.mkdir()
    pred = np.stack([(encoder.lab_by_code[r.color_a] + encoder.lab_by_code[r.color_b]) * .5 for r in splits[2]])
    reference = driver.export_predictions(ROOT, refdir, 'cielab_arithmetic_mean', 'not_applicable',
                                          'test', splits[2], pred, 'parameter_free')
    driver.write_json(refdir / 'metrics.json', reference)
    before = driver.read_json(ROOT / 'integrity_before.json')
    after = inventory()
    changed = [p for p, h in before.items() if after.get(p) != h]
    added = sorted(set(after) - set(before))
    driver.write_json(ROOT / 'integrity_result.json', {'files_checked': len(before), 'changed_or_missing': changed,
        'new_files_in_protected_directories': added, 'git_status_equal': git_status() == (ROOT / 'git_before.txt').read_text(encoding='utf-8')})
    (ROOT / 'git_after.txt').write_text(git_status(), encoding='utf-8')
    assert not changed and not added
    driver.write_json(ROOT / 'status.json', {'status': 'complete', 'completed_trainings': len(rows),
        'elapsed_seconds': time.monotonic() - START})
    event('all_completed', completed_trainings=len(rows))
