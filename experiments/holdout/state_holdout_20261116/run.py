"""Independent state-holdout experiment. Run with python -B run.py."""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
PROJECT = WORK
BATCH = PROJECT / 'reviewer_analysis/multiseed_fixedsplit/fixedsplit42_5seeds_20261110_204832_bc5039'
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd
import torch
from color_mix import train as trainer
from color_mix.data import make_loader
from color_mix.features import PigmentFeatureEncoder, StandardScaler
from color_mix.model import ResidualSymmetricMixNet
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inventory():
    return {str(p.relative_to(WORK)): digest(p) for p in PROJECT.rglob('*')
            if p.is_file() and '.git' not in p.parts}


def git_status():
    return subprocess.run(['git', '-C', str(PROJECT), 'status', '--porcelain=v1', '-uall'],
                          capture_output=True, text=True, encoding='utf-8').stdout


def family(code):
    return int(code.split('-')[0][1:])


def group(record):
    minerals = sum(family(c) <= 7 for c in (record.color_a, record.color_b))
    return {2: 'MM', 1: 'MN', 0: 'NN'}[minerals]


def variable(code):
    return 'particle-size grade' if family(code) <= 7 else ('dilution' if family(code) <= 10 else 'formulation ratio')


def states(records):
    return {c for r in records for c in (r.color_a, r.color_b)}


def audit(parts, held):
    tr, va, te = parts
    pairs = [set(r.pair_key for r in part) for part in parts]
    assert not pairs[0] & pairs[1] and not pairs[0] & pairs[2] and not pairs[1] & pairs[2]
    assert sum(map(len, parts)) == 896
    assert not states(tr) & held and not states(va) & held
    if held:
        assert all(r.color_a in held or r.color_b in held for r in te)
        assert states(te) - held <= states(tr)
    return {'state_isolation': True, 'pair_disjoint': True, 'symmetric_duplicates': 0,
            'train_n': len(tr), 'val_n': len(va), 'test_n': len(te),
            'train_states': len(states(tr)), 'test_states': len(states(te)),
            'test_states_seen_in_train': len(states(te) & states(tr))}


def metrics(frame):
    if len(frame) == 0:
        return {'n': 0}
    return {'n': len(frame), 'mean_de76': frame.de76.mean(), 'median_de76': frame.de76.median(),
            'p95_de76': frame.de76.quantile(.95), 'mae_Lab': frame.mae_Lab.mean(),
            'de76_lt5_percent': (frame.de76 < 5).mean() * 100,
            'mean_de00': frame.de00.mean()}


def predictions(cp, records, run_id, held):
    encoder = PigmentFeatureEncoder.from_dict(cp['encoder'])
    scaler = StandardScaler.from_dict(cp['target_scaler'])
    cfg = cp['model_config']
    model = ResidualSymmetricMixNet(**{k: cfg[k] for k in (
        'numeric_dim', 'pigment_hidden_dim', 'pigment_output_dim', 'pair_hidden_dim',
        'dropout', 'output_dim', 'head_type', 'residual_blocks')})
    model.load_state_dict(cp['model_state'], strict=True)
    model.eval()
    predicted = []
    with torch.no_grad():
        for batch in make_loader(records, encoder, scaler, batch_size=64, shuffle=False):
            predicted.append(scaler.inverse_transform(model(batch).numpy()))
    pred = np.concatenate(predicted).astype(float)
    true = np.stack([r.target_lab for r in records]).astype(float)
    de76 = np.linalg.norm(pred - true, axis=1)
    with domain_range_scale('reference'):
        de00 = delta_E_CIE2000(pred, true)
    rows = []
    for i, r in enumerate(records):
        unseen = sum(c in held for c in (r.color_a, r.color_b))
        rows.append({'run_id': run_id, 'combination_id': r.label, 'state_a': r.color_a,
                     'state_b': r.color_b, 'group': group(r),
                     'unseen_type': {0: 'seen', 1: 'one_unseen', 2: 'two_unseen'}[unseen],
                     'self_pair': r.color_a == r.color_b,
                     **{f'true_{axis}': true[i, j] for j, axis in enumerate('Lab')},
                     **{f'pred_{axis}': pred[i, j] for j, axis in enumerate('Lab')},
                     'de76': de76[i], 'de00': de00[i], 'mae_Lab': np.abs(pred[i] - true[i]).mean()})
    return pd.DataFrame(rows)


def train_run(run_id, parts, held, seed, base, smoke=False):
    folder = ROOT / run_id
    folder.mkdir(exist_ok=False)
    checks = audit(parts, held)
    write_json(folder / 'audit_before.json', checks)
    args = base.copy()
    args.update(seed=seed, device='cpu', output_dir=str(folder))
    if smoke:
        args['epochs'] = 2
    write_json(folder / 'args.json', args)
    rows = []
    for split, records in zip(('train', 'val', 'test'), parts):
        for r in records:
            rows.append({'split': split, 'sample_id': r.label, 'state_a': r.color_a,
                         'state_b': r.color_b, 'group': group(r),
                         'unseen_count': sum(c in held for c in (r.color_a, r.color_b))})
    pd.DataFrame(rows).to_csv(folder / 'split.csv', index=False)
    original = trainer._load_record_splits
    trainer._load_record_splits = lambda args: (*parts, [base['lab_csv']])
    try:
        with (folder / 'training.log').open('w', encoding='utf-8') as log, contextlib.redirect_stderr(log):
            result = trainer.train(argparse.Namespace(**args))
    finally:
        trainer._load_record_splits = original
    cp = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    assert cp['model_config'] == FORMAL['model_config']
    expected = StandardScaler.fit(np.stack([r.target_lab for r in parts[0]]))
    for key in ('mean', 'std'):
        np.testing.assert_array_equal(getattr(expected, key), cp['target_scaler'][key])
    encoder = PigmentFeatureEncoder.from_dict(cp['encoder'])
    scaler_before = encoder.numeric_scaler.to_dict()
    encoder.fit_numeric_scaler(sorted(states(parts[0])))
    for key in ('mean', 'std'):
        np.testing.assert_array_equal(scaler_before[key], getattr(encoder.numeric_scaler, key))
    checks.update(target_scaler_train_only=True, input_scaler_train_states_only=True,
                  fresh_initialization=True, held_states=sorted(held), seed=seed)
    audit(parts, held)
    write_json(folder / 'audit_after.json', checks)
    write_json(folder / 'metrics.json', result)
    frame = predictions(cp, parts[2], run_id, held)
    frame.to_csv(folder / 'predictions.csv', index=False, float_format='%.17g')
    assert abs(metrics(frame)['mean_de76'] - result['test']['delta_e76_mean']) < 1e-4
    print(run_id, len(parts[0]), len(frame), metrics(frame)['mean_de76'], flush=True)
    return frame, checks


if __name__ == '__main__':
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    assert not (ROOT / 'integrity_before.json').exists(), 'Use a fresh directory for a fresh experiment.'
    write_json(ROOT / 'integrity_before.json', inventory())
    (ROOT / 'git_before.txt').write_text(git_status(), encoding='utf-8')
    write_json(ROOT / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
               'numpy': np.__version__, 'pandas': pd.__version__, 'threads': 6, 'device': 'cpu',
               'executable': sys.executable})
    FORMAL = torch.load(BATCH / 'inputs/formal_cspnet_reference.pt', map_location='cpu', weights_only=False)
    base = FORMAL['training_args'].copy()
    base.update(lab_csv=str(BATCH / 'inputs/archived_training_table.csv'),
                train_csv=str(BATCH / 'inputs/archived_training_table.csv'),
                rules_csv=str(BATCH / 'inputs/rules_0.csv'), extra_rules_csv=[str(BATCH / 'inputs/rules_1.csv')])
    original_parts = trainer._load_record_splits(argparse.Namespace(**base))[:3]
    all_records = [r for part in original_parts for r in part]
    assert len(all_records) == len(set(r.pair_key for r in all_records)) == 896
    assert len(states(all_records)) == 48
    original_audit = audit(original_parts, set())
    write_json(ROOT / 'original_split_audit.json', original_audit)
    original_frame = predictions(FORMAL, original_parts[2], 'original_random', set())
    original_frame.to_csv(ROOT / 'original_predictions.csv', index=False, float_format='%.17g')
    selection_rng = random.Random(20261116)
    pools = {}
    for families, name in [(range(1, 8), 'mineral'), (range(8, 11), 'dilution'), (range(11, 13), 'formula')]:
        by_family = []
        for f in families:
            codes = sorted(c for c in states(all_records) if family(c) == f)
            selection_rng.shuffle(codes)
            by_family.append(codes)
        order = list(range(len(by_family)))
        selection_rng.shuffle(order)
        pools[name] = [by_family[j][i] for i in range(4) for j in order]
    plans = []
    for i in range(5):
        held = set(pools['mineral'][3*i:3*i+3] + [pools['dilution'][i]] +
                   [pools['formula'][(2*i) % 8], pools['formula'][(2*i+1) % 8]])
        assert len(held) == 6 and max(sum(family(c) == f for c in held) for f in range(1, 13)) == 1
        test = [r for r in all_records if r.color_a in held or r.color_b in held]
        pool = [r for r in all_records if r.color_a not in held and r.color_b not in held]
        rng = random.Random(101+i)
        keys = sorted(r.pair_key for r in pool)
        rng.shuffle(keys)
        val_keys = set(keys[:round(len(keys) * 15 / 85)])
        parts = ([r for r in pool if r.pair_key not in val_keys], [r for r in pool if r.pair_key in val_keys], test)
        audit(parts, held)
        plans.append((parts, held))
    write_json(ROOT / 'protocol.json', {'selection_seed': 20261116, 'training_and_partition_seeds': list(range(101, 106)),
        'held_states': [sorted(h) for _, h in plans], 'val_fraction_of_pool': 15/85,
        'selection': '3 mineral, 1 dilution, 2 formulation states per run, distinct pigment classes; shuffled round-robin schedules fixed before training',
        'controls': 'five random combination splits with exactly matched train/val/test counts',
        'test_overlap': 'Runs overlap. SD describes repeated partitions and training seeds; no independent-run confidence interval.',
        'input_sha256': {p.name: digest(p) for p in (BATCH / 'inputs').glob('*.csv') if p.name in ['archived_training_table.csv', 'rules_0.csv', 'rules_1.csv']}})
    train_run('smoke', *plans[0], 101, base, smoke=True)
    frames = [original_frame]
    audits = []
    for i, (parts, held) in enumerate(plans):
        frame, check = train_run(f'held_{i+1}', parts, held, 101+i, base)
        frames.append(frame)
        audits.append({'run_id': f'held_{i+1}', **check})
        shuffled = sorted(all_records, key=lambda r: r.pair_key)
        random.Random(101+i).shuffle(shuffled)
        nt, nv = len(parts[0]), len(parts[1])
        control = (shuffled[:nt], shuffled[nt:nt+nv], shuffled[nt+nv:])
        frame, check = train_run(f'control_{i+1}', control, set(), 101+i, base)
        frames.append(frame)
        audits.append({'run_id': f'control_{i+1}', **check})
    pd.concat(frames).to_csv(ROOT / 'all_predictions.csv', index=False, float_format='%.17g')
    pd.DataFrame(audits).to_csv(ROOT / 'table_F_leakage.csv', index=False)
    write_json(ROOT / 'integrity_after.json', inventory())
    before = json.loads((ROOT / 'integrity_before.json').read_text(encoding='utf-8'))
    after = json.loads((ROOT / 'integrity_after.json').read_text(encoding='utf-8'))
    changed = [p for p, h in before.items() if after.get(p) != h]
    new_files = sorted(set(after) - set(before))
    (ROOT / 'git_after.txt').write_text(git_status(), encoding='utf-8')
    write_json(ROOT / 'integrity_result.json', {'files_checked': len(before), 'changed_or_missing': changed,
              'new_files_in_original_project': new_files, 'git_status_equal': git_status() == (ROOT / 'git_before.txt').read_text(encoding='utf-8')})
    assert not changed and not new_files
    print('All training and integrity checks completed.', flush=True)
