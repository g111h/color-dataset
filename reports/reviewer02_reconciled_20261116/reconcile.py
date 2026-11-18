"""Read-only verification and reconciliation of completed experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
PROJECT = WORK
MAIN = WORK / 'experiments/formal/revision_round_20261116'
HELD = WORK / 'experiments/holdout/state_holdout_20261116'
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd
import torch
from scipy.stats import t
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale
from color_mix import train as trainer
from color_mix.features import PigmentFeatureEncoder, StandardScaler


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def inventory():
    return {str(p.relative_to(WORK)): sha(p) for root in (PROJECT, MAIN, HELD) for p in root.rglob('*')
            if p.is_file() and '.git' not in p.parts}


def git_status():
    return subprocess.run(['git', '-C', str(PROJECT), 'status', '--porcelain=v1', '-uall'],
                          capture_output=True, text=True, encoding='utf-8').stdout


def family(code):
    return int(code.split('-')[0][1:])


def group(a, b):
    return {2: 'MM', 1: 'MN', 0: 'NN'}[sum(family(c) <= 7 for c in (a, b))]


def state_set(frame):
    return set(frame.state_a) | set(frame.state_b)


def calculate(frame):
    true = frame[['true_L', 'true_a', 'true_b']].to_numpy(float)
    pred = frame[['pred_L', 'pred_a', 'pred_b']].to_numpy(float)
    de76 = np.linalg.norm(pred-true, axis=1)
    with domain_range_scale('reference'):
        de00 = np.asarray(delta_E_CIE2000(pred, true), float)
    np.testing.assert_allclose(frame.de76, de76, atol=1e-9, rtol=0)
    np.testing.assert_allclose(frame.de00, de00, atol=1e-9, rtol=0)
    result = {'n_test': len(frame), 'mae_Lab': np.abs(pred-true).mean()}
    for prefix, values in [('de76', de76), ('de00', de00)]:
        for suffix, value in [('mean', values.mean()), ('median', np.median(values)),
                              ('p95', np.quantile(values, .95)), ('lt5_percent', 100*(values < 5).mean())]:
            result[prefix+'_'+suffix] = float(value)
    result.update(de00_q25=float(np.quantile(de00, .25)), de00_q75=float(np.quantile(de00, .75)),
                  de00_lt2_percent=float(100*(de00 < 2).mean()))
    return result


def aggregate(rows, keys, ci=False):
    frame = pd.DataFrame(rows)
    records = []
    metrics = [c for c in frame.columns if c.startswith(('de76_', 'de00_')) or c == 'mae_Lab']
    for labels, part in frame.groupby(keys):
        labels = labels if isinstance(labels, tuple) else (labels,)
        for metric in metrics:
            values = part[metric].to_numpy(float)
            mean, sd = values.mean(), values.std(ddof=1)
            row = {**dict(zip(keys, labels)), 'metric': metric, 'n_runs': len(values),
                   'mean': mean, 'sample_sd': sd, 'test_n_min': int(part.n_test.min()),
                   'test_n_max': int(part.n_test.max())}
            if ci:
                half = t.ppf(.975, len(values)-1)*sd/np.sqrt(len(values))
                row.update(ci95_low=mean-half, ci95_high=mean+half)
            records.append(row)
    return pd.DataFrame(records)


def normalized_args(args):
    ignored = {'seed', 'split_seed', 'output_dir', 'lab_csv', 'train_csv', 'val_csv', 'test_csv',
               'rules_csv', 'extra_rules_csv'}
    return {k: v for k, v in args.items() if k not in ignored}


def verify_scalers(cp, train_ids):
    targets = np.stack([RECORDS[x].target_lab for x in train_ids])
    expected = StandardScaler.fit(targets)
    for key in ('mean', 'std'):
        np.testing.assert_array_equal(getattr(expected, key), cp['target_scaler'][key])
    encoder = PigmentFeatureEncoder.from_dict(cp['encoder'])
    saved = encoder.numeric_scaler.to_dict()
    codes = sorted({c for x in train_ids for c in (RECORDS[x].color_a, RECORDS[x].color_b)})
    encoder.fit_numeric_scaler(codes)
    for key in ('mean', 'std'):
        np.testing.assert_array_equal(saved[key], getattr(encoder.numeric_scaler, key))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--recheck', action='store_true', help='Reuse this task\'s original integrity baseline.')
    options = parser.parse_args()
    if options.recheck:
        before = read(OUT / 'integrity_before.json')
    else:
        assert not (OUT / 'integrity_before.json').exists(), 'Use --recheck to repeat this read-only audit.'
        before = inventory()
        write(OUT / 'integrity_before.json', before)
        (OUT / 'git_before.txt').write_text(git_status(), encoding='utf-8')
    base = torch.load(MAIN / 'comparison/runs/cspnet/seed_0/best.pt', map_location='cpu', weights_only=False)
    resolved = dict(base['training_args'])
    inputs = MAIN / 'comparison/inputs'
    resolved.update(lab_csv=str(inputs / 'archived_training_table.csv'),
                    train_csv=str(inputs / 'archived_training_table.csv'),
                    rules_csv=str(inputs / 'rules_0.csv'),
                    extra_rules_csv=[str(inputs / 'rules_1.csv')])
    splits = trainer._load_record_splits(argparse.Namespace(**resolved))[:3]
    RECORDS = {r.label: r for part in splits for r in part}
    assert len(RECORDS) == len({r.pair_key for r in RECORDS.values()}) == 896
    assert len({c for r in RECORDS.values() for c in (r.color_a, r.color_b)}) == 48
    assert [len(part) for part in splits] == [628, 134, 134]
    expected_ids = [r.label for r in splits[2]]
    manifest = pd.read_csv(MAIN / 'comparison/split_manifest.csv')
    for split, records in zip(['train', 'val', 'test'], splits):
        assert manifest.loc[manifest.split == split, 'sample_id'].tolist() == [r.label for r in records]
    main_rows, baselines, checks, source_files, model_checks, group_rows = [], [], [], [], [], []
    saved_rows = pd.read_csv(MAIN / 'verified_per_seed_metrics.csv')
    option_reference = {}
    ignored = {'seed', 'output_dir'}
    reference_args = None
    for model in ['cspnet', 'optical_only_symmetric_mlp', 'non_symmetric_concat_mlp']:
        for seed in [0, 1, 2, 3, 42]:
            folder = MAIN / f'comparison/runs/{model}/seed_{seed}'
            cp = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
            config = read(folder / 'config.json')
            assert config['training_seed'] == seed and config['split_seed'] == 42
            if model not in option_reference:
                option_reference[model] = config['train_options']
            assert config['train_options'] == option_reference[model]
            frame = pd.read_csv(folder / 'predictions_test.csv', float_precision='round_trip')
            assert frame.sample_id.tolist() == expected_ids and frame.sample_id.is_unique
            assert set(frame.checkpoint_sha256) == {sha(folder / 'best.pt')}
            np.testing.assert_array_equal(frame[['true_L', 'true_a', 'true_b']], np.stack([RECORDS[x].target_lab for x in expected_ids]))
            values = calculate(frame)
            old = saved_rows[(saved_rows.variant == model) & (saved_rows.training_seed == seed)].iloc[0]
            for key in values:
                if key in old.index:
                    assert abs(values[key]-old[key]) < 1e-9
            baselines.append({'model': model, 'seed': seed, **values})
            if model == 'cspnet':
                args = {k: v for k, v in cp['training_args'].items() if k not in ignored}
                if reference_args is None:
                    reference_args = args
                assert args == reference_args and cp['model_config'] == base['model_config']
                verify_scalers(cp, [r.label for r in splits[0]])
                main_rows.append({'evaluation': 'combination_level', 'run': seed, **values})
                frame['material_group'] = [group(a,b) for a,b in zip(frame.color_a,frame.color_b)]
                for label, part in frame.groupby('material_group'):
                    group_rows.append({'evaluation':'combination_level','stratum':label,'run':seed,**calculate(part)})
            source_files.append({'path': str(folder.relative_to(WORK)), 'checkpoint_sha256': sha(folder/'best.pt'),
                                 'prediction_sha256': sha(folder/'predictions_test.csv')})
    baseline_summary = aggregate(baselines, ['model'], ci=True)
    baseline_summary.to_csv(OUT / 'baseline_summary.csv', index=False)
    pd.DataFrame(baselines).to_csv(OUT / 'baseline_per_seed.csv', index=False)
    protocol = read(HELD / 'protocol.json')
    stratified, state_rows, counts, distributions = [], [], [], []
    for label, records in zip(['train','val','test'], splits):
        material_groups = [group(r.color_a,r.color_b) for r in records]
        distributions.append({'evaluation':'combination_level','run':'fixed','split':label,'n':len(records),
          'n_states':len({c for r in records for c in(r.color_a,r.color_b)}),
          **{g:material_groups.count(g) for g in ['MM','MN','NN']}})
    all_held = set()
    overlap = {}
    for i, held_list in enumerate(protocol['held_states'], 1):
        held = set(held_list)
        all_held |= held
        for kind, prefix in [('state_held_out', 'held'), ('matched_random', 'control')]:
            folder = HELD / f'{prefix}_{i}'
            split = pd.read_csv(folder / 'split.csv')
            assert len(split) == split.sample_id.nunique() == 896
            assert set(split.sample_id) == set(RECORDS)
            assert all((row.state_a,row.state_b)==(RECORDS[row.sample_id].color_a,RECORDS[row.sample_id].color_b)
                       for row in split.itertuples())
            parts = {label: part for label, part in split.groupby('split')}
            pair_sets = [{RECORDS[x].pair_key for x in parts[label].sample_id} for label in ['train','val','test']]
            assert not(pair_sets[0]&pair_sets[1] or pair_sets[0]&pair_sets[2] or pair_sets[1]&pair_sets[2])
            if prefix == 'held':
                assert not held & state_set(parts['train']) and not held & state_set(parts['val'])
                assert all(a in held or b in held for a,b in zip(parts['test'].state_a, parts['test'].state_b))
                held_counts = {label: len(part) for label, part in parts.items()}
                overlap[i] = set(parts['test'].sample_id)
            else:
                assert held_counts == {label: len(part) for label, part in parts.items()}
            for label, part in parts.items():
                assert part.group.tolist() == [group(a,b) for a,b in zip(part.state_a, part.state_b)]
                distributions.append({'evaluation': kind, 'run': i, 'split': label, 'n': len(part),
                    'n_states': len(state_set(part)), **{g:int((part.group==g).sum()) for g in ['MM','MN','NN']}})
            cp = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
            assert cp['model_config'] == base['model_config']
            assert normalized_args(cp['training_args']) == normalized_args(base['training_args'])
            assert cp['training_args']['seed'] == 100+i
            verify_scalers(cp, parts['train'].sample_id.tolist())
            model_checks.append({'evaluation': kind, 'run': i, 'input_dimension': cp['model_config']['numeric_dim'],
                                 'architecture_identical': True, 'training_hyperparameters_identical': True,
                                 'feature_names_identical': cp['encoder']['feature_names'] == base['encoder']['feature_names']})
            result = read(folder/'metrics.json')
            best, epoch = float('inf'), -1
            for row in result['history']:
                if row['val']['delta_e76_mean'] < best-cp['training_args']['min_delta']:
                    best, epoch = row['val']['delta_e76_mean'], row['epoch']
            assert epoch == cp['best_epoch'] and best == cp['best_val_delta_e76']
            pred = pd.read_csv(folder/'predictions.csv', float_precision='round_trip')
            assert pred.combination_id.is_unique and set(pred.combination_id) == set(parts['test'].sample_id)
            assert all((row.state_a,row.state_b)==(RECORDS[row.combination_id].color_a,RECORDS[row.combination_id].color_b)
                       for row in pred.itertuples())
            np.testing.assert_array_equal(pred[['true_L','true_a','true_b']], np.stack([RECORDS[x].target_lab for x in pred.combination_id]))
            values = calculate(pred)
            for label, part in pred.groupby('group'):
                group_rows.append({'evaluation':kind,'stratum':label,'run':i,**calculate(part)})
            assert abs(values['de76_mean']-result['test']['delta_e76_mean']) < 1e-4
            old_summary = pd.read_csv(HELD/'table_B_per_run.csv').set_index('run_id').loc[f'{prefix}_{i}']
            for new_key, old_key in [('mae_Lab','mae_Lab'),('de76_mean','mean_de76'),('de76_median','median_de76'),
                                     ('de76_p95','p95_de76'),('de76_lt5_percent','de76_lt5_percent'),('de00_mean','mean_de00')]:
                assert abs(values[new_key]-old_summary[old_key]) < 1e-9
            main_rows.append({'evaluation': kind, 'run': i, **values})
            if prefix == 'held':
                unseen = [sum(c in held for c in (a,b)) for a,b in zip(pred.state_a,pred.state_b)]
                assert pred.unseen_type.tolist() == [{1:'one_unseen',2:'two_unseen'}[n] for n in unseen]
                for column in ['unseen_type','group']:
                    for label, part in pred.groupby(column):
                        stratified.append({'stratum_kind':column,'stratum':label,'run':i,**calculate(part)})
                for code in held:
                    selected = pred[(pred.state_a==code)|(pred.state_b==code)]
                    state_rows.append({'state':code,'run':i,**calculate(selected)})
                counts.append({'run':i,'seed':100+i,'held_states':' '.join(sorted(held)),
                               **{label+'_n':len(part) for label,part in parts.items()},
                               'one_unseen_n':int((pred.unseen_type=='one_unseen').sum()),
                               'two_unseen_n':int((pred.unseen_type=='two_unseen').sum()),
                               'held_self_pairs':int(((pred.state_a==pred.state_b)&pred.state_a.isin(held)).sum())})
            checks.append({'evaluation':kind,'run':i,'state_isolation':'passed' if prefix=='held' else 'not_applicable_random_control',
                           'pair_disjoint':True,'target_scaler_train_only':True,'input_scaler_train_states_only':True,
                           'selection_replay':True,'fresh_initialization_evidence':'runner invokes original trainer; constructor before optimization; no pretrained load',
                           'initial_parameter_hash_available':False})
    assert len(all_held)==28 and {family(c) for c in all_held}==set(range(1,13))
    pd.DataFrame(main_rows).to_csv(OUT/'per_run_metrics.csv',index=False)
    summary = aggregate(main_rows,['evaluation'])
    summary.to_csv(OUT/'evaluation_comparison.csv',index=False)
    aggregate([r for r in main_rows if r['evaluation']=='combination_level'],['evaluation'],ci=True).to_csv(OUT/'main_five_seed_summary.csv',index=False)
    pd.DataFrame(stratified).to_csv(OUT/'stratified_per_run.csv',index=False)
    aggregate(stratified,['stratum_kind','stratum']).to_csv(OUT/'stratified_summary.csv',index=False)
    pd.DataFrame(group_rows).to_csv(OUT/'material_group_per_run.csv',index=False)
    aggregate(group_rows,['evaluation','stratum']).to_csv(OUT/'material_group_comparison.csv',index=False)
    pd.DataFrame(state_rows).to_csv(OUT/'held_state_errors.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'held_states_and_counts.csv',index=False)
    pd.DataFrame(distributions).to_csv(OUT/'split_group_distributions.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'leakage_audit.csv',index=False)
    pd.DataFrame(model_checks).to_csv(OUT/'model_consistency.csv',index=False)
    pd.DataFrame(source_files).to_csv(OUT/'main_source_manifest.csv',index=False)
    table = pd.DataFrame(main_rows)
    paired = table[table.evaluation=='state_held_out'].set_index('run').select_dtypes('number')-table[table.evaluation=='matched_random'].set_index('run').select_dtypes('number')
    paired = paired.drop(columns='n_test')
    paired.to_csv(OUT/'paired_differences.csv')
    paired.agg(['mean','std']).T.to_csv(OUT/'paired_difference_summary.csv')
    paired_details = pd.DataFrame(counts).set_index('run')[['seed','train_n','val_n','test_n']]
    paired_details['held_mean_de76'] = table[table.evaluation=='state_held_out'].set_index('run').de76_mean
    paired_details['control_mean_de76'] = table[table.evaluation=='matched_random'].set_index('run').de76_mean
    paired_details['held_minus_control'] = paired.de76_mean
    paired_details.to_csv(OUT/'paired_round_comparison.csv')
    overlap_rows = [{'run_a':i,'run_b':j,'shared_test_combinations':len(overlap[i]&overlap[j])}
                    for i in overlap for j in overlap if j>i]
    pd.DataFrame(overlap_rows).to_csv(OUT/'test_overlap.csv',index=False)
    write(OUT/'feature_audit.json',{'input_dimension':base['model_config']['numeric_dim'],
          'feature_names':base['encoder']['feature_names'],'model_config':base['model_config'],
          'explicit_formulation_ratio':False,'component_formula_mode':bool(base['encoder'].get('pigment_component_names')),
          'explanation':'12 pigment-class indicators identify C11/C12 classes; state-specific measured Lab and spectra distinguish preparation states. No ratio recovery or separate ratio effect has been verified.'})
    source_comparison = []
    for path in (MAIN/'comparison/source_snapshot/archive_project/src/color_mix').glob('*.py'):
        current = PROJECT/'src/color_mix'/path.name
        source_comparison.append({'file':path.name,'snapshot_sha256':sha(path),'current_sha256':sha(current),
          'bytes_identical':path.read_bytes()==current.read_bytes(),
          'identical_after_line_ending_normalization':path.read_bytes().replace(b'\r\n',b'\n')==current.read_bytes().replace(b'\r\n',b'\n')})
    assert all(row['identical_after_line_ending_normalization'] for row in source_comparison)
    pd.DataFrame(source_comparison).to_csv(OUT/'source_comparison.csv',index=False)
    write(OUT/'verification.json',{'formal_main_seeds':[0,1,2,3,42],'main_split_sizes':[628,134,134],
         'main_test_states_seen_in_training':len({c for r in splits[2] for c in(r.color_a,r.color_b)}&{c for r in splits[0] for c in(r.color_a,r.color_b)}),
         'held_runs':5,'control_runs':5,'distinct_held_states':len(all_held),'all_architectures_match':True,
         'all_scalers_verified':True,'all_test_metrics_recomputed':True,'held_control_counts_match':True,
         'source_snapshot_matches_current_bytes':all(row['bytes_identical'] for row in source_comparison),
         'source_snapshot_matches_after_line_ending_normalization':True,
         'training_performed_for_this_task':False,'main_environment':read(MAIN/'environment.json'),
         'held_environment':read(HELD/'environment.json')})
    after = inventory()
    result = {'files_checked':len(before),'changed_or_missing':[p for p,h in before.items() if after.get(p)!=h],
              'new_files_in_existing_directories':sorted(set(after)-set(before)),
              'git_status_equal':git_status()==(OUT/'git_before.txt').read_text(encoding='utf-8')}
    assert not result['changed_or_missing'] and not result['new_files_in_existing_directories'] and result['git_status_equal']
    write(OUT/'integrity_result.json',result)
    print(summary[summary.metric=='de76_mean'].to_string(index=False))
    print('paired mean, SD',paired.de76_mean.mean(),paired.de76_mean.std(ddof=1))
    print(result)
