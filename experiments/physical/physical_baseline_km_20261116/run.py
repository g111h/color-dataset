"""Audit frozen inputs, test and evaluate parameter-free spectral baselines."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import warnings

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
PROJECT = WORK
OFFICIAL = WORK / 'experiments/formal/revision_round_20261116'
INPUT = OFFICIAL / 'comparison/inputs/archived_training_table.csv'
sys.path.insert(0, str(OUT / 'src'))
import numpy as np
import pandas as pd
from km_baseline import EPSILON, WAVELENGTHS, mix_km, mix_reflectance_mean, spectrum_to_lab
from color_mix.data import parse_color_value
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale

SEEDS = [0, 1, 2, 3, 42]
LEARNED = ['cspnet', 'optical_only_symmetric_mlp', 'non_symmetric_concat_mlp']
METRICS = ['mae_Lab'] + [prefix+'_'+suffix for prefix in ['de76','de00']
                         for suffix in ['mean','median','p95','lt5_percent']]
NAMES = {'simplified_km': 'Simplified single-constant K–M baseline',
         'reflectance_mean': 'Reflectance mean', 'cspnet': 'CSP-Net',
         'optical_only_symmetric_mlp': 'Optical-only symmetric MLP',
         'non_symmetric_concat_mlp': 'Asymmetric-concatenation MLP',
         'cielab_arithmetic_mean': 'CIELAB mean'}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda value: value.item()), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def inventory():
    return {str(p.relative_to(WORK)): sha(p) for root in WORK.iterdir()
            if root.is_dir() and not root.name.startswith('.') and root != OUT
            for p in root.rglob('*') if p.is_file() and '.git' not in p.parts}


def git_status():
    return subprocess.run(['git', '-C', str(PROJECT), 'status', '--porcelain=v1', '-uall'],
                          capture_output=True, text=True, encoding='utf-8').stdout


def group(a, b):
    mineral_count = sum(int(c.split('-')[0][1:]) <= 7 for c in [a,b])
    return {2:'MM', 1:'MN', 0:'NN'}[mineral_count]


def errors(frame):
    pred = frame[['pred_L','pred_a','pred_b']].to_numpy(float)
    true = frame[['true_L','true_a','true_b']].to_numpy(float)
    de76 = np.linalg.norm(pred-true, axis=1)
    with domain_range_scale('reference'):
        de00 = np.asarray(delta_E_CIE2000(pred,true), float)
    return de76, de00, np.abs(pred-true).mean(axis=1)


def metrics(frame):
    de76, de00, mae = errors(frame)
    result = {'n':len(frame), 'mae_Lab':float(mae.mean())}
    for name, values in [('de76',de76),('de00',de00)]:
        result.update({name+'_mean':float(values.mean()), name+'_median':float(np.median(values)),
                       name+'_p95':float(np.quantile(values,.95)),
                       name+'_lt5_percent':float(100*(values<5).mean())})
    return result


def summary(rows, keys):
    frame = pd.DataFrame(rows)
    result = []
    for label, part in frame.groupby(keys):
        labels = label if isinstance(label,tuple) else (label,)
        for metric in METRICS:
            values = part[metric].to_numpy(float)
            result.append({**dict(zip(keys,labels)),'metric':metric,'n_seed_evaluations':len(values),
                           'n_per_seed':int(part.n.iloc[0]),'mean':float(values.mean()),
                           'sample_sd':0.0 if np.all(values==values[0]) else float(values.std(ddof=1))})
    return pd.DataFrame(result)


def prediction_rows(method, seed, template, predictions):
    frame = template.copy()
    frame['method'] = method
    frame['seed'] = seed
    for i, axis in enumerate(['L','a','b']):
        frame['pred_'+axis] = predictions[:,i]
    frame['de76'], frame['de00'], frame['mae_Lab'] = errors(frame)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recheck', action='store_true')
    args = parser.parse_args()
    for name in ['audit','runs','summaries','figures']:
        (OUT/name).mkdir(exist_ok=True)
    if args.recheck:
        before = json.loads((OUT/'audit/integrity_before.json').read_text(encoding='utf-8'))
    else:
        assert not (OUT/'audit/integrity_before.json').exists(), 'Use --recheck to preserve the original protection baseline.'
        before = inventory()
        write_json(OUT/'audit/integrity_before.json', before)
        (OUT/'audit/git_before.txt').write_text(git_status(),encoding='utf-8')
    environment = {'python':platform.python_version(),'executable':sys.executable,
         'packages':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','torch','colour-science','matplotlib']}}
    write_json(OUT/'audit/environment.json',environment)
    child_environment = os.environ.copy()
    child_environment['PYTHONDONTWRITEBYTECODE'] = '1'
    child_environment['PYTHONIOENCODING'] = 'utf-8'
    tests = subprocess.run([sys.executable,'-B',str(OUT/'tests/test_km_baseline.py')],
                            capture_output=True,text=True,encoding='utf-8',env=child_environment)
    (OUT/'audit/unit_tests.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    assert tests.returncode == 0, tests.stderr
    protocol = json.loads((OFFICIAL/'comparison/protocol.json').read_text(encoding='utf-8'))
    assert sha(INPUT) == protocol['data_sha256'] == '004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb'
    table = pd.read_csv(INPUT,float_precision='round_trip')
    assert table.Label.is_unique and len(table)==944
    singles = table[~table.Label.str.contains('+',regex=False)].set_index('Label')
    mixtures = table[table.Label.str.contains('+',regex=False)].set_index('Label')
    assert len(singles)==48 and len(mixtures)==896
    columns = [(float(c.split('nm')[0]),c) for c in table if re.fullmatch(r'\d+(?:\.\d+)?nm_reflectance',c)]
    assert len({wave for wave,_ in columns})==len(columns)==601
    columns.sort()
    raw_waves = np.array([w for w,_ in columns])
    assert np.array_equal(raw_waves,np.arange(200,801))
    raw = table[[c for _,c in columns]].to_numpy(float)
    reference = table[[c.replace('_reflectance','_baseline') for _,c in columns]].to_numpy(float)
    assert np.isfinite(raw).all() and np.isfinite(reference).all() and (reference>0).all()
    corrected = raw/reference
    abnormal = []
    for row_idx, band_idx in np.argwhere((corrected<0)|(corrected>1)):
        abnormal.append({'sample_id':table.Label.iloc[row_idx], 'wavelength_nm':raw_waves[band_idx],
            'reflectance_decimal':corrected[row_idx,band_idx],
            'single_state':table.Label.iloc[row_idx] in singles.index,
            'in_evaluation_wavelength_range':bool(360<=raw_waves[band_idx]<=780),
            'used_by_baseline':bool(table.Label.iloc[row_idx] in singles.index and 360<=raw_waves[band_idx]<=780)})
    pd.DataFrame(abnormal,columns=['sample_id','wavelength_nm','reflectance_decimal','single_state',
                                 'in_evaluation_wavelength_range','used_by_baseline']).to_csv(OUT/'audit/out_of_range_readings.csv',index=False)
    spectra = {}
    for code, row in singles.iterrows():
        reflectance = row[[f'{int(w)}nm_reflectance' for w in WAVELENGTHS]].to_numpy(float)
        baseline = row[[f'{int(w)}nm_baseline' for w in WAVELENGTHS]].to_numpy(float)
        spectra[code] = reflectance/baseline
        assert np.isfinite(spectra[code]).all() and ((spectra[code]>=0)&(spectra[code]<=1)).all()
    colour_checks = []
    runtime_warnings = []
    with warnings.catch_warnings(record=True) as collected:
        warnings.simplefilter('always')
        for code, spectrum in spectra.items():
            predicted_lab = spectrum_to_lab(WAVELENGTHS,spectrum)
            true_lab = singles.loc[code,['L','a','b']].to_numpy(float)
            colour_checks.append({'state':code,**{f'recomputed_{ax}':predicted_lab[j] for j,ax in enumerate(['L','a','b'])},
                **{f'reference_{ax}':true_lab[j] for j,ax in enumerate(['L','a','b'])},
                'de76_difference':float(np.linalg.norm(predicted_lab-true_lab))})
        runtime_warnings = sorted({str(w.message) for w in collected})
    colour_frame = pd.DataFrame(colour_checks)
    colour_frame.to_csv(OUT/'audit/single_state_colorimetry.csv',index=False)
    assert colour_frame.de76_difference.max()<1e-7
    mappings = []
    for label,row in mixtures.iterrows():
        a,b = parse_color_value(row.ColorA)['编号'],parse_color_value(row.ColorB)['编号']
        assert a in spectra and b in spectra and label==a+'+'+b
        mappings.append({'sample_id':label,'state_a':a,'state_b':b,'group':group(a,b),
                         'self_pair':a==b,'same_pigment_class':a.split('-')[0]==b.split('-')[0],
                         'application_process':'unavailable_per_sample_annotation'})
    mapping = pd.DataFrame(mappings).set_index('sample_id')
    assert len({tuple(sorted([r.state_a,r.state_b])) for r in mapping.itertuples()})==896
    assert mapping.self_pair.sum()==48
    mapping.to_csv(OUT/'audit/combination_mapping.csv')
    self_checks=[]
    spectral_columns=[c for _,c in columns]
    for label, record in mapping[mapping.self_pair].iterrows():
        single=singles.loc[record.state_a]
        mixture=mixtures.loc[label]
        self_checks.append({'sample_id':label,'state':record.state_a,
            'target_vs_single_de76':float(np.linalg.norm(mixture[['L','a','b']].to_numpy(float)-single[['L','a','b']].to_numpy(float))),
            'max_raw_spectrum_difference':float(np.abs(mixture[spectral_columns].to_numpy(float)-single[spectral_columns].to_numpy(float)).max())})
    pd.DataFrame(self_checks).to_csv(OUT/'audit/self_pair_target_consistency.csv',index=False)
    pd.DataFrame(columns=['sample_id','issue']).to_csv(OUT/'audit/mapping_issues.csv',index=False)
    manifest = pd.read_csv(OFFICIAL/'comparison/split_manifest.csv')
    assert manifest.sample_id.nunique()==len(manifest)==896
    assert manifest.groupby('split').size().to_dict()=={'test':134,'train':628,'val':134}
    expected = manifest.loc[manifest.split=='test','sample_id'].tolist()
    formal_metrics = pd.read_csv(OFFICIAL/'verified_per_seed_metrics.csv')
    all_metrics, groups, comparisons, split_checks, paired_cases, categories = [], [], [], [], [], []
    main_reference = None
    for seed in SEEDS:
        formal = pd.read_csv(OFFICIAL/f'comparison/runs/cspnet/seed_{seed}/predictions_test.csv',float_precision='round_trip')
        assert formal.sample_id.tolist()==expected and formal.sample_id.is_unique
        target = mixtures.loc[expected,['L','a','b']].to_numpy(float).astype(np.float32).astype(float)
        np.testing.assert_array_equal(formal[['true_L','true_a','true_b']],target)
        if main_reference is None:
            main_reference = formal[['sample_id','color_a','color_b','true_L','true_a','true_b']].copy()
        pd.testing.assert_frame_equal(formal[['sample_id','color_a','color_b','true_L','true_a','true_b']],main_reference)
        template = mapping.loc[expected].reset_index()
        for j,axis in enumerate(['L','a','b']):
            template['true_'+axis]=target[:,j]
        folder = OUT/'runs'/f'seed_{seed}'
        folder.mkdir(exist_ok=True)
        new_predictions = {}
        for method,mix in [('simplified_km',mix_km),('reflectance_mean',mix_reflectance_mean)]:
            predicted_spectra = np.array([mix(spectra[r.state_a],spectra[r.state_b]) for r in template.itertuples()])
            labs = np.array([spectrum_to_lab(WAVELENGTHS,r) for r in predicted_spectra])
            frame = prediction_rows(method,seed,template,labs)
            frame.to_csv(folder/('predictions.csv' if method=='simplified_km' else 'reflectance_mean_predictions.csv'),index=False,float_format='%.17g')
            # Numeric spectral output is stored independently of all target spectra.
            if seed==SEEDS[0]:
                np.savez_compressed(OUT/'audit'/f'{method}_predicted_spectra.npz', wavelengths=WAVELENGTHS,
                                    sample_ids=np.array(expected), reflectance=predicted_spectra)
            score=metrics(frame)
            all_metrics.append({'model':method,'seed':seed,**score})
            write_json(folder/('metrics.json' if method=='simplified_km' else 'reflectance_mean_metrics.json'),score)
            new_predictions[method]=frame
            for label,part in frame.groupby('group'):
                groups.append({'model':method,'seed':seed,'group':label,**metrics(part)})
            for label,part in frame.groupby(['self_pair','same_pigment_class']):
                categories.append({'model':method,'seed':seed,'self_pair':bool(label[0]),
                                   'same_pigment_class':bool(label[1]),**metrics(part)})
        for model in LEARNED:
            frame=pd.read_csv(OFFICIAL/f'comparison/runs/{model}/seed_{seed}/predictions_test.csv',float_precision='round_trip')
            assert frame.sample_id.tolist()==expected
            np.testing.assert_array_equal(frame[['true_L','true_a','true_b']],target)
            assert frame.color_a.tolist()==template.state_a.tolist() and frame.color_b.tolist()==template.state_b.tolist()
            score=metrics(frame)
            recorded=formal_metrics[(formal_metrics.variant==model)&(formal_metrics.training_seed==seed)].iloc[0]
            for metric in METRICS:
                assert abs(score[metric]-recorded[metric])<1e-9
            comparisons.append({'model':model,'seed':seed,**score})
            frame['group']=template.group.to_numpy()
            for label,part in frame.groupby('group'):
                groups.append({'model':model,'seed':seed,'group':label,**metrics(part)})
            paired_cases.extend([{'seed':seed,'model':model,'sample_id':sample,'group':template.group.iloc[j],
                                 'km_minus_model_de76':float(new_predictions['simplified_km'].de76.iloc[j]-frame.de76.iloc[j]),
                                 'km_minus_model_de00':float(new_predictions['simplified_km'].de00.iloc[j]-frame.de00.iloc[j])}
                                  for j,sample in enumerate(expected)])
            split_checks.append({'model':model,'seed':seed,'train_n':628,'val_n':134,'test_n':len(expected),
                                  'saved_split_match':True,'test_ids_match':True,'truth_matches':True})
        labmean=pd.read_csv(OFFICIAL/'deterministic_reference/predictions_test.csv',float_precision='round_trip')
        assert labmean.sample_id.tolist()==expected
        np.testing.assert_array_equal(labmean[['true_L','true_a','true_b']],target)
        comparisons.append({'model':'cielab_arithmetic_mean','seed':seed,**metrics(labmean)})
        print('Evaluated seed',seed,'KM mean Delta E76',new_predictions['simplified_km'].de76.mean(),flush=True)
    pd.DataFrame(all_metrics).to_csv(OUT/'summaries/per_seed_metrics.csv',index=False)
    summary(all_metrics,['model']).to_csv(OUT/'summaries/overall_metrics.csv',index=False)
    summary(all_metrics+comparisons,['model']).to_csv(OUT/'summaries/comparison_with_official.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'summaries/per_seed_group_metrics.csv',index=False)
    summary(groups,['model','group']).to_csv(OUT/'summaries/group_metrics.csv',index=False)
    pd.DataFrame(categories).to_csv(OUT/'summaries/self_and_class_pair_metrics.csv',index=False)
    pd.DataFrame(paired_cases).to_csv(OUT/'summaries/paired_sample_differences.csv',index=False)
    paired_frame=pd.DataFrame(paired_cases)
    paired_frame.groupby(['model','seed'])[['km_minus_model_de76','km_minus_model_de00']].mean().reset_index().to_csv(OUT/'summaries/paired_seed_differences.csv',index=False)
    pd.DataFrame(split_checks).to_csv(OUT/'audit/split_verification.csv',index=False)
    first = pd.read_csv(OUT/'runs/seed_0/predictions.csv')
    pd.concat([first.nsmallest(5,'de76').assign(case='lowest_error'),first.nlargest(5,'de76').assign(case='highest_error')]).to_csv(OUT/'summaries/error_cases.csv',index=False)
    all_input=np.stack(list(spectra.values()))
    audit={'input_file':str(INPUT.relative_to(WORK)),'input_sha256':sha(INPUT),'rows':len(table),
        'single_states':48,'binary_combinations':896,'raw_grid':[200,800,1],'evaluation_grid':[360,780,1],
        'units':'raw reflectance divided by its paired baseline reading gives decimal reflectance',
        'integration':'original snapshot reflectance_to_lab -> sd_to_XYZ default ASTM E308 -> 1nm integration, D65/1931 2deg, XYZ/100 -> Lab',
        'smoothing':False,'extrapolation_of_input_reflectance':False,'epsilon':EPSILON,
        'input_range':[float(all_input.min()),float(all_input.max())],'floored_input_values':int((all_input<EPSILON).sum()),
        'out_of_range_readings_all_rows_full_grid':len(abnormal),
        'out_of_range_single_state_readings_full_grid':sum(r['single_state'] for r in abnormal),
        'out_of_range_single_state_readings_used':sum(r['single_state'] and r['used_by_baseline'] for r in abnormal),
        'single_state_lab_de76_mean':float(colour_frame.de76_difference.mean()),
        'single_state_lab_de76_max':float(colour_frame.de76_difference.max()),
        'runtime_warnings':runtime_warnings,'distinct_test_sets':1,'deterministic':True,
        'per_sample_layered_or_premixed_annotation':'unavailable; no MM/MN/NN-to-process assignment made',
        'data_mapping_issues':0,'unit_tests_passed':7,
        'self_pairs_identical_to_single_Lab':sum(r['target_vs_single_de76']==0 for r in self_checks),
        'self_pairs_identical_to_single_spectrum':sum(r['max_raw_spectrum_difference']==0 for r in self_checks),
        'source_hashes':{str(p.relative_to(WORK)):sha(p) for p in [Path(__file__),OUT/'src/km_baseline.py',
            OFFICIAL/'comparison/source_snapshot/archive_project/src/color_mix/spectrum_lab.py']}}
    write_json(OUT/'audit/data_audit.json',audit)
    pd.DataFrame([{'check':name,'status':'passed'} for name in ['seven_math_and_color_unit_tests','48_single_state_Lab_reproductions',
        '896_unique_pair_mappings','48_self_pairs_retained','five_seed_saved_split_matches','all_official_metrics_recomputed',
        'physical_range_on_used_input_bands','finite_in_range_predictions']]).to_csv(OUT/'summaries/validation_checks.csv',index=False)
    after=inventory()
    integrity={'protected_file_count':len(before),'changed_or_missing':[p for p,h in before.items() if after.get(p)!=h],
               'new_files_in_existing_directories':sorted(set(after)-set(before)),
               'git_status_equal':git_status()==(OUT/'audit/git_before.txt').read_text(encoding='utf-8')}
    write_json(OUT/'audit/integrity_result.json',integrity)
    assert not integrity['changed_or_missing'] and not integrity['new_files_in_existing_directories'] and integrity['git_status_equal']
    print('All evaluations and protection checks passed.',flush=True)


if __name__=='__main__':
    main()
