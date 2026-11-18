"""Train the full CSP-Net for five seeds using only committed frozen inputs.

CPU protocol matches the 5.64 experiment. No checkpoint supplies initial weights.
Existing experimental directories are never overwritten.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import platform
import runpy
import shutil
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
REFERENCE=PROJECT/'experiments/formal/revision_round_20261116/comparison'
SEEDS=[0,1,2,3,42]
DATA_SHA='004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,
                        help='New directory under experiments/new_runs/.')
    parser.add_argument('--validate-only',action='store_true',
                        help='Check/copy inputs, split and train-only scalers; do not train.')
    args=parser.parse_args()
    output=args.output.resolve()
    allowed=(PROJECT/'experiments/new_runs').resolve()
    if output==allowed or not output.is_relative_to(allowed):
        parser.error('--output must be a new child directory under experiments/new_runs/.')
    if output.exists():parser.error('Output already exists; choose a fresh directory.')
    # colour/matplotlib may create MPLCONFIGDIR during import.
    output.mkdir(parents=True)
    sys.dont_write_bytecode=True
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['MPLCONFIGDIR']=str(output/'cache/matplotlib')
    import numpy as np
    import pandas as pd
    import torch
    import colour
    from scipy.stats import t
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    driver_path=REFERENCE/'run_multiseed_driver.py'
    spec=importlib.util.spec_from_file_location('_frozen_training_driver',driver_path)
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    reference_protocol=read(REFERENCE/'protocol.json')
    baseline_protocol=read(REFERENCE/'inputs/previous_baseline_protocol.json')
    source=output/'source_snapshot/archive_project'
    shutil.copytree(REFERENCE/'source_snapshot/archive_project',source,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    inputs=output/'inputs';inputs.mkdir()
    for name in ['archived_training_table.csv','rules_0.csv','rules_1.csv',
                 'ciede2000_reference_data.txt','previous_baseline_protocol.json']:
        shutil.copy2(REFERENCE/'inputs'/name,inputs/name)
    shutil.copy2(REFERENCE/'split_manifest.csv',output/'split_manifest.csv')
    shutil.copy2(driver_path,output/'run_multiseed_driver.py')
    assert sha(inputs/'archived_training_table.csv')==DATA_SHA
    before={p.relative_to(output).as_posix():sha(p) for root in [source,inputs]
            for p in root.rglob('*') if p.is_file()}
    before['split_manifest.csv']=sha(output/'split_manifest.csv')
    before['run_multiseed_driver.py']=sha(output/'run_multiseed_driver.py')
    sys.path.insert(0,str(source/'src'))
    module=runpy.run_path(str(source/'scripts/evaluate_baselines.py'))
    from color_mix import train as trainer
    from color_mix.data import build_feature_encoder
    from color_mix.features import StandardScaler
    # Reject accidental use of an editable installation in the outer workspace.
    assert Path(trainer.__file__).resolve().is_relative_to(source.resolve())
    cfg=copy.deepcopy(baseline_protocol['formal_config'])
    cfg.update(lab_csv=str(inputs/'archived_training_table.csv'),
               train_csv=str(inputs/'archived_training_table.csv'),
               rules_csv=str(inputs/'rules_0.csv'),
               extra_rules_csv=[str(inputs/'rules_1.csv')],split_seed=42)
    train,val,test,tables=module['load_record_splits'](cfg)
    assert [len(x) for x in [train,val,test]]==[628,134,134]
    manifest=pd.read_csv(output/'split_manifest.csv',encoding='utf-8-sig')
    for split,records in [('train',train),('val',val),('test',test)]:
        assert manifest.loc[manifest.split.eq(split)].sort_values('position').sample_id.tolist()==[r.label for r in records]
    pairs=[{r.pair_key for r in part} for part in [train,val,test]]
    assert all(not pairs[i]&pairs[j] for i in range(3) for j in range(i))
    encoder=build_feature_encoder(tables,module['existing_rule_paths'](cfg),train_records=train,
        use_spectrum=True,use_lab_features=True,spectrum_min=340,spectrum_max=780,spectrum_step=5,
        drop_input_features=[],spectrum_feature_mode='reflectance')
    scaler=StandardScaler.fit(np.stack([r.target_lab for r in train]))
    assert encoder.numeric_dim==107
    from colour.difference import delta_E_CIE2000
    from colour.utilities import domain_range_scale
    cases=np.loadtxt(inputs/'ciede2000_reference_data.txt')
    with domain_range_scale('reference'):
        np.testing.assert_allclose(delta_E_CIE2000(cases[:,:3],cases[:,3:6],textiles=False),cases[:,6],rtol=0,atol=5e-5)
    formal={'training_args':copy.deepcopy(reference_protocol['source_training_args'])}
    options=copy.deepcopy(baseline_protocol['train_options'])
    assert formal['training_args']['epochs']==options['epochs']==300
    env={'python':platform.python_version(),'platform':platform.platform(),'executable':sys.executable,
         'torch':torch.__version__,'numpy':np.__version__,'colour_science':colour.__version__,
         'device':'cpu','cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
         'threads':6,'interop_threads':torch.get_num_interop_threads(),
         'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
         'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
         'adamw_signature':str(inspect.signature(torch.optim.AdamW))}
    driver.write_json(output/'environment.json',env)
    driver.write_json(output/'protocol.json',{
        'training_seeds':SEEDS,'split_seed':42,'split_sizes':[628,134,134],
        'data_sha256':DATA_SHA,'train_options':options,'resolved_data_config':cfg,
        'source_training_args':formal['training_args'],'input_and_source_hashes':before,
        'launcher_sha256':sha(Path(__file__)),
        'reference_protocol_sha256':sha(REFERENCE/'protocol.json'),
        'checkpoint_selection':'validation mean Delta E76, min_delta=0.0001; never test or CIEDE2000',
        'initialization':'fresh model per seed; no weights loaded to initialize training',
        'scope':'full CSP-Net only, five formal seeds; no baseline or ablation retraining',
        'started_utc':datetime.now(timezone.utc).isoformat()})
    driver.write_json(output/'preflight.json',{'passed':True,'split_verified':True,'train_only_scalers':True,
        'numeric_dim':107,'ciede2000_reference_cases':len(cases),'frozen_trainer_used':True,
        'archive_required':False,'historical_reviewer_driver_required':False,
        'training_calls':0,'validate_only':args.validate_only})
    if args.validate_only:
        print('Preflight passed; no training performed.',flush=True)
        return
    started=time.monotonic()
    def event(kind,**values):
        row={'event':kind,'elapsed_seconds':time.monotonic()-started,**values}
        with (output/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    rows=[]
    driver.write_json(output/'status.json',{'status':'running','completed_trainings':0,'planned_trainings':5})
    for seed in SEEDS:
        row=driver.train_one(output,'cspnet',seed,module,trainer,formal,cfg,(train,val,test),encoder,scaler,options,env,event)
        folder=output/f'runs/cspnet/seed_{seed}'
        cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        # Independent train-only scaler reconstruction after the saved model reload.
        fitted=StandardScaler.fit(np.stack([r.target_lab for r in train]))
        for key in ['mean','std']:np.testing.assert_array_equal(getattr(fitted,key),cp['target_scaler'][key])
        from color_mix.features import PigmentFeatureEncoder
        fitted_encoder=PigmentFeatureEncoder.from_dict(cp['encoder'])
        saved_scaler=fitted_encoder.numeric_scaler.to_dict()
        fitted_encoder.fit_numeric_scaler(sorted({c for r in train for c in [r.color_a,r.color_b]}))
        for key in ['mean','std']:np.testing.assert_array_equal(getattr(fitted_encoder.numeric_scaler,key),saved_scaler[key])
        rows.append(row)
        driver.write_csv(output/'per_seed_metrics.csv',rows)
        driver.write_json(output/'status.json',{'status':'running','completed_trainings':len(rows),'planned_trainings':5})
    summary=[]
    for metric in driver.METRICS:
        values=np.array([r[metric] for r in rows],float)
        mean=float(values.mean());sd=float(values.std(ddof=1));half=float(t.ppf(.975,4)*sd/np.sqrt(5))
        summary.append({'metric':metric,'mean':mean,'sample_sd':sd,'ci95_low':mean-half,'ci95_high':mean+half,'n_seeds':5,'n_test':134})
    driver.write_csv(output/'summary_both_metrics.csv',summary)
    for name,digest in before.items():assert sha(output/name)==digest,name
    driver.write_json(output/'status.json',{'status':'complete','completed_trainings':5,'planned_trainings':5,
        'epochs_limit':300,'early_stopping':True,'input_source_and_split_unchanged':True,
        'checkpoint_reload_exact':True,'selection_replay_verified':True,'train_only_scalers_verified':True,
        'elapsed_seconds':time.monotonic()-started})
    event('all_completed',completed_trainings=5)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':main()
