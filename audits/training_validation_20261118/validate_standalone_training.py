"""Run five complete fresh trainings in an independent staged-Git export."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

AUDIT=Path(__file__).resolve().parent
PROJECT=AUDIT.parents[1]
FORMAL=PROJECT/'experiments/formal/revision_round_20261116/comparison'
RETAINED=PROJECT/'experiments/new_runs/cspnet_migration_validation_20261118'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def write(name,value):
    (AUDIT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    if RETAINED.exists():raise RuntimeError('Retained output exists; never overwrite completed validation.')
    import numpy as np
    import pandas as pd
    import torch
    # Protect all tracked existing files outside this new audit directory.
    tracked=subprocess.run(['git','-C',str(PROJECT),'ls-files','-z'],check=True,capture_output=True).stdout.decode('utf-8').split('\0')
    before={p:sha(PROJECT/p) for p in tracked if p and (PROJECT/p).is_file()
            and not p.startswith('audits/training_validation_20261118/')}
    write('protected_before.json',before)
    with tempfile.TemporaryDirectory(prefix='csp_fresh_train_') as folder:
        root=Path(folder).resolve()
        assert root.name.startswith('csp_fresh_train_') and root!=PROJECT
        subprocess.run(['git','-C',str(PROJECT),'checkout-index','--all','--prefix='+root.as_posix()+'/'],check=True,capture_output=True)
        assert not (root/'archive').exists()
        assert not (root/'reviewer_analysis/multiseed_fixedsplit').exists()
        # A dedicated subprocess ensures no original color_mix import is reused.
        command=[sys.executable,'-B','scripts/train_five_seed.py','--output',
                 'experiments/new_runs/independent_five_seed_validation']
        write('execution.json',{'command':command,'working_directory':str(root),
              'git_export':'staged index','archive_present':False,'untracked_reviewer_driver_present':False})
        env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
        env['PYTHONIOENCODING']='utf-8'
        env.pop('PYTHONPATH',None)
        log=AUDIT/'training_stdout.log'
        if log.exists():
            previous=AUDIT/'preflight_attempt_01.log'
            if not previous.exists():shutil.copy2(log,previous)
        with subprocess.Popen(command,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              encoding='utf-8',errors='replace',bufsize=1) as process:
            with log.open('w',encoding='utf-8') as stream:
                for line in process.stdout:
                    stream.write(line);stream.flush()
                    print(line.rstrip(),flush=True)
            code=process.wait()
        generated=root/'experiments/new_runs/independent_five_seed_validation'
        if generated.exists():
            RETAINED.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(generated,RETAINED)
        if code:raise RuntimeError(f'Fresh training failed: {code}; partial output/log preserved.')
        status=json.loads((RETAINED/'status.json').read_text(encoding='utf-8'))
        assert status['status']=='complete' and status['completed_trainings']==5
        checks=[];metrics=[]
        for seed in [0,1,2,3,42]:
            new=RETAINED/f'runs/cspnet/seed_{seed}'
            old=FORMAL/f'runs/cspnet/seed_{seed}'
            a=torch.load(new/'best.pt',map_location='cpu',weights_only=False)
            b=torch.load(old/'best.pt',map_location='cpu',weights_only=False)
            same_weights=set(a['model_state'])==set(b['model_state']) and all(torch.equal(a['model_state'][k],b['model_state'][k]) for k in b['model_state'])
            ha=pd.read_csv(new/'training_history.csv',float_precision='round_trip')
            hb=pd.read_csv(old/'training_history.csv',float_precision='round_trip')
            same_history=ha.equals(hb)
            na=torch.load(new/'rng_before_model_initialization.pt',map_location='cpu',weights_only=False)
            nb=torch.load(old/'rng_before_model_initialization.pt',map_location='cpu',weights_only=False)
            same_rng=na['python']==nb['python'] and na['numpy']==nb['numpy'] and torch.equal(na['torch_cpu'],nb['torch_cpu'])
            for split in ['val','test']:
                pa=pd.read_csv(new/f'predictions_{split}.csv',float_precision='round_trip').set_index('sample_id')
                pb=pd.read_csv(old/f'predictions_{split}.csv',float_precision='round_trip').set_index('sample_id')
                assert set(pa.index)==set(pb.index)
                pa=pa.loc[pb.index]
                cols=['true_L','true_a','true_b','pred_L','pred_a','pred_b','de76','de00']
                av=pa[cols].to_numpy(float);bv=pb[cols].to_numpy(float)
                checks.append({'training_seed':seed,'split':split,'n_samples':len(pa),
                    'predictions_and_metrics_exact':bool(np.array_equal(av,bv)),
                    'max_absolute_difference':float(np.max(np.abs(av-bv))),
                    'model_tensors_exact':same_weights,'training_history_exact':same_history,
                    'initial_rng_exact':same_rng,'best_epoch_new':a['best_epoch'],'best_epoch_reference':b['best_epoch'],
                    'epochs_new':a['trained_epochs'],'epochs_reference':b['trained_epochs']})
            ra=json.loads((new/'completed.json').read_text(encoding='utf-8'))['row']
            rb=json.loads((old/'completed.json').read_text(encoding='utf-8'))['row']
            for metric in ['mae_Lab','de76_mean','de76_median','de76_p95','de76_lt5_percent','de00_mean','de00_median','de00_p95','de00_lt5_percent']:
                metrics.append({'training_seed':seed,'metric':metric,'new':ra[metric],'reference':rb[metric],
                                'difference':ra[metric]-rb[metric]})
        pd.DataFrame(checks).to_csv(AUDIT/'per_seed_reproduction.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
        pd.DataFrame(metrics).to_csv(AUDIT/'metric_comparison.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
        summary=pd.read_csv(RETAINED/'summary_both_metrics.csv',float_precision='round_trip')
        summary.to_csv(AUDIT/'summary_both_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    changed=[p for p,digest in before.items() if not (PROJECT/p).is_file() or sha(PROJECT/p)!=digest]
    write('integrity_result.json',{'protected_files':len(before),'changed_or_missing':changed,'passed':not changed})
    assert not changed,changed
    result={'training_pipeline_passed':True,'five_complete_trainings':True,'training_seeds':[0,1,2,3,42],
        'split_seed':42,'split_sizes':[628,134,134],'device':'cpu','epochs_limit':300,
        'early_stopping_used':True,'warm_start':False,'old_checkpoint_used_for_initialization':False,
        'archive_required':False,'outer_source_required':False,'untracked_driver_required':False,
        'all_histories_exact':all(r['training_history_exact'] for r in checks),
        'all_model_tensors_exact':all(r['model_tensors_exact'] for r in checks),
        'all_initial_rng_exact':all(r['initial_rng_exact'] for r in checks),
        'all_validation_and_test_predictions_exact':all(r['predictions_and_metrics_exact'] for r in checks),
        'all_45_test_statistics_exact':all(r['difference']==0 for r in metrics),
        'protected_files_unchanged':True,'retained_output':RETAINED.relative_to(PROJECT).as_posix(),
        'scope':'full CSP-Net five seeds; baselines and ablations were not retrained',
        'portability_limit':'same current CPU runtime; does not establish old CUDA training equivalence or arbitrary-runtime bitwise reproducibility'}
    write('verification.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
