"""Check staged repository entry points without outer workspace dependencies."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

AUDIT=Path(__file__).resolve().parent
PROJECT=AUDIT.parents[1]

def main():
    checks=[]
    with tempfile.TemporaryDirectory(prefix='csp_runtime_') as directory:
        root=Path(directory).resolve()
        assert root.name.startswith('csp_runtime_') and root!=PROJECT
        subprocess.run(['git','-C',str(PROJECT),'checkout-index','--all','--prefix='+root.as_posix()+'/'],check=True,capture_output=True)
        subprocess.run(['git','-C',str(root),'init','--quiet'],check=True,capture_output=True)
        env=os.environ.copy()
        env['PYTHONPATH']=str(root/'src')
        env['PYTHONDONTWRITEBYTECODE']='1'
        env['MPLCONFIGDIR']=str(root/'reports/recomputed_runtime_cache')
        def run(name,args):
            r=subprocess.run([sys.executable,'-B',*args],cwd=root,env=env,capture_output=True,encoding='utf-8',errors='replace')
            checks.append({'check':name,'exit_code':r.returncode,'passed':r.returncode==0})
            print(name+': '+str(r.returncode),flush=True)
            if r.returncode:raise RuntimeError(name+'\n'+r.stdout[-7000:]+'\n'+r.stderr[-4000:])
            return r.stdout
        run('main_pytest',['-m','pytest','-q','-p','no:cacheprovider'])
        for name in ['train','predict','evaluate_baselines','spectrum_to_lab']:
            run('help_'+name,['scripts/'+name+'.py','--help'])
        run('help_candidate_generation',['-m','generate_table.generate_mixed_lab_table','--help'])
        run('simplified_physical_tests',['experiments/physical/physical_baseline_km_20261116/tests/test_km_baseline.py'])
        run('spectral_sensitivity_tests',['experiments/sensitivity/spectral_perturbation_20261117/tests/test_perturbation.py'])
        run('five_seed_metrics_and_20_checkpoints',['scripts/summarize_five_seed.py','--verify-inference','--output','reports/recomputed_runtime_five_seed'])
        for kind in ['baseline','ablation','groupwise']:
            run('rebuild_'+kind,['scripts/rebuild_report.py',kind,'--output','reports/recomputed_runtime_'+kind])
        code="import runpy,sys;from pathlib import Path;r=Path.cwd();p=r/'experiments/formal/revision_round_20261116/summarize.py';sys.path.insert(0,str(p.parent));runpy.run_path(str(p),run_name='import_check');print('OK')"
        run('formal_summary_import',['-c',code])
        code="import runpy,sys;from pathlib import Path;r=Path.cwd();sys.path.insert(0,str(r/'data_process'));p=next((r/'data_process').glob('18_*.py'));m=runpy.run_path(str(p),run_name='loader_check');f,a,_=m['load_verified_results']();assert len(f)==12 and a['verified_source_hashes']==112"
        run('baseline_plot_loader',['-c',code])
        for kind in ['baseline','ablation','groupwise']:
            p=root/f'reports/recomputed_runtime_{kind}/audit/integrity_result.json'
            assert json.loads(p.read_text(encoding='utf-8'))['passed']
        assert not (root/'archive').exists() and not (root/'reviewer_analysis/multiseed_fixedsplit').exists()
        result={'passed':True,'checks':checks,'outer_workspace_required':False,'archive_required_for_evaluation':False,
                'untracked_historical_driver_required_for_evaluation':False,'formal_training_repeated':False,
                'optional_layered_physical_environment':'not part of this export test; separately verified locally with its pinned environment and upstream sources'}
        (AUDIT/'standalone_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('All standalone checks passed.',flush=True)

if __name__=='__main__':main()
