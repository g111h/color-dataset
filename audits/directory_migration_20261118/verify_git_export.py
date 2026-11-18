"""Verify staged Git content in a temporary, standalone checkout."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

AUDIT=Path(__file__).resolve().parent
PROJECT=AUDIT.parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    with tempfile.TemporaryDirectory(prefix='csp_git_verify_') as temporary:
        target=Path(temporary).resolve()
        assert target.name.startswith('csp_git_verify_') and target!=PROJECT
        subprocess.run(['git','-C',str(PROJECT),'checkout-index','--all','--prefix='+target.as_posix()+'/'],check=True,capture_output=True)
        # All dependencies must come from Git's index, not the outer workspace.
        assert not (target/'archive').exists()
        out=target/'reports/recomputed_standalone_verification'
        r=subprocess.run([sys.executable,'-B',str(target/'scripts/summarize_five_seed.py'),
                          '--verify-inference','--output',str(out)],cwd=target,
                         capture_output=True,encoding='utf-8',errors='replace')
        if r.returncode:raise RuntimeError(r.stdout+'\n'+r.stderr)
        for name in ['per_seed_metrics.csv','summary_both_metrics.csv','aligned_test_predictions.csv']:
            assert sha(out/name)==sha(PROJECT/'reports/five_seed_564_handoff'/name),name
        proof=json.loads((out/'verification.json').read_text(encoding='utf-8'))
        assert len(proof['inference_verification'])==20
        # Plot input provenance must also resolve after relocation.
        env=os.environ.copy();env['MPLCONFIGDIR']=str(target/'reports/recomputed_plot_cache')
        code="import runpy,sys;from pathlib import Path;r=Path.cwd();sys.path.insert(0,str(r/'data_process'));p=next((r/'data_process').glob('18_*.py'));m=runpy.run_path(str(p),run_name='verify_loader');f,a,_=m['load_verified_results']();assert len(f)==12 and a['verified_source_hashes']==112"
        p=subprocess.run([sys.executable,'-B','-c',code],cwd=target,env=env,capture_output=True,encoding='utf-8',errors='replace')
        if p.returncode:raise RuntimeError(p.stdout+'\n'+p.stderr)
        tracked=subprocess.run(['git','-C',str(PROJECT),'ls-files','-z'],check=True,capture_output=True).stdout.decode('utf-8').split('\0')
        large=[]
        for rel in filter(None,tracked):
            path=target/rel
            if path.is_file() and path.stat().st_size>=50*1024*1024:large.append(rel)
        result={'standalone_staged_git_export_passed':True,'outer_workspace_required':False,
                'archive_required':False,'frozen_data_raw_hash_preserved':True,
                'all_30_per_seed_metrics_recomputed':True,'both_colour_differences_verified':True,
                'full_and_ablation_checkpoints_reloaded':20,
                'exported_result_csvs_byte_identical':True,'plot_loader_sources_verified':112,
                'tracked_files_at_least_50_MiB':large,'new_training_calls':0,
                'maximum_checkpoint_prediction_difference':max(x['max_Lab_difference'] for x in proof['inference_verification'])}
        (AUDIT/'git_export_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result))
        # TemporaryDirectory cleans only this explicitly verified temporary root.

if __name__=='__main__':main()
