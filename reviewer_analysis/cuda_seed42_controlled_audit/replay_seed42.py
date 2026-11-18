"""One seed-42 replay using immutable bundled inputs and archived trainer.

This entry point works on CPU or CUDA; CUDA requests fail rather than fall back.
No dependency is installed and no existing run directory is overwritten.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(p,obj):
    def safe(v):
        if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [safe(x) for x in v]
        if isinstance(v,float) and (v==float('inf') or v==float('-inf')):return str(v)
        return v
    Path(p).write_text(json.dumps(safe(obj),indent=2,ensure_ascii=False),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('bundle',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--threads',type=int,default=None)
    a=parser.parse_args()
    bundle=a.bundle.resolve()
    # Both diagnostic interpreters use exactly the same vendored tqdm source.
    if a.device=='cpu':
        sys.path.insert(0,str(bundle/'vendor'))
    import numpy as np
    import pandas as pd
    import torch
    import colour
    from colour.difference import delta_E_CIE2000
    from colour.utilities import domain_range_scale
    folder=bundle/'runs'/a.label
    folder.mkdir(parents=True,exist_ok=False)
    thread_count=a.threads if a.threads is not None else (6 if a.device=='cpu' else None)
    if thread_count is not None:
        torch.set_num_threads(thread_count)
        torch.set_num_interop_threads(thread_count)
    env={'python':platform.python_version(),'executable':sys.executable,'platform':platform.platform(),
         'packages':{n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','scipy','colour-science','tqdm']},
         'loaded_tqdm_version':__import__('tqdm').__version__,
         'loaded_tqdm_file':__import__('tqdm').__file__,
         'torch':torch.__version__,'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
         'cudnn':torch.backends.cudnn.version(),'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
         'device_requested':a.device,'threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),
         'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
         'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
         'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
         'float32_matmul_precision':torch.get_float32_matmul_precision(),'mkldnn_enabled':torch.backends.mkldnn.enabled,
         'relevant_environment':{k:os.environ.get(k) for k in ['CUBLAS_WORKSPACE_CONFIG','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS']}}
    write_json(folder/'environment.json',env)
    (folder/'torch_build_config.txt').write_text(torch.__config__.show(),encoding='utf-8')
    if a.device=='cuda' and not torch.cuda.is_available():
        write_json(folder/'status.json',{'status':'not_started','reason':'CUDA unavailable; no CPU fallback'})
        print('CUDA unavailable; no training performed.',flush=True)
        raise SystemExit(2)
    manifest=json.loads((bundle/'input_source_hashes.json').read_text(encoding='utf-8'))
    assert all(sha(bundle/p)==h for p,h in manifest.items())
    sys.path.insert(0,str(bundle/'source/src'))
    from color_mix import train as trainer
    from color_mix.data import make_loader
    from color_mix.features import PigmentFeatureEncoder,StandardScaler
    from color_mix.model import ResidualSymmetricMixNet
    formal=torch.load(bundle/'inputs/formal_cspnet_reference.pt',map_location='cpu',weights_only=False)
    args=formal['training_args'].copy()
    args.update(lab_csv=str(bundle/'inputs/archived_training_table.csv'),train_csv=str(bundle/'inputs/archived_training_table.csv'),
                rules_csv=str(bundle/'inputs/rules_0.csv'),extra_rules_csv=[str(bundle/'inputs/rules_1.csv')],
                output_dir=str(folder),device=a.device)
    assert args['seed']==42 and args['split_seed'] is None
    write_json(folder/'resolved_training_args.json',args)
    train,val,test,_=trainer._load_record_splits(argparse.Namespace(**args))
    assert [len(x) for x in (train,val,test)]==[628,134,134]
    split_ids=pd.read_csv(bundle/'inputs/split_manifest.csv',encoding='utf-8-sig')
    for name,records in [('train',train),('val',val),('test',test)]:
        assert [r.label for r in records]==split_ids.loc[split_ids.split.eq(name),'sample_id'].tolist()
    trainer.set_seed(42)
    torch.save({'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                'python':random.getstate(),'numpy':np.random.get_state()},folder/'rng_after_seed.pt')
    original_ctor=trainer.ResidualSymmetricMixNet
    original_move=trainer.move_batch
    original_eval=trainer.evaluate
    evidence={}
    def tensor_hash(tensor):return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    def observed_ctor(*x,**kw):
        model=original_ctor(*x,**kw)
        torch.save(model.state_dict(),folder/'initial_model_state.pt')
        evidence['initial_parameter_hashes']={k:tensor_hash(v) for k,v in model.state_dict().items()}
        return model
    def observed_move(batch,device):
        caller=inspect.currentframe().f_back.f_code.co_name
        if caller=='train' and 'first_training_batch' not in evidence:
            evidence['first_training_batch']={k:tensor_hash(v) for k,v in batch.items()}
        return original_move(batch,device)
    count=0
    def observed_eval(*x,**kw):
        nonlocal count
        result=original_eval(*x,**kw);count+=1
        caller=inspect.currentframe().f_back.f_locals
        if 'optimizer_defaults' not in evidence:
            evidence['optimizer_defaults']=dict(caller['optimizer'].defaults)
        if count==1 or count%25==0:
            split='test' if x[1] is caller.get('test_loader') else 'val'
            print(json.dumps({'label':a.label,'split':split,'evaluation':count,'mean_de76':result['delta_e76_mean']}),flush=True)
        return result
    trainer.ResidualSymmetricMixNet=observed_ctor
    trainer.move_batch=observed_move
    trainer.evaluate=observed_eval
    start=time.monotonic()
    try:
        with (folder/'training.log').open('w',encoding='utf-8') as log,contextlib.redirect_stderr(log):
            result=trainer.train(argparse.Namespace(**args))
    finally:
        trainer.ResidualSymmetricMixNet=original_ctor
        trainer.move_batch=original_move
        trainer.evaluate=original_eval
    write_json(folder/'instrumentation.json',evidence)
    write_json(folder/'original_function_result.json',result)
    cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    assert cp['model_config']==formal['model_config']
    for obj in ['target_scaler']:
        for key in ['mean','std']:np.testing.assert_array_equal(cp[obj][key],formal[obj][key])
    for key in ['mean','std']:np.testing.assert_array_equal(cp['encoder']['numeric_scaler'][key],formal['encoder']['numeric_scaler'][key])
    config=cp['model_config']
    model=ResidualSymmetricMixNet(**{k:config[k] for k in ['numeric_dim','pigment_hidden_dim','pigment_output_dim','pair_hidden_dim','dropout','output_dim','head_type','residual_blocks']})
    model.load_state_dict(cp['model_state'],strict=True);model.to(a.device).eval()
    encoder=PigmentFeatureEncoder.from_dict(cp['encoder']);scaler=StandardScaler.from_dict(cp['target_scaler'])
    rows=[]
    for split,records in [('val',val),('test',test)]:
        pred=[]
        with torch.no_grad():
            for batch in make_loader(records,encoder,scaler,batch_size=64,shuffle=False):
                pred.append(scaler.inverse_transform(model({k:v.to(a.device) for k,v in batch.items()}).cpu().numpy()))
        pred=np.concatenate(pred).astype(float);true=np.stack([r.target_lab for r in records]).astype(float)
        de76=np.linalg.norm(pred-true,axis=1)
        with domain_range_scale('reference'):de00=delta_E_CIE2000(pred,true,textiles=False)
        records_out=[{'sample_id':r.label,'split':split,'training_seed':42,'effective_split_seed':42,
                      **{f'true_{ax}':true[i,j] for j,ax in enumerate(['L','a','b'])},
                      **{f'pred_{ax}':pred[i,j] for j,ax in enumerate(['L','a','b'])},
                      'de76':de76[i],'de00':de00[i]} for i,r in enumerate(records)]
        pd.DataFrame(records_out).to_csv(folder/f'predictions_{split}.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
        row={'split':split,'mae_Lab':float(np.abs(pred-true).mean())}
        for prefix,values in [('de76',de76),('de00',de00)]:
            row.update({prefix+'_mean':float(np.mean(values)),prefix+'_median':float(np.median(values)),
                        prefix+'_p95':float(np.percentile(values,95,method='linear')),prefix+'_lt5_percent':float(100*np.mean(values<5))})
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'paired_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    write_json(folder/'status.json',{'status':'complete','best_epoch':cp['best_epoch'],'trained_epochs':len(result['history']),
                                   'seconds':time.monotonic()-start,'checkpoint_sha256':sha(folder/'best.pt'),
                                   'selection':'original validation mean Delta E76 and min_delta only'})
    print(json.dumps({'label':a.label,'completed':True,'best_epoch':cp['best_epoch'],
                      'trained_epochs':len(result['history']),'test_mean_de76_original':result['test']['delta_e76_mean']}),flush=True)


if __name__=='__main__':main()
