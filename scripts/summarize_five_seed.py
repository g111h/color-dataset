"""Portable, read-only recomputation of both colour differences from saved Lab.

Use --runs-root with another model version's seed_*/predictions_test.csv folders.
This script does not train, choose checkpoints, or modify source experiments.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
from colour.difference import delta_E_CIE2000
from colour.utilities import domain_range_scale

PROJECT=Path(__file__).resolve().parents[1]
FORMAL=PROJECT/'experiments/formal/revision_round_20261116'
SEEDS=[0,1,2,3,42]
TRUE=['true_L','true_a','true_b']
PRED=['pred_L','pred_a','pred_b']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def metrics(pred,true):
    de76=np.linalg.norm(pred-true,axis=1)
    with domain_range_scale('reference'):
        de00=np.asarray(delta_E_CIE2000(true,pred,textiles=False),dtype=float)
    assert np.isfinite(pred).all() and np.isfinite(de00).all() and (de00>=0).all()
    result={'mae_Lab':float(np.abs(pred-true).mean())}
    for name,de in [('de76',de76),('de00',de00)]:
        result.update({name+'_mean':float(de.mean()),name+'_median':float(np.median(de)),
                       name+'_p95':float(np.percentile(de,95)),name+'_lt5_percent':float(100*np.mean(de<5))})
    result['de00_lt2_percent']=float(100*np.mean(de00<2))
    return result,de76,de00

def align_predictions(frame,manifest,expected,targets,seed,*,split='test'):
    """Validate identity/targets and recover state IDs for minimal custom CSVs."""
    required={'sample_id',*TRUE,*PRED}
    missing=required-set(frame.columns)
    if missing:raise ValueError(f'Missing prediction columns: {sorted(missing)}')
    if len(frame)!=len(expected) or not frame.sample_id.is_unique or set(frame.sample_id)!=set(expected):
        raise ValueError(f'Prediction sample IDs must match the fixed {split} manifest exactly, without duplicates.')
    frame=frame.set_index('sample_id').loc[expected].reset_index()
    for column,value in [('training_seed',seed),('split_seed',42),('split',split)]:
        if column in frame and not frame[column].eq(value).all():
            raise ValueError(f'Incorrect {column}; expected {value!r}.')
    metadata=manifest.set_index('sample_id').loc[expected]
    for column in ['color_a','color_b']:
        values=metadata[column].to_numpy()
        if column in frame and not np.array_equal(frame[column].to_numpy(),values):
            raise ValueError(f'{column} disagrees with the fixed sample identities.')
        frame[column]=values
    np.testing.assert_array_equal(frame[TRUE].to_numpy(float),targets)
    if not np.isfinite(frame[PRED].to_numpy(float)).all():
        raise ValueError('Prediction Lab values must be finite.')
    return frame

def verify_inference(folder,frame):
    import torch
    sys.path.insert(0,str(FORMAL/'comparison/source_snapshot/archive_project/src'))
    from color_mix.features import PigmentFeatureEncoder,StandardScaler
    from color_mix.model import ResidualSymmetricMixNet
    cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    config=cp['model_config']
    keys=['numeric_dim','pigment_hidden_dim','pigment_output_dim','pair_hidden_dim','dropout','output_dim','head_type','residual_blocks']
    model=ResidualSymmetricMixNet(**{k:config[k] for k in keys})
    model.load_state_dict(cp['model_state']);model.eval()
    encoder=PigmentFeatureEncoder.from_dict(cp['encoder'])
    scaler=StandardScaler.from_dict(cp['target_scaler'])
    x=np.stack([np.stack([encoder.encode_one(r.color_a)['numeric'],encoder.encode_one(r.color_b)['numeric']])
                for r in frame.itertuples()])
    pieces=[]
    with torch.no_grad():
        for start in range(0,len(x),64):
            pieces.append(scaler.inverse_transform(model({'numeric':torch.from_numpy(x[start:start+64])}).numpy()))
    actual=np.concatenate(pieces)
    # CPU same-runtime exports were exact; cross-runtime float32 rounding allowed.
    delta=float(np.max(np.abs(actual-frame[PRED].to_numpy(float))))
    assert delta<=5e-5,(folder,delta)
    return delta

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root',type=Path,help='Custom parent of seed_0,...,seed_42 folders; never auto-selects a model.')
    parser.add_argument('--label',default='colleague_version',help='Label for a custom model version.')
    parser.add_argument('--manifest',type=Path,default=FORMAL/'comparison/split_manifest.csv')
    parser.add_argument('--output',type=Path,default=PROJECT/'reports/recomputed_five_seed_564')
    parser.add_argument('--verify-inference',action='store_true',help='Additionally reload CSP-Net full/ablation checkpoints; requires torch.')
    args=parser.parse_args()
    if args.verify_inference:
        import torch
        torch.set_num_threads(6)
        torch.set_num_interop_threads(6)
    output=args.output.resolve()
    if output.exists():parser.error('Output already exists. Choose a fresh --output; historical results are never overwritten.')
    manifest=pd.read_csv(args.manifest,encoding='utf-8-sig',float_precision='round_trip')
    expected=manifest.loc[manifest.split.eq('test'),'sample_id'].tolist()
    assert len(expected)==134 and len(set(expected))==134
    sets=[set(manifest.loc[manifest.split.eq(x),'sample_id']) for x in ['train','val','test']]
    assert [len(s) for s in sets]==[628,134,134] and not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    groups={args.label:args.runs_root.resolve()} if args.runs_root else {
        'cspnet':FORMAL/'comparison/runs/cspnet',
        'optical_only_symmetric_mlp':FORMAL/'comparison/runs/optical_only_symmetric_mlp',
        'non_symmetric_concat_mlp':FORMAL/'comparison/runs/non_symmetric_concat_mlp',
        **{f'without_{f}':FORMAL/f'without_{f}/runs/cspnet' for f in ['mesh','dilution','pigment_property']}}
    rows=[];predictions=[];sources=[];aligned_true=None;inference=[]
    frozen=FORMAL/'comparison/inputs/archived_training_table.csv'
    assert sha(frozen)=='004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb'
    targets=pd.read_csv(frozen,encoding='utf-8-sig',float_precision='round_trip').set_index('Label').loc[expected,['L','a','b']].to_numpy(np.float32).astype(float)
    for label,runs in groups.items():
        for seed in SEEDS:
            folder=runs/f'seed_{seed}';path=folder/'predictions_test.csv'
            frame=pd.read_csv(path,encoding='utf-8-sig',float_precision='round_trip')
            frame=align_predictions(frame,manifest,expected,targets,seed)
            true=frame[TRUE].to_numpy(float);pred=frame[PRED].to_numpy(float)
            np.testing.assert_array_equal(true,targets)
            if aligned_true is None:aligned_true=true
            else:np.testing.assert_array_equal(true,aligned_true)
            result,de76,de00=metrics(pred,true)
            # Cross-check saved per-sample metrics, when present.
            for column,actual in [('de76',de76),('de00',de00)]:
                if column in frame:np.testing.assert_allclose(frame[column],actual,rtol=0,atol=1e-10)
            checkpoint=folder/'best.pt'
            if (not args.runs_root or args.verify_inference) and not checkpoint.is_file():
                raise FileNotFoundError(f'Required checkpoint is missing: {checkpoint}')
            if checkpoint.exists():
                digest=sha(checkpoint)
                if 'checkpoint_sha256' in frame:assert frame.checkpoint_sha256.eq(digest).all()
                sources.append({'model':label,'seed':seed,'kind':'checkpoint','path':checkpoint.relative_to(PROJECT).as_posix() if checkpoint.is_relative_to(PROJECT) else str(checkpoint),'sha256':digest})
            if args.verify_inference and (label=='cspnet' or label.startswith('without_') or args.runs_root):
                inference.append({'model':label,'seed':seed,'max_Lab_difference':verify_inference(folder,frame)})
            completed=folder/'completed.json'
            if completed.exists():
                saved=json.loads(completed.read_text(encoding='utf-8-sig'))['row']
                for key in result.keys()&saved.keys():
                    np.testing.assert_allclose(result[key],saved[key],rtol=0,atol=1e-10)
            rows.append({'model':label,'training_seed':seed,'split_seed':42,'n_test':134,**result})
            export=frame[['sample_id',*TRUE,*PRED]].copy()
            export.insert(0,'training_seed',seed);export.insert(0,'model',label)
            export['de76']=de76;export['de00']=de00;predictions.append(export)
            sources.append({'model':label,'seed':seed,'kind':'predictions','path':path.relative_to(PROJECT).as_posix() if path.is_relative_to(PROJECT) else str(path),'sha256':sha(path)})
    per_seed=pd.DataFrame(rows);summary=[]
    for label,part in per_seed.groupby('model',sort=False):
        assert part.training_seed.tolist()==SEEDS
        for key in metrics(np.zeros((1,3)),np.zeros((1,3)))[0]:
            values=part[key].to_numpy(float);mean=float(values.mean());sd=float(values.std(ddof=1))
            half=float(t.ppf(.975,4)*sd/np.sqrt(5))
            summary.append({'model':label,'metric':key,'mean':mean,'sample_sd':sd,
                            'seed_mean_t95_low':mean-half,'seed_mean_t95_high':mean+half,'n_seeds':5,'n_test':134})
    output.mkdir(parents=True)
    per_seed.to_csv(output/'per_seed_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    pd.DataFrame(summary).to_csv(output/'summary_both_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    pd.concat(predictions).to_csv(output/'aligned_test_predictions.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    pd.DataFrame(sources).to_csv(output/'source_manifest.csv',index=False,encoding='utf-8-sig')
    report={'training_seeds':SEEDS,'split_seed':42,'sizes':[628,134,134],'training_calls':0,
            'metric_policy':'raw physical CIELAB; per-seed metrics then mean and sample SD (ddof=1)',
            'ci_policy':'Student t interval of five seed-level metrics (df=4), conditional on fixed split; not sample bootstrap',
            'CIEDE2000':'colour-science, reference domain, kL=kC=kH=1',
            'python':platform.python_version(),'inference_verification':inference,'models':list(groups),
            'reference_data_sha256':sha(frozen),'split_manifest_sha256':sha(args.manifest)}
    (output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(per_seed.loc[per_seed.model.eq('cspnet') if not args.runs_root else per_seed.model.eq(args.label),['training_seed','de76_mean','de00_mean']].to_string(index=False))
    print('Saved:',output)

if __name__=='__main__':main()
