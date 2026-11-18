"""Evaluate saved original and current CSP-Net predictions without training."""
import argparse
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
FORMAL = WORK / 'experiments/formal/revision_round_20261116'
SNAPSHOT = FORMAL / 'comparison/source_snapshot/archive_project'
sys.dont_write_bytecode = True
os.environ['MPLCONFIGDIR'] = str(ROOT / 'cache/matplotlib')
sys.path.insert(0,str(SNAPSHOT/'src'))

import numpy as np
import pandas as pd
import torch
from color_mix import train as trainer
from color_mix.features import PigmentFeatureEncoder, StandardScaler, parse_code, pigment_property
from color_mix.data import load_rules
from color_mix.model import ResidualSymmetricMixNet

SEEDS = [0,1,2,3,42]
BOOTSTRAP_SEED = 20261117
RESAMPLES = 10000
GROUPS = ['MM','MN','NN','Overall']
TRUE = ['true_L','true_a','true_b']
PRED = ['pred_L','pred_a','pred_b']
SOURCES = set()


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            value.update(block)
    return value.hexdigest()


def relative(path):
    return Path(path).relative_to(WORK).as_posix()


def read_csv(path):
    SOURCES.add(Path(path))
    return pd.read_csv(path,encoding='utf-8-sig',float_precision='round_trip')


def read_json(path):
    SOURCES.add(Path(path))
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def write_csv(path,value):
    pd.DataFrame(value).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')


def inventory():
    result={}
    for folder,directories,files in os.walk(WORK):
        directories[:]=[n for n in directories if not n.startswith('.') and n not in
                        {ROOT.name,'cache','__pycache__','node_modules'}]
        for name in files:
            path=Path(folder)/name
            result[relative(path)]=sha(path)
    return result


def git_state():
    result=subprocess.run(['git','-C',str(WORK),'status','--porcelain=v1','-uall'],
                          capture_output=True,text=True,encoding='utf-8',check=True)
    return result.stdout


def protect():
    path=ROOT/'audit/integrity_before.json'
    current=inventory()
    if not path.exists():
        write_json(path,current)
        (ROOT/'audit/git_before.txt').write_text(git_state(),encoding='utf-8')
        diff=subprocess.run(['git','-C',str(WORK),'diff','--name-only'],
                            capture_output=True,text=True,encoding='utf-8',check=True).stdout
        (ROOT/'audit/preexisting_git_diff_names.txt').write_text(diff,encoding='utf-8')
        return
    before=read_json(path)
    state=git_state()
    (ROOT/'audit/git_after.txt').write_text(state,encoding='utf-8')
    result={'protected_file_count':len(before),
            'changed_or_missing':[p for p,h in before.items() if current.get(p)!=h],
            'new_files_in_existing_directories':sorted(set(current)-set(before)),
            'project_git_status_unchanged':state==(ROOT/'audit/git_before.txt').read_text(encoding='utf-8'),
            'scope_exclusions':'hidden directories, environments, caches and this new output directory'}
    result['passed']=not result['changed_or_missing'] and not result['new_files_in_existing_directories'] and result['project_git_status_unchanged']
    write_json(ROOT/'audit/integrity_result.json',result)
    assert result['passed'],result
    return result


def classify(a,b):
    base_a,base_b=parse_code(a)[0],parse_code(b)[0]
    if not (1<=base_a<=12 and 1<=base_b<=12):
        raise ValueError((a,b))
    count=int(base_a<=7)+int(base_b<=7)
    return {2:'MM',1:'MN',0:'NN'}[count]


def original_functions():
    path=SNAPSHOT/'scripts/evaluate_baselines.py'
    SOURCES.add(path)
    nodes=[n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)
           and n.name in {'delta_e76','aggregate_metrics'}]
    namespace={'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['aggregate_metrics'],namespace['delta_e76']


def measures(pred,true,function):
    values=function(np.asarray(pred,np.float64),np.asarray(true,np.float64))
    return {'n':int(values['count']),'mean_delta_E76':values['delta_e76_mean'],
            'median_delta_E76':values['delta_e76_median'],'p95_delta_E76':values['delta_e76_p95'],
            'lt5_percent':100*values['delta_e76_lt5_ratio'],'MAE_Lab':values['mae_Lab']}


def md(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    if (ROOT / 'audit/integrity_before.json').exists():
        raise SystemExit('Historical report is protected. Rebuild with: python -B scripts/rebuild_report.py groupwise --output reports/recomputed_groupwise')
    for folder in ['results','audit']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    protect()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(6)
    function,delta_e76=original_functions()
    data_path=FORMAL/'comparison/inputs/archived_training_table.csv'
    protocol=read_json(FORMAL/'comparison/protocol.json')
    assert sha(data_path)==protocol['data_sha256']
    data=read_csv(data_path)
    old_path=FORMAL / 'comparison/inputs/formal_cspnet_reference.pt'
    SOURCES.add(old_path)
    old=torch.load(old_path,map_location='cpu',weights_only=False)
    old_metrics=read_json(FORMAL / 'comparison/inputs/formal_cspnet_metrics.json')
    args=old['training_args'].copy()
    assert args['seed']==42 and args['split_seed'] is None
    args.update(lab_csv=str(data_path),train_csv=str(data_path),
                rules_csv=str(FORMAL/'comparison/inputs/rules_0.csv'),
                extra_rules_csv=[str(FORMAL/'comparison/inputs/rules_1.csv')])
    rule_paths=[Path(args['rules_csv']),Path(args['extra_rules_csv'][0])]
    SOURCES.update(rule_paths)
    rules=load_rules(rule_paths)
    splits=trainer._load_record_splits(argparse.Namespace(**args))
    manifest=read_csv(FORMAL/'comparison/split_manifest.csv')
    for label,part in zip(['train','val','test'],splits[:3]):
        assert [r.label for r in part]==manifest[manifest.split==label].sort_values('position').sample_id.tolist()
    assert [len(p) for p in splits[:3]]==[628,134,134]
    all_records={r.label:r for part in splits[:3] for r in part}
    assert len(all_records)==896
    retained_counts={g:sum(classify(r.color_a,r.color_b)==g for r in all_records.values()) for g in GROUPS[:3]}
    assert retained_counts=={'MM':406,'MN':280,'NN':210}
    states=data[~data.Label.str.contains('+',regex=False)].Label.tolist()
    assert len(states)==48
    categories=[]
    for code in states:
        meta=rules[code]
        base=parse_code(code)[0]
        expected=0 if base<=7 else 1
        assert pigment_property(meta['颜料类别'])==expected
        categories.append({'state_id':code,'pigment_class':f'C{base}',
                           'category':'Mineral' if expected==0 else 'Non-mineral',
                           'recorded_category':meta['颜料类别'],'recorded_name':meta['颜料名称']})
    write_csv(ROOT/'audit/pigment_classification.csv',categories)
    for record in all_records.values():
        assert classify(record.color_a,record.color_b)==classify(record.color_b,record.color_a)
    planned=list(itertools.combinations_with_replacement(states,2))
    planned_counts={g:sum(classify(a,b)==g for a,b in planned) for g in GROUPS[:3]}
    assert planned_counts=={'MM':406,'MN':560,'NN':210}
    retained_pairs={tuple(sorted((r.color_a,r.color_b))) for r in all_records.values()}
    excluded=[(a,b) for a,b in planned if tuple(sorted((a,b))) not in retained_pairs]
    assert len(excluded)==280 and all(classify(a,b)=='MN' for a,b in excluded)
    state_coverage=[]
    for code in states:
        if parse_code(code)[0]>7:
            continue
        n=sum(classify(r.color_a,r.color_b)=='MN' and code in (r.color_a,r.color_b) for r in all_records.values())
        state_coverage.append({'mineral_state':code,'recorded_name':rules[code]['颜料名称'],
                               'particle_size_grade':rules[code]['目数'],'planned_MN':20,
                               'retained_MN':n,'excluded_MN':20-n})
    assert sum(r['retained_MN']==0 for r in state_coverage)==14
    assert sum(r['retained_MN']==20 for r in state_coverage)==14
    write_csv(ROOT/'audit/mineral_state_MN_coverage.csv',state_coverage)

    source=FORMAL/'comparison/inputs/formal_cspnet_test_predictions.csv'
    saved=read_csv(source)
    assert len(saved)==134 and saved.label.is_unique
    expected_test={r.label for r in splits[2]}
    assert set(saved.label)==expected_test
    records=[all_records[code] for code in saved.label]
    true=saved[TRUE].to_numpy(float)
    pred=saved[PRED].to_numpy(float)
    np.testing.assert_array_equal(true,np.stack([r.target_lab for r in records]))
    assert saved.color_a.tolist()==[r.color_a for r in records]
    assert saved.color_b.tolist()==[r.color_b for r in records]
    groups=np.array([classify(r.color_a,r.color_b) for r in records])
    groups_n={g:int((groups==g).sum()) for g in GROUPS[:3]}
    assert groups_n=={'MM':56,'MN':51,'NN':27} and sum(groups_n.values())==134
    errors=delta_e76(pred,true)
    assert np.isfinite(errors).all() and (errors>=0).all()
    encoder=PigmentFeatureEncoder.from_dict(old['encoder'])
    scaler=StandardScaler.from_dict(old['target_scaler'])
    fitted=StandardScaler.fit(np.stack([r.target_lab for r in splits[0]]))
    for key in ['mean','std']:
        np.testing.assert_array_equal(getattr(scaler,key),getattr(fitted,key))
    input_scaler=encoder.numeric_scaler.to_dict()
    encoder.fit_numeric_scaler(sorted({c for r in splits[0] for c in [r.color_a,r.color_b]}))
    for key in ['mean','std']:
        np.testing.assert_array_equal(input_scaler[key],getattr(encoder.numeric_scaler,key))
    kwargs={key:old['model_config'][key] for key in ['numeric_dim','pigment_hidden_dim','pigment_output_dim',
                                                   'pair_hidden_dim','dropout','output_dim','head_type','residual_blocks']}
    assert kwargs['numeric_dim']==107 and kwargs['pair_hidden_dim']==128
    model=ResidualSymmetricMixNet(**kwargs)
    model.load_state_dict(old['model_state'],strict=True)
    model.eval()
    inferred=[]
    with torch.no_grad():
        for start in range(0,134,args['batch_size']):
            numeric=np.stack([np.stack([encoder.encode_one(r.color_a)['numeric'],encoder.encode_one(r.color_b)['numeric']])
                              for r in records[start:start+args['batch_size']]])
            inferred.append(scaler.inverse_transform(model({'numeric':torch.from_numpy(numeric)}).numpy()))
    inferred=np.concatenate(inferred)
    max_inference_difference=float(np.abs(inferred-pred).max())
    assert max_inference_difference<=5e-5
    assert abs(float(delta_e76(inferred,true).mean())-float(errors.mean()))<1e-5
    exported=[{'sample_id':r.label,'pigment_1':r.color_a,'pigment_2':r.color_b,'group':groups[i],
               **{f'{axis}_true':float(true[i,j]) for j,axis in enumerate(['L','a','b'])},
               **{f'{axis}_pred':float(pred[i,j]) for j,axis in enumerate(['L','a','b'])},
               'delta_E76':float(errors[i])} for i,r in enumerate(records)]
    write_csv(ROOT/'results/reviewer02_groupwise_test_predictions.csv',exported)
    position=dict(zip(manifest[manifest.split=='test'].sample_id,manifest[manifest.split=='test'].position))
    write_csv(ROOT/'audit/test_alignment.csv',[{'sample_id':r.label,'original_saved_position':i,
               'frozen_manifest_position':int(position[r.label]),'target_difference':0,'group':groups[i]} for i,r in enumerate(records)])

    current_frames,per_seed=[],[]
    for seed in SEEDS:
        folder=FORMAL/f'comparison/runs/cspnet/seed_{seed}'
        SOURCES.add(folder/'best.pt')
        cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        assert cp['training_seed']==seed and cp['data_sha256']==protocol['data_sha256']
        assert cp['model_config']==old['model_config']
        frame=read_csv(folder/'predictions_test.csv').set_index('sample_id')
        assert set(frame.index)==expected_test
        frame=frame.loc[saved.label]
        np.testing.assert_array_equal(frame[TRUE],true)
        assert frame.checkpoint_sha256.eq(sha(folder/'best.pt')).all()
        current_pred=frame[PRED].to_numpy(float)
        current_errors=delta_e76(current_pred,true)
        current_frames.append(current_errors)
        for group in GROUPS:
            mask=np.ones(134,bool) if group=='Overall' else groups==group
            per_seed.append({'seed':seed,'group':group,**measures(current_pred[mask],true[mask],function)})
    current_errors=np.stack(current_frames)
    write_csv(ROOT/'results/current_five_seed_groupwise_per_seed.csv',per_seed)
    old_rows,current_rows,bootstrap_distributions=[],[],{}
    per_seed_frame=pd.DataFrame(per_seed)
    metric_keys=['mean_delta_E76','median_delta_E76','p95_delta_E76','lt5_percent','MAE_Lab']
    for index,group in enumerate(GROUPS):
        mask=np.ones(134,bool) if group=='Overall' else groups==group
        n=int(mask.sum())
        rng=np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED,index]))
        indices=rng.integers(0,n,size=(RESAMPLES,n))
        original_boot=errors[mask][indices].mean(axis=1)
        averaged_errors=current_errors[:,mask].mean(axis=0)
        current_boot=averaged_errors[indices].mean(axis=1)
        bootstrap_distributions['original_'+group]=original_boot
        bootstrap_distributions['current_'+group]=current_boot
        old_lo,old_hi=np.percentile(original_boot,[2.5,97.5],method='linear')
        new_lo,new_hi=np.percentile(current_boot,[2.5,97.5],method='linear')
        old_rows.append({'group':group,**measures(pred[mask],true[mask],function),
                         'bootstrap_mean_ci95_low':float(old_lo),'bootstrap_mean_ci95_high':float(old_hi),
                         'bootstrap_resamples':RESAMPLES,'bootstrap_seed':BOOTSTRAP_SEED})
        subset=per_seed_frame[per_seed_frame.group==group]
        current_rows.append({'group':group,'n':n,'n_training_seeds':5,
                             **{key:float(subset[key].mean()) for key in metric_keys},
                             **{key+'_seed_sd':float(subset[key].std(ddof=1)) for key in metric_keys},
                             'bootstrap_mean_ci95_low':float(new_lo),'bootstrap_mean_ci95_high':float(new_hi)})
    assert abs(sum(r['n']*r['mean_delta_E76'] for r in old_rows[:3])/134-old_rows[-1]['mean_delta_E76'])<1e-12
    assert abs(sum(r['n']*r['mean_delta_E76'] for r in current_rows[:3])/134-current_rows[-1]['mean_delta_E76'])<1e-12
    write_csv(ROOT/'results/reviewer02_groupwise_metrics_long.csv',old_rows)
    write_csv(ROOT/'results/current_five_seed_groupwise_metrics.csv',current_rows)
    np.savez_compressed(ROOT/'audit/bootstrap_mean_distributions.npz',**bootstrap_distributions)
    matrix=[]
    labels=['Test samples','Mean ΔE*ab','Median ΔE*ab','P95 ΔE*ab','ΔE*ab <5 (%)','MAE_Lab','Mean ΔE*ab 95% CI']
    for label,key in zip(labels,['n',*metric_keys,'CI']):
        values={r['group']:(f'[{r["bootstrap_mean_ci95_low"]:.10f}, {r["bootstrap_mean_ci95_high"]:.10f}]'
                           if key=='CI' else r[key]) for r in old_rows}
        matrix.append({'Metric':label,**values})
    write_csv(ROOT/'results/reviewer02_groupwise_metrics.csv',matrix)
    coverage=[]
    for group in GROUPS:
        planned_n=1176 if group=='Overall' else planned_counts[group]
        retained_n=896 if group=='Overall' else retained_counts[group]
        coverage.append({'group':group,'planned':planned_n,'retained':retained_n,'excluded':planned_n-retained_n,
                         'retention_percent':100*retained_n/planned_n,'exclusion_percent':100*(planned_n-retained_n)/planned_n,
                         'share_of_planned_percent':100*planned_n/1176,'share_of_retained_percent':100*retained_n/896,
                         'share_change_percentage_points':100*retained_n/896-100*planned_n/1176})
    write_csv(ROOT/'results/reviewer02_dataset_coverage.csv',coverage)
    consistency=[]
    for key,reference in [('mean_delta_E76',5.20),('median_delta_E76',4.60),('p95_delta_E76',11.44),
                          ('MAE_Lab',2.62),('lt5_percent',56.72)]:
        value=old_rows[-1][key]
        assert abs(value-reference)<=.005
        consistency.append({'metric':key,'recomputed':value,'manuscript_rounded_reference':reference,
                            'difference':value-reference,'consistent_at_reported_precision':True})
    write_csv(ROOT/'audit/manuscript_consistency.csv',consistency)
    write_json(ROOT/'audit/provenance.json',{'primary_checkpoint':relative(old_path),'primary_checkpoint_sha256':sha(old_path),
               'primary_predictions':relative(source),'primary_prediction_policy':'saved original physical Lab predictions; float64 metric recomputation',
               'frozen_data_sha256':sha(data_path),'old_saved_order_equals_current_manifest':saved.label.tolist()==[r.label for r in splits[2]],
               'same_test_id_set_and_targets':True,'max_frozen_checkpoint_inference_component_difference':max_inference_difference,
               'recomputed_original_checkpoint_mean_delta_E76':float(delta_e76(inferred,true).mean()),
               'original_native_float32_mean_delta_E76':old_metrics['test']['delta_e76_mean'],
               'bootstrap_seed':BOOTSTRAP_SEED,'bootstrap_resamples':RESAMPLES,
               'bootstrap_method':'nonparametric percentile bootstrap of test combinations within each reported subset',
               'current_bootstrap_method':'resample unique test IDs, keeping five model errors together, then average; conditional on fixed five fitted models',
               'new_training_calls':0,'new_model_or_split_seeds':0,'original_checkpoint_device_argument':old['training_args']['device'],
               'evaluation_runtime':{'python':sys.version,'torch':torch.__version__,'device':'cpu','threads':6},
               'preparation_exclusion_reason_source':'user-provided preparation history; unavailable reference targets for excluded combinations'})
    SOURCES.update((SNAPSHOT/'src/color_mix').glob('*.py'))
    write_csv(ROOT/'audit/source_manifest.csv',[{'file':relative(p),'sha256':sha(p)} for p in sorted(SOURCES) if p!=ROOT/'audit/integrity_before.json'])
    integrity=protect()
    old_table=md(['Group','n','Mean ΔE*ab','Median','P95','<5 (%)','MAE Lab','Mean 95% bootstrap CI'],
                [[r['group'],r['n'],*[f'{r[k]:.4f}' for k in metric_keys],
                  f'[{r["bootstrap_mean_ci95_low"]:.4f}, {r["bootstrap_mean_ci95_high"]:.4f}]'] for r in old_rows])
    current_table=md(['Group','n','Mean ΔE*ab ± seed SD','Median ± seed SD','P95 ± seed SD','<5 (%) ± seed SD','MAE Lab ± seed SD','Mean 95% sample-bootstrap CI'],
                    [[r['group'],r['n'],*[f'{r[k]:.4f} ± {r[k+"_seed_sd"]:.4f}' for k in metric_keys],
                      f'[{r["bootstrap_mean_ci95_low"]:.4f}, {r["bootstrap_mean_ci95_high"]:.4f}]'] for r in current_rows])
    coverage_table=md(['Group','Planned','Retained','Excluded','Retention (%)','Planned share (%)','Retained share (%)'],
                     [[r['group'],r['planned'],r['retained'],r['excluded'],f'{r["retention_percent"]:.2f}',
                       f'{r["share_of_planned_percent"]:.2f}',f'{r["share_of_retained_percent"]:.2f}'] for r in coverage])
    old_by_group={r['group']:r for r in old_rows}
    new_by_group={r['group']:r for r in current_rows}
    english=('The systematic exclusion of 280 MN combinations reduced MN retention to 50.00% and its dataset share '
             'from 47.62% of the planned design to 31.25% of the retained dataset. The retained dataset contains '
             '406 MM, 280 MN, and 210 NN combinations. Fourteen of the 28 mineral states have no retained MN combinations, '
             'while the other fourteen each have 20. The original held-out set includes 56 MM, 51 MN, and 27 NN combinations. '
             f'For the historical manuscript checkpoint, the corresponding mean CIE 1976 errors were '
             f'{old_by_group["MM"]["mean_delta_E76"]:.4f}, {old_by_group["MN"]["mean_delta_E76"]:.4f}, and '
             f'{old_by_group["NN"]["mean_delta_E76"]:.4f}, with an overall mean of {old_by_group["Overall"]["mean_delta_E76"]:.4f}. '
             f'The current five-seed evaluation yielded group means of {new_by_group["MM"]["mean_delta_E76"]:.4f}, '
             f'{new_by_group["MN"]["mean_delta_E76"]:.4f}, and {new_by_group["NN"]["mean_delta_E76"]:.4f}, respectively, '
             f'and an overall mean of {new_by_group["Overall"]["mean_delta_E76"]:.4f}. These evaluations characterize '
             'prediction under the retained material and preparation conditions. Percentile bootstrap intervals used '
             '10,000 resamples of retained test combinations within each subset. Material pairing and preparation '
             'procedure vary together, so the observed group differences cannot be attributed solely to preparation protocol. '
             'The excluded combinations lack validated reference targets, and their prediction errors and generalization '
             'remain unquantified. Persistent mottling can have artistic textural value in Chinese painting. '
             'The present evaluation addresses visual color reproduction within the dataset colorimetric scope.')
    report='# Reviewer 02 分组评估\n\n'
    report+='## 来源与版本\n\n'
    report+='附件给出的5.20/4.60/11.44/2.62/56.72%对应历史原始checkpoint，因此指定输出文件报告该版本。当前论文采用的5.64五种子版本另存current_five_seed文件，两个版本分别保留。'
    report+='训练入口位于冻结源码src/color_mix/train.py，evaluate与predict流程使用原编码器和目标逆标准化。指标复用scripts/evaluate_baselines.py中的delta_e76及aggregate_metrics。'
    report+='原始权重使用comparison/inputs/formal_cspnet_reference.pt冻结副本，历史预测使用comparison/inputs/formal_cspnet_test_predictions.csv，数据使用comparison/inputs/archived_training_table.csv。'
    report+='原始seed=42、split_seed=None有效回退42，按无序状态对分组划分，628/134/134。本次通过原划分函数恢复并与保存清单逐项比对。\n\n'
    report+='## 数值核验\n\n'
    report+=f'48个状态分类与编号规则核对一致，896个组合的组数量与任务提供数值相符。历史预测和当前清单测试成员与目标相同，历史保存行序不同，导出保留历史顺序并按ID对应。'
    report+=f'重新加载原权重和保存标准化参数后，推理Lab与历史保存预测最大分量差为{max_inference_difference:.8g}，均值复评为{float(delta_e76(inferred,true).mean()):.9f}。'
    report+='主表复算历史保存预测，所有整体指标均与文中两位小数结果吻合。float64复算与原训练器float32汇总的微小差异已记录。原始checkpoint可重新推理复现5.1993，并不意味着已能从头训练复现该结果；新旧训练结果差异的原因仍未解决，本次分组评估不建立两套训练流程的等价性。'
    report+='每个测试样本恰好归入一组，误差均有限且非负；组数量合计134，按样本数量加权的组均值与整体均值一致。\n\n'
    report+='## 历史5.20版本\n\n'+old_table+'\n\n'
    report+='## 当前5.64五种子版本\n\n'+current_table+'\n\n'
    report+='五种子为已有0、1、2、3、42，指标先逐种子计算再取均值，SD为样本SD（ddof=1）。样本bootstrap在134个独特测试ID内进行，每次保留同一ID的五个模型误差，再取平均。'
    report+='因此样本bootstrap区间条件于这五个固定模型，训练种子SD另列。历史表区间条件于单个原始模型。两种区间均采用普通非参数百分位bootstrap、10000次组内有放回抽样、2.5%与97.5%分位数（linear）。'
    report+='bootstrap固定种子为20261117，各组使用SeedSequence([20261117, group_index])。该随机数仅用于统计重采样，模型种子与原划分沿用原记录。\n\n'
    report+='## 数据集覆盖\n\n'+coverage_table+'\n\n'
    report+='计划数量还由48个实测状态的完整无序组合（含自组合）独立核算，缺失的280个组合全部属于MN。28个矿物状态中14个无保留MN组合，另14个各有20个，具体状态与目数在audit/mineral_state_MN_coverage.csv。'
    report+='系统剔除改变了材料状态配对的覆盖范围。制备中持续斑驳或覆盖不均的原因来自任务提供的制备记录说明，当前核验可确认覆盖缺口与分组数量。'
    report+='覆盖率和测试预测误差分别统计，覆盖比例变化不对应相同比例的精度变化。\n\n'
    report+='## 解释与边界\n\n'
    for label,rows in [('历史版本',old_rows),('当前五种子版本',current_rows)]:
        values={r['group']:r['mean_delta_E76'] for r in rows}
        report+=f'{label}保留MN的观察平均误差为{values["MN"]:.4f}，与MM之差为{values["MN"]-values["MM"]:+.4f}，与NN之差为{values["MN"]-values["NN"]:+.4f}。'
    report+='这些是保留测试子集上的描述性差异，材料配对与制备流程共同变化，不能将差异完全归于流程。'
    report+='280个剔除组合缺少经验证参考目标，其预测误差无法由现有测试集量化。未见状态、剔除组合或新流程需要单独验证。'
    report+='中国绘画中的斑驳可具有艺术纹理价值，当前研究聚焦视觉颜色再现与色度表征范围。现有剔除记录不足以判断粗粒组合的颜色重复性。\n\n'
    report+='## 文件保护与复现\n\n'
    report+=f'新增训练次数为0。{integrity["protected_file_count"]}个受保护既有文件校验一致，主项目Git状态与任务开始时一致。该Git仓库原有的修改/未跟踪文件已在audit/git_before.txt记录。'
    report+='本次新文件全部位于本独立目录，未覆盖既有结果。执行命令及清单见README和audit/created_files.csv。\n\n'
    report+='## English interpretation\n\n'+english+'\n'
    (ROOT/'evaluation_report.md').write_text(report,encoding='utf-8')
    (ROOT/'README.md').write_text('# Group-wise CSP-Net evaluation\n\nRun from the workspace root\n\n'
        '```powershell\n.venv/Scripts/python.exe -B reviewer02_groupwise_20261117/scripts/evaluate_groupwise.py\n```\n\n'
        'The primary reviewer02_groupwise files reproduce the historical manuscript checkpoint and saved test predictions '
        '(overall mean about 5.20). The current_five_seed files separately report the currently adopted fixed-partition '
        'five-seed model evaluation (overall mean about 5.64). Both use the same 134 test IDs. Primary output preserves '
        'the original saved prediction order, with ID alignment recorded separately. pigment_1 and pigment_2 are full '
        'state identifiers, and classification uses their C1–C12 base identities verified against the frozen rules.\n\n'
        'results/reviewer02_groupwise_test_predictions.csv contains required per-sample fields. '
        'reviewer02_groupwise_metrics.csv is the requested metric-by-group matrix, and '
        'reviewer02_groupwise_metrics_long.csv retains numeric values and CI bounds. '
        'reviewer02_dataset_coverage.csv describes dataset composition, including percentage-point share changes. '
        'current_five_seed_groupwise_metrics.csv contains per-seed-mean statistics, seed SD and sample-bootstrap CIs. '
        'current_five_seed_groupwise_per_seed.csv retains all five seed-level results.\n\n'
        'Bootstrap uses 10,000 within-subset resamples of retained test combinations with NumPy Generator '
        'SeedSequence([20261117, group_index]). Percentile intervals use linear 2.5/97.5 quantiles. For the current '
        'five fitted models, errors for the same ID are resampled together, with no pooling of 670 rows as '
        'independent test observations. The original model scaler and checkpoint are loaded for independent inference '
        'verification. Native float32 and recomputed float64 differences are recorded in provenance. '
        'Source hashes and before/after file inventories are in audit/. Existing Git changes are recorded without alteration. '
        'All new output is confined to this directory. No manuscript files are written.\n',encoding='utf-8')
    write_json(ROOT/'audit/completion.json',{'original_test_ids_preserved':True,'groups_partition_test_set':True,
               'weighted_mean_verified':True,'bootstrap_resamples':RESAMPLES,'bootstrap_seed':BOOTSTRAP_SEED,
               'checkpoint_and_scalers_verified':True,'manuscript_rounding_checks_passed':True,
               'retained_counts':retained_counts,'test_counts':groups_n,'training_calls':0,
               'source_files_unchanged':integrity['passed']})
    write_csv(ROOT/'audit/created_files.csv',[{'file':p.relative_to(ROOT).as_posix()} for p in sorted(ROOT.rglob('*'))
                                             if p.is_file() and 'cache' not in p.parts])
    print(old_table+'\n\n'+current_table+'\n\n'+coverage_table)


if __name__=='__main__':
    main()
