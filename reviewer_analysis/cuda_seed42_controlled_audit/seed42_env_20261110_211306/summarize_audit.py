"""Summarize observed conditions without attributing the original CUDA gap."""
import argparse,csv,hashlib,json,shutil,zipfile
from pathlib import Path


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('bundle',type=Path)
    b=parser.parse_args().bundle.resolve();workspace=b.parents[3]
    formal=read(b/'inputs/formal_cspnet_metrics.json')
    previous=read(b/'inputs/cpu_batch_seed42_original_result.json')
    new=read(b/'runs/cpu_torch213_repeat/original_function_result.json')
    alternative=read(b/'runs/cpu_torch291_control/original_function_result.json')
    assert new['history']==previous['history'] and new['test']==previous['test'] and new['val']==previous['val']
    ia=read(b/'runs/cpu_torch213_repeat/instrumentation.json');ib=read(b/'runs/cpu_torch291_control/instrumentation.json')
    assert ia['initial_parameter_hashes']==ib['initial_parameter_hashes']
    assert ia['first_training_batch']==ib['first_training_batch']
    assert ia['optimizer_defaults']==ib['optimizer_defaults']
    packages=read(b/'non_torch_package_comparison.json')
    assert all(r['all_compared_bytes_identical'] for r in packages.values())
    rows=[]
    for label,result,environment in [('old_formal',formal,'original collaborator CUDA environment; versions unknown'),
                                    ('previous_cpu_batch',previous,'PyTorch 2.13.0+cpu'),
                                    ('cpu_torch213_repeat',new,'PyTorch 2.13.0+cpu'),
                                    ('cpu_torch291_control',alternative,'PyTorch 2.9.1+cpu')]:
        rows.append({'run':label,'role':'training_run','environment':environment,'best_epoch':result['best_epoch'],
                     'trained_epochs':len(result['history']),'val_mean_de76':result['val']['delta_e76_mean'],
                     'test_mean_de76':result['test']['delta_e76_mean'],'test_median_de76':result['test']['delta_e76_median'],
                     'test_p95_de76':result['test']['delta_e76_p95'],'precision':'original trainer float32 aggregation'})
    write_csv(b/'training_run_comparison.csv',rows)
    frozen=[]
    for label in ['cpu_torch213_repeat','cpu_torch291_control']:
        for r in read(b/'runs'/label/'frozen_formal_evaluation.json'):frozen.append({'environment':label,**r})
    write_csv(b/'frozen_formal_checkpoint_comparison.csv',frozen)
    differences=[]
    for label,reference,candidate in [('repeat_vs_cpu_batch',previous,new),('torch291_vs_torch213',new,alternative),('torch213_vs_old_formal',formal,new)]:
        for x,y in zip(reference['history'],candidate['history']):
            for metric,old_value,new_value in [('train_mse_normalized',x['train_mse_normalized'],y['train_mse_normalized']),
                                              ('val_mean_de76',x['val']['delta_e76_mean'],y['val']['delta_e76_mean']),('lr',x['lr'],y['lr'])]:
                differences.append({'comparison':label,'epoch':x['epoch'],'metric':metric,'reference':old_value,
                                    'candidate':new_value,'candidate_minus_reference':new_value-old_value})
    write_csv(b/'per_epoch_differences.csv',differences)
    aggregate=[]
    for label in sorted({r['comparison'] for r in differences}):
        for metric in ['train_mse_normalized','val_mean_de76','lr']:
            values=[r for r in differences if r['comparison']==label and r['metric']==metric]
            changed=[r for r in values if r['candidate_minus_reference']!=0]
            aggregate.append({'comparison':label,'metric':metric,'common_epochs':len(values),'different_epochs':len(changed),
                              'first_different_epoch':changed[0]['epoch'] if changed else '',
                              'max_absolute_difference':max(abs(r['candidate_minus_reference']) for r in values)})
    write_csv(b/'trajectory_difference_summary.csv',aggregate)
    protected=read(b/'protected_original_files_sha256.json')
    changed=[p for p,h in protected.items() if sha(workspace/p)!=h]
    assert not changed,changed
    assert all(sha(b/p)==h for p,h in read(b/'input_source_hashes.json').items())
    status={'original_cuda_training_replayed':False,'reason':'User confirms original training was on a collaborator computer; original environment not accessible or version-locked locally',
            'local_cuda_torch_available':False,'local_gpu':'RTX 2060','new_cpu_diagnostic_trainings':2,
            'cpu213_history_and_final_metrics_exactly_match_previous_cpu_batch':True,
            'initial_parameters_and_first_training_batch_match_across_cpu_builds':True,
            'adamw_defaults_match_across_cpu_builds':True,'non_torch_compared_package_files_identical':True,
            'shared_tqdm_source':'vendor/tqdm, identical code in both diagnostic runs; version strings come from installed dist metadata',
            'frozen_formal_checkpoint_evaluated_on_both_cpu_builds':True,'protected_original_files':len(protected),
            'all_original_files_unchanged':True,'input_and_source_hashes_verified':True,
            'inference':'CPU software-build sensitivity observed; original CUDA-vs-CPU training gap is not causally isolated'}
    (b/'verification.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    table=['| Run | Best epoch | Trained epochs | Test mean ΔE76 |','|---|---:|---:|---:|']
    table += [f"| {r['run']} | {r['best_epoch']} | {r['trained_epochs']} | {r['test_mean_de76']:.9f} |" for r in rows]
    lines=['# seed=42 受控复核：原 CUDA 环境待复跑','',
           '**原 CUDA 训练尚未复核；本次不能认定原始结果与CPU批次的差异来自GPU/CPU。**','',
           '用户已确认原始训练由另一位同学在不同环境完成。本机GPU为RTX 2060；两个已有Python环境的PyTorch分别为2.13.0+cpu和2.9.1+cpu，cuda_build均为null。没有安装或更新任何依赖。',
           '原checkpoint的training_args仅记录device="cuda"，没有Python/PyTorch/CUDA/cuDNN版本、GPU型号及确定性/TF32设置。requirements.txt只有torch>=2.1等下限，无法恢复原运行环境。checkpoint zip中的version=3是文件格式信息，不用来推断PyTorch版本。','',
           '## 已完成的诊断训练','',*table,'',
           '两次新训练均使用归档正式代码、相同归档数据及其哈希、原始训练参数、seed=42和原split_seed=None（有效42），628/134/134；仅验证平均ΔE76选权重。没有根据结果重新挑选模型。',
           'PyTorch 2.13.0 CPU复跑与已保存CPU批次的全部132轮history及最终验证/测试字典完全一致；这是同seed复现检查，不计为新的独立seed。',
           '同机2.9.1 CPU对照的初始化参数、第一批训练张量和AdamW默认参数与2.13.0一致。NumPy/Pandas/Colour/SciPy及其所比对的Python/二进制文件逐字节相同。两次均加载相同vendor/tqdm源码；其__version__字符串根据环境的发行元数据分别显示4.68.4/4.67.3，并不表示加载了不同进度条源码。',
           '这组结果表明当前CPU软件构建条件也能影响训练数值轨迹，但不能据此分解或解释旧CUDA结果与新CPU结果之间的全部差异。PyTorch构建含底层数值库，不能将观察结果进一步归因于某一个算子或算法。','',
           '## 冻结原始权重的推理核验','',
           '原始checkpoint SHA-256：c34e54ba6169dfd0583436a9b9c27da510d8a51f7f40f3578de2a2ad15234494。冻结权重、不训练、不重新选模型，在两个CPU构建上分别评价。','',
           '| CPU构建 | 冻结原权重：测试mean ΔE76 | 测试Lab与正式保存预测的最大绝对差 |','|---|---:|---:|']
    lines += [f"| {r['environment']} | {r['mean_de76']:.9f} | {r['max_abs_lab_difference_from_formal_saved_predictions']:.9g} |" for r in frozen if r['split']=='test']
    lines += ['', '冻结原权重的结果均约为5.199317，与旧保存预测约5.199316一致到所报精度。它核验了当前归档数据/特征/权重的推理结果，不能证明重新训练过程已复现。训练表为float32、补充指标统一float64；正式训练函数原float32结果另列，未混合运行。','',
              '## 尚未控制的原始条件','',
              '原始Python/PyTorch发行构建、CUDA/cuDNN/驱动、GPU型号、CPU线程数、确定性/TF32/环境变量、当时实际代码commit及源码哈希仍缺少完整原始记录。checkpoint保存了配置与权重，但没有当时的初始参数/RNG和首批训练张量，不能把当前对照当作这些条件已相同。',
              '归档源码与本次使用的源码快照哈希一致；其与历史实际执行源码的不可变对应关系，仍需原训练同学确认。','',
              '## 源码证据','',
              '- color-dataset/src/color_mix/train.py:20–24 设置seed；419–438 划分seed回退；502 训练入口设seed。',
              '- 同文件626–631 AdamW/scheduler/MSE；683–708 仅验证ΔE76选择；713–717 早停及加载最佳权重；810 保存training_args。',
              '- color-dataset/requirements.txt:1–6、pyproject.toml:9–17 仅依赖下限，没有原CUDA环境锁文件。',
              '- inputs/formal_cspnet_reference.pt 的training_args、model_config、best_epoch为二进制证据，无文本行号；原training history见inputs/formal_cspnet_metrics.json。','',
              '## 下一步','',
              '请原训练同学在原解释器运行ORIGINAL_ENVIRONMENT_RUN.md中的命令，回传runs/original_cuda_seed42/整个目录。复核脚本不会CPU回退、安装依赖、修改原项目或按测试选择模型；会保存实际环境、训练配置、初始参数/首批张量证据、原始逐轮记录、最佳权重及最终Lab预测。原CUDA结果回来之前，结论维持为“原因未完全确定”。']
    (b/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    english=('A controlled audit confirmed exact reproduction of the saved seed-42 CPU training history and final metrics under PyTorch 2.13.0+cpu (mean test ΔE76=5.712732). '
             'A separate same-machine seed-42 run under PyTorch 2.9.1+cpu yielded 5.738210, despite identical initial parameters, first training batch and AdamW defaults. '
             'Evaluating the frozen original checkpoint under both CPU builds yielded approximately 5.199317, consistent with the original saved predictions. '
             'These findings distinguish inference verification from from-scratch training reproducibility and show sensitivity to CPU software-build conditions. '
             'The original CUDA experiment was performed on a collaborator’s computer, and its complete runtime has not yet been recovered or rerun. '
             'We therefore do not attribute the discrepancy between the original and supplementary experiments solely to GPU versus CPU execution. ')
    (b/'MANUSCRIPT_NOTE_EN.md').write_text(english+'\n',encoding='utf-8')
    print(json.dumps(status,indent=2))


if __name__=='__main__':main()
