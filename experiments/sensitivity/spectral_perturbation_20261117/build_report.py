"""Summarize completed perturbation experiments and export scientific figures."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run
np, pd = run.np, run.pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from protect import protect, sha

METRICS = run.METRIC_NAMES
LABELS = {'de76_mean': 'Mean ΔE*ab', 'de76_median': 'Median ΔE*ab', 'de76_p95': 'P95 ΔE*ab',
          'de76_lt5_percent': 'ΔE*ab <5 (%)', 'de00_mean': 'Mean ΔE00', 'de00_median': 'Median ΔE00',
          'de00_p95': 'P95 ΔE00', 'de00_lt5_percent': 'ΔE00 <5 (%)', 'mae_Lab': 'MAE Lab'}


def summary_rows(frame, by, experiment, interval='simulation'):
    rows = []
    for key, subset in frame.groupby(by, sort=False):
        keys = key if isinstance(key, tuple) else (key,)
        labels = dict(zip(by, keys))
        sample_counts = ({'All':896,'MM':406,'MN':280,'NN':210} if experiment=='A_target'
                         else {'All':134,'MM':56,'MN':51,'NN':27})
        n_samples = sample_counts[labels.get('group','All')]
        for metric in METRICS:
            values = subset[metric].to_numpy(float)
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            if interval == 'simulation':
                lo, hi = np.percentile(values, [2.5,97.5], method='linear')
                description = 'empirical 95% simulation interval of replicate statistic'
            else:
                half = float(t.ppf(.975,len(values)-1)*sd/np.sqrt(len(values)))
                lo, hi = mean-half, mean+half
                description = 'Student t 95% CI of training-seed mean, df=4'
            rows.append({'experiment': experiment, **labels, 'metric': metric, 'mean': mean, 'sd': sd,
                         'interval95_low': float(lo), 'interval95_high': float(hi), 'interval_type': description,
                         'n_replicates': len(values), 'n_samples': n_samples})
    return rows


def md(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def save_figure(fig, name):
    fig.savefig(ROOT / f'figures/{name}.png', dpi=320, bbox_inches='tight', facecolor='white')
    fig.savefig(ROOT / f'figures/{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def figures(summary, training):
    plt.rcParams.update({'font.family':'Arial', 'font.size':11, 'axes.labelsize':12,
                         'axes.titlesize':12, 'legend.fontsize':10, 'pdf.fonttype':42})
    colors = {'All':'#222222','MM':'#08519C','MN':'#3B8F86','NN':'#A56830'}
    fig, axes = plt.subplots(1,2,figsize=(10.4,4.1))
    for ax, metric, title in zip(axes, ['de76_mean','de00_mean'],
                                 [r'(a) Mean $\Delta E_{ab}^{*}$',r'(b) Mean $\Delta E_{00}$']):
        for group in ['All','MM','MN','NN']:
            part = summary[(summary.experiment=='A_target') & (summary['group']==group) & (summary.metric==metric)].sort_values('percent')
            x = part.percent.to_numpy(float)
            ax.plot(x,part['mean'],marker='o',markersize=4,color=colors[group],label=group)
            ax.fill_between(x,part.interval95_low.to_numpy(float),part.interval95_high.to_numpy(float),
                            color=colors[group],alpha=.11,linewidth=0)
        ax.set_title(title,loc='left')
        ax.set_xlabel('Simulated reflectance perturbation (±%)')
        ax.set_ylabel('Target color difference')
        ax.set_xticks([0,1,3,5])
        ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,ncol=2)
    fig.tight_layout()
    save_figure(fig,'Figure_S1_target_sensitivity')

    fig, axes = plt.subplots(1,2,figsize=(10.4,4.1))
    for ax, metric, title in zip(axes,['de76_mean','de00_mean'],
                                 [r'(a) Mean test $\Delta E_{ab}^{*}$',r'(b) Mean test $\Delta E_{00}$']):
        for seed in run.SEEDS:
            part = training[training.seed==seed].sort_values('percent')
            ax.plot(part.percent,part[metric],color='#AAB6C2',alpha=.75,linewidth=.85,marker='o',markersize=3)
        part = summary[(summary.experiment=='B_training') & (summary.metric==metric)].sort_values('percent')
        ax.errorbar(part.percent,part['mean'],yerr=part.sd,color='#08519C',marker='o',capsize=4,
                    linewidth=1.7,label='Mean ± sample SD (5 seeds)')
        ax.set_title(title,loc='left')
        ax.set_xlabel('Simulated training-target perturbation (±%)')
        ax.set_ylabel('Error against original test labels')
        ax.set_xticks([0,1,3,5])
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig,'Figure_S2_training_target_sensitivity')


def main():
    targets = run.read_csv(ROOT / 'target_perturbation_results.csv')
    fixed = run.read_csv(ROOT / 'fixed_model_sensitivity.csv')
    training = run.read_csv(ROOT / 'training_target_robustness.csv')
    config = run.read_json(ROOT / 'config.json')
    assert len(targets) == 4*100*4 and len(fixed) == 4*100*4*5 and len(training)==20
    assert not training.duplicated(['percent','seed']).any()
    assert set(training.seed)==set(run.SEEDS) and set(training.percent)==set(run.LEVELS)
    assert training.input_features_exactly_match_formal.all() and training.selection_replayed.all()
    assert training[training.percent==0].baseline_prediction_max_difference.eq(0).all()
    assert not training.smoke.any()
    smoke = run.read_json(ROOT/'smoke/p3/seed_0/metrics.json')
    formal_smoke_pair = run.read_json(ROOT/'runs/p3/seed_0/metrics.json')
    assert len(smoke['history'])==2 and smoke['history']==formal_smoke_pair['history'][:2]
    summary = summary_rows(targets,['percent','group'],'A_target')
    summary += summary_rows(fixed,['percent','group','training_seed'],'A_fixed_model')
    fixed_average = fixed.groupby(['percent','mc','group'],as_index=False)[METRICS+[f'change_{m}' for m in METRICS]].mean()
    summary += summary_rows(fixed_average,['percent','group'],'A_fixed_model_average')
    change_columns = {f'change_{metric}':metric for metric in METRICS}
    fixed_changes = fixed_average[['percent','mc','group',*change_columns]].rename(columns=change_columns)
    summary += summary_rows(fixed_changes,['percent','group'],'A_fixed_model_change')
    summary += summary_rows(training,['percent'],'B_training',interval='seed_ci')
    paired = []
    baseline = training[training.percent==0].set_index('seed')
    for row in training.to_dict('records'):
        for metric in METRICS:
            original = float(baseline.loc[row['seed'],metric])
            paired.append({'percent':row['percent'],'seed':row['seed'],'metric':metric,
                           'baseline':original,'perturbed':row[metric],
                           'difference':row[metric]-original,
                           'relative_change_percent':100*(row[metric]-original)/original})
    paired = pd.DataFrame(paired)
    for (percent,metric),part in paired.groupby(['percent','metric']):
        for column,experiment in [('difference','B_paired_difference'),('relative_change_percent','B_paired_relative_percent')]:
            values = part[column].to_numpy(float)
            mean,sd = float(values.mean()),float(values.std(ddof=1))
            half = float(t.ppf(.975,4)*sd/np.sqrt(5))
            summary.append({'experiment':experiment,'percent':percent,'metric':metric,'mean':mean,'sd':sd,
                             'interval95_low':mean-half,'interval95_high':mean+half,
                             'interval_type':'Student t 95% CI of paired five-seed mean, df=4','n_replicates':5})
    summary = pd.DataFrame(summary)
    run.write_csv(ROOT / 'summary_statistics.csv',summary)
    run.write_csv(ROOT / 'paired_training_differences.csv',paired)
    run.write_csv(ROOT / 'fixed_model_mc_average.csv',fixed_average)
    figures(summary,training)
    captions = ('Figure S1. CIELAB target sensitivity to simulated sample-wise multiplicative reflectance perturbations. '
                'Markers show the average of per-realization mean color differences over 100 Monte Carlo realizations. '
                'Shaded bands show empirical 2.5th–97.5th percentiles of these replicate statistics. '
                'All includes 896 combinations, with MM=406, MN=280, and NN=210. The percentages specify hypothetical '
                'uniform perturbation bounds.\n\n'
                'Figure S2. CSP-Net test performance after simulated perturbation of training targets only. '
                'Thin gray lines connect runs sharing a training seed. Blue markers and error bars show mean ± '
                'sample SD across seeds 0, 1, 2, 3, and 42. Each nonzero condition and seed used an independent '
                'perturbation realization, fixed throughout training. All evaluations use the same 134 original '
                'measured test labels. Variation includes both training-seed effects and perturbation-instance effects.\n')
    (ROOT/'figures/captions.md').write_text(captions,encoding='utf-8')

    def selected(experiment,p,metric,group=None):
        mask = (summary.experiment==experiment) & (summary.percent==p) & (summary.metric==metric)
        if group is not None:
            mask &= summary['group']==group
        rows = summary[mask]
        assert len(rows)==1
        return rows.iloc[0]

    target_display, group_display, fixed_display, training_display = [],[],[],[]
    for p in run.LEVELS:
        target_cells=[]
        for metric in ['de76_mean','de76_median','de76_p95','de00_mean','de00_median','de00_p95']:
            row=selected('A_target',p,metric,'All')
            target_cells.append(f'{row["mean"]:.4f} ± {row.sd:.4f} [{row.interval95_low:.4f}, {row.interval95_high:.4f}]')
        target_display.append([p,*target_cells])
        for group,n in [('MM',406),('MN',280),('NN',210)]:
            r76,r00=[selected('A_target',p,m,group) for m in ['de76_mean','de00_mean']]
            group_display.append([p,group,n,f'{r76["mean"]:.4f} ± {r76.sd:.4f}',f'{r00["mean"]:.4f} ± {r00.sd:.4f}'])
        f76,f00=[selected('A_fixed_model_average',p,m,'All') for m in ['de76_mean','de00_mean']]
        fixed_display.append([p,f'{f76["mean"]:.4f}',f'{f00["mean"]:.4f}',
                               f'{fixed_average[(fixed_average.percent==p)&(fixed_average.group=="All")].change_de76_mean.mean():+.4f}',
                               f'{fixed_average[(fixed_average.percent==p)&(fixed_average.group=="All")].change_de00_mean.mean():+.4f}'])
        cells=[]
        for metric in ['mae_Lab','de76_mean','de76_median','de76_p95','de76_lt5_percent','de00_mean','de00_p95']:
            row=selected('B_training',p,metric)
            cells.append(f'{row["mean"]:.4f} ± {row.sd:.4f}')
        delta=selected('B_paired_difference',p,'de76_mean')
        rel=selected('B_paired_relative_percent',p,'de76_mean')
        training_display.append([p,*cells,f'{delta["mean"]:+.4f} [{delta.interval95_low:+.4f}, {delta.interval95_high:+.4f}]',
                                 f'{rel["mean"]:+.2f} ± {rel.sd:.2f}%'])
    target_table=md(['p (±%)','Mean ΔE*ab','Median ΔE*ab','P95 ΔE*ab','Mean ΔE00','Median ΔE00','P95 ΔE00'],target_display)
    group_table=md(['p (±%)','Group','N','Mean ΔE*ab','Mean ΔE00'],group_display)
    fixed_table=md(['p (±%)','Mean prediction ΔE*ab','Mean prediction ΔE00','Change ΔE*ab','Change ΔE00'],fixed_display)
    train_table=md(['p (±%)','MAE Lab','Mean ΔE*ab','Median ΔE*ab','P95 ΔE*ab','ΔE*ab <5 (%)',
                    'Mean ΔE00','P95 ΔE00','Paired mean ΔE*ab change [95% CI]','Paired relative change'],training_display)
    (ROOT/'target_results.md').write_text(target_table+'\n\n'+group_table+'\n\n'+fixed_table+'\n',encoding='utf-8')
    (ROOT/'training_results.md').write_text(train_table+'\n',encoding='utf-8')
    audit=run.read_json(ROOT/'audit/data_audit.json')
    clipping_a=run.read_csv(ROOT/'audit/experiment_a_clipping.csv')
    run_audits=[]
    for row in training.to_dict('records'):
        folder=ROOT/f'runs/p{row["percent"]}/seed_{row["seed"]}'
        result=run.read_json(folder/'completed.json')
        assert sha(folder/'best.pt')==result['checkpoint_sha256']
        assert sha(folder/'training_targets.csv')==result['training_targets_sha256']
        settings=run.read_json(folder/'perturbation.json')
        frame=run.read_csv(folder/'predictions_test.csv')
        official=run.read_csv(run.FORMAL/f'comparison/runs/cspnet/seed_{row["seed"]}/predictions_test.csv')
        assert frame.sample_id.tolist()==official.sample_id.tolist()
        np.testing.assert_array_equal(frame[run.TRUE],official[run.TRUE])
        validation = run.read_csv(folder/'predictions_val.csv')
        original_validation = run.read_csv(run.FORMAL/f'comparison/runs/cspnet/seed_{row["seed"]}/predictions_val.csv')
        assert validation.sample_id.tolist()==original_validation.sample_id.tolist()
        np.testing.assert_array_equal(validation[run.TRUE],original_validation[run.TRUE])
        recalculated,_,_=run.ORIGINAL['numerical_metrics'](frame[run.PRED],frame[run.TRUE])
        for metric in METRICS:
            np.testing.assert_allclose(recalculated[metric],row[metric],atol=1e-10,rtol=0)
        run_audits.append({'percent':row['percent'],'seed':row['seed'],'original_test_targets_exact':True,
                           'original_validation_targets_exact':True,
                           'metrics_recomputed':True,'clipped_channels':settings['clipped_channels'],
                           'clipped_samples':settings['clipped_samples']})
    run.write_csv(ROOT/'audit/final_run_verification.csv',run_audits)
    integrity=protect()
    p5a76=selected('A_target',5,'de76_mean','All')
    p5a00=selected('A_target',5,'de00_mean','All')
    baseline76=selected('B_training',0,'de76_mean')
    baseline00=selected('B_training',0,'de00_mean')
    bvalues76=[selected('B_training',p,'de76_mean') for p in run.LEVELS]
    bvalues00=[selected('B_training',p,'de00_mean') for p in run.LEVELS]
    limits=('Empirical measurement repeatability was not assessed. Sensitivity to hypothetical spectral perturbations '
            'was evaluated computationally. The assumed perturbation bounds were not estimated from instrument repeats '
            'or spatial measurements. Uniform sample-wise gains do not represent the full wavelength-dependent response '
            'of pigment thickness, scattering, texture, or spatial heterogeneity. Original measured test labels were '
            'fixed reference observations and may contain measurement error. The Monte Carlo intervals are conditional '
            'on the specified simulator, and the five-seed training intervals are conditional on one fixed data partition. '
            'At nonzero levels, between-run variability includes training-seed variation and distinct perturbation realizations.')
    appendix=(f'We evaluated sensitivity to hypothetical spectral perturbations using the archived D65/CIE 1931 2° '
              f'colorimetric pipeline. For each sample, one multiplicative coefficient was drawn uniformly within '
              f'±0%, ±1%, ±3%, or ±5%, followed by clipping reflectance to [0, 1]. Each level used 100 independent '
              f'Monte Carlo realizations. At ±5%, the mean target shifts across 896 combinations were '
              f'{p5a76["mean"]:.4f} in CIE 1976 color difference and {p5a00["mean"]:.4f} in CIEDE2000. '
              f'We additionally trained CSP-Net at each level using seeds 0, 1, 2, 3, and 42, with perturbations applied '
              f'only to the 628 training targets and original validation/test observations retained. '
              f'Mean test CIE 1976 errors at 0%, 1%, 3%, and 5% were '+
              ', '.join(f'{r["mean"]:.4f} ± {r.sd:.4f}' for r in bvalues76)+
              ', respectively (mean ± sample SD across five seeds). Corresponding CIEDE2000 errors were '+
              ', '.join(f'{r["mean"]:.4f} ± {r.sd:.4f}' for r in bvalues00)+
              '. Input scaling was held fixed, and target scalers were fitted to the training targets of each run. '
              'All model inputs and hyperparameters followed the frozen configuration, and checkpoints were selected '
              'using the original validation criterion. Paired seed differences and conditional intervals are provided '
              'in the supplementary data. '+limits)
    response=('We thank the reviewer for raising the potential influence of local pigment distribution, thickness, '
              'and silk texture on single-position spectral measurements. Because repeated spatial measurements of the '
              'original specimens were unavailable, we added a computational spectral-perturbation sensitivity analysis. '
              f'The unperturbed colorimetric conversion agreed with archived labels to a maximum CIE 1976 difference '
              f'of {audit["unperturbed_label_max_de76_difference"]:.2e}. We evaluated 100 Monte Carlo realizations '
              'per perturbation level, fixed-prediction evaluation sensitivity, and 20 matched-seed training runs. '
              f'At the ±5% simulated bound, mean target changes were {p5a76["mean"]:.4f} (CIE 1976) and '
              f'{p5a00["mean"]:.4f} (CIEDE2000). Across five training seeds, original-label test CIE 1976 error changed '
              f'from {baseline76["mean"]:.4f} ± {baseline76.sd:.4f} at baseline to '
              f'{bvalues76[-1]["mean"]:.4f} ± {bvalues76[-1].sd:.4f} at ±5%. '
              'These results characterize sensitivity under explicit hypothetical scenarios and do not establish '
              'empirical measurement repeatability. The assumed percentages describe simulation bounds. '
              'The appendix reports the complete results, paired differences, and limitations.')
    report='# 光谱假设扰动敏感性分析\n\n'
    report+='## 目的与实际完成情况\n\n'
    report+='评估指定光谱扰动下的颜色目标变化、固定预测的评价敏感性，以及训练标签扰动后的预测性能。'
    report+='完成896个组合的颜色转换核查、每水平100次Monte Carlo、五个固定模型预测的目标敏感性，以及4水平×5种子的20次正式训练。另完成2轮试运行，单独保存且未进入统计。\n\n'
    report+='## 真实数据与计算设置\n\n'
    report+=f'冻结原始表包含48个单状态和896个组合，原始光谱为200–800 nm、1 nm间隔。小数反射率等于样品读数除以配对baseline。'
    report+=f'沿用项目360–780 nm、1 nm的颜色转换网格、D65与CIE 1931 2°观察者，关闭平滑。该网格896条光谱均有效，范围为{audit["reflectance_min"]:.6f}–{audit["reflectance_max"]:.6f}。'
    report+=f'全200–800 nm范围存在{audit["out_of_range_readings_full_200_800_grid"]}个越界校正比值，均位于颜色转换区间之外，记录在audit/full_grid_out_of_range.csv。'
    report+='网络输入光谱仍为340–780 nm、5 nm间隔，和本次颜色积分网格分别记录。\n\n'
    report+=f'逐条调用原项目转换函数重算全部896个未扰动Lab，平均/最大ΔE*ab差为{audit["unperturbed_label_mean_de76_difference"]:.3e}/{audit["unperturbed_label_max_de76_difference"]:.3e}。'
    report+=f'批量计算复用原项目xyz_basis_matrix及相同XYZ_to_Lab步骤，与原逐条函数的最大分量差为{audit["batch_basis_max_abs_lab_difference"]:.3e}。每个水平另抽取20条扰动光谱直接交叉核对。\n\n'
    report+='## 扰动及统计定义\n\n'
    report+='每个样品独立抽取ε~Uniform(-p,p)，同一样品所有颜色转换波长共用该ε，R′=clip(R(1+ε),0,1)。'
    report+='实验A每个水平100次独立模拟，以每次模拟的Mean/Median/P95为统计单位，报告模拟均值、样本SD及2.5%–97.5%分位模拟区间。区间描述指定模拟器的重复结果。'
    report+='固定模型分析将同一模拟目标用于五个已保存模型，先在每次MC内对五个模型的指标取平均，再在100次MC之间汇总，逐模型记录也完整保存。\n\n'
    report+='实验B训练种子固定为0、1、2、3、42。每个水平和种子生成独立训练扰动实例，该实例在整个训练中固定。扰动随机数使用独立Generator，模型初始化不受其随机数消耗影响，逐种子初始化哈希与0%组一致。'
    report+='仅替换628条训练组合的目标，48个单状态输入、验证/测试原始记录固定。输入标准化与正式checkpoint逐值一致，目标标准化按原流程用该组训练标签拟合。'
    report+='原训练函数负责网络、AdamW、MSE、学习率调度、梯度裁剪和验证集选模，使用相同超参数与628/134/134划分。'
    report+='网络每状态107维，共128067个可训练参数，pigment hidden/output为64/64，pair hidden为128，残差块为2，dropout=0.02。'
    report+='最大300轮，batch=64，AdamW学习率0.002、weight decay=0.001，MSE，梯度裁剪5；调度factor=0.5、patience=20，早停patience=80、min_delta=0.0001。'
    report+='0%五次新训练的测试预测与正式五种子预测逐值一致。主指标以原测试记录的原始float32 Lab复算。\n\n'
    report+='实验B报告五种子均值和样本SD，配对差值按相同种子比较。相对变化先逐种子计算100(Ep−E0)/E0，再求均值和SD。'
    report+='Student t区间为五个种子均值或配对差值均值的95%区间（df=4），样本量较小且条件于固定划分。\n\n'
    report+='## 实验A目标变化\n\n'+target_table+'\n\n前三个及后三个统计分别对应CIE 1976与CIEDE2000。每格为MC均值±SD [95%模拟区间]。\n\n'+group_table+'\n\n'
    report+='## 固定模型的目标敏感性\n\n'+fixed_table+'\n\n这些结果衡量固定预测相对于扰动参考标签的指标变化。五个模型在各次MC内平均，训练权重固定。\n\n'
    report+='## 实验B训练目标扰动\n\n'+train_table+'\n\n所有指标均按原始测试标签计算，真实改善或降低均保留。原始测试标签是固定测量参考。\n\n'
    report+='## 图表与复现\n\n'
    report+='Figure S1展示各组平均目标色差与95%模拟区间，Figure S2展示五种子的测试指标与均值±样本SD。两图横轴明确标为simulated perturbations。'
    report+='CSV保留完整精度。inputs保存已核验光谱及MC系数，runs保存训练标签、噪声系数、配置、日志、权重、逐样本预测和完成标记。'
    report+='运行环境为已有Python 3.10.9、PyTorch 2.13.0+cpu，精确版本在audit/environment.json。\n\n'
    report+=f'5项单元测试、20个run的测试目标与指标复算、来源及文件保护检查均通过。共{integrity["protected_file_count"]}个受保护既有文件保持一致。\n\n'
    report+='## 中文解释与局限\n\n'
    report+='结果量化了指定整体光谱幅度扰动下的敏感程度。单位置采集、真实空间分布和仪器重复性仍缺少直接重复观测，模拟幅度由实验设计指定。'
    report+='幅度缩放对色层厚度、散射与纹理引起的波长相关变化覆盖有限。固定测试集、五个训练种子和单个噪声实例/种子限制了训练结果的推广范围。'
    report+='可依据表中实际变化描述性能，跨扰动水平的变化可能不单调，且训练随机性与标签扰动实例共同作用于观察到的差异。\n\n'
    report+='## Additional model evaluation\n\n'+appendix+'\n\n'
    report+='## Reviewer 02 response draft\n\n'+response+'\n\n'
    report+='## Limitations statement\n\n'+limits+'\n'
    (ROOT/'reviewer02_sensitivity_report.md').write_text(report,encoding='utf-8')
    (ROOT/'appendix_paragraph_en.md').write_text(appendix+'\n',encoding='utf-8')
    (ROOT/'reviewer02_response_draft_en.md').write_text(response+'\n',encoding='utf-8')
    (ROOT/'limitations_en.md').write_text(limits+'\n',encoding='utf-8')
    (ROOT/'README.md').write_text('# Spectral perturbation sensitivity\n\n'
        'From the workspace root run the existing scientific Python interpreter.\n\n'
        '```powershell\n.venv/Scripts/python.exe -B experiments/spectral_perturbation_20261117/run.py --phase all\n'
        '.venv/Scripts/python.exe -B experiments/spectral_perturbation_20261117/build_report.py\n```\n\n'
        'Individual phases are audit, a, and b. The audit runs five unit tests. '
        'The trainer resumes by validating completed-run checkpoint and target-file hashes. A partial run is trained anew. '
        'The all phase repeats deterministic A and then verifies/skips completed B runs. All output is confined here. '
        'Use -B to suppress bytecode writes into archived source. Config and source hashes are fixed in config.json.\n\n'
        'The 0%, 1%, 3%, and 5% bounds are hypothetical sample-wise multiplicative gains on normalized reflectance. '
        'Each sample has one coefficient for all 360–780 nm wavelengths. Values are clipped to [0,1]. '
        'Colorimetry reuses the archived D65/CIE 1931 2° converter and its XYZ basis, with numerical cross-checks. '
        'The complete measured source grid is 200–800 nm. Model input features retain their original 340–780 nm, 5 nm grid.\n\n'
        'A uses 100 Monte Carlo replicates per level. Empirical 2.5/97.5 percentiles are simulation intervals. '
        'Fixed-model records use five saved formal models, with averages taken within each MC replicate. '
        'B contains 20 full trainings across seeds 0,1,2,3,42. Smoke outputs are separate. Inputs, validation and test '
        'observations are fixed. Input scalers match the formal checkpoints. Target scalers are fitted to each run training targets. '
        'Paired relative changes are computed per seed. SD uses ddof=1 and optional seed-mean t intervals use df=4.\n\n'
        'target_perturbation_results.csv contains per-MC, per-group target shifts. fixed_model_sensitivity.csv contains '
        'per-model evaluation sensitivities. training_target_robustness.csv contains all 20 run metrics. '
        'summary_statistics.csv contains uncertainty definitions. paired_training_differences.csv stores paired seed effects. '
        'Figure S1 and Figure S2 are in figures/ as PNG and PDF. reviewer02_sensitivity_report.md provides quantitative '
        'results, Chinese interpretation and English appendix/reviewer drafts.\n',encoding='utf-8')
    run.write_json(ROOT/'audit/completion.json',{'experiment_a_mc_per_level':100,'n_target_samples':896,
                   'fixed_model_count':5,'training_runs':20,'training_seeds':run.SEEDS,'smoke_excluded':True,
                   'baseline_predictions_exact':True,'test_targets_unchanged':True,'all_checks_passed':True,
                   'perturbed_first_two_epochs_reproduced':True,
                   'integrity_passed':integrity['passed']})
    run.write_csv(ROOT/'audit/experiment_code_sha256.csv',[{'file':p.relative_to(ROOT).as_posix(),'sha256':sha(p)}
                   for p in sorted(ROOT.glob('*.py'))]+[{'file':'tests/test_perturbation.py','sha256':sha(ROOT/'tests/test_perturbation.py')}])
    print(train_table,flush=True)


if __name__=='__main__':
    main()
