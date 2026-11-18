"""Create scientific tables, figures and documentation from completed evaluations."""
import json
import os
from pathlib import Path
import sys
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
(OUT/'cache/matplotlib').mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'cache/matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0,str(OUT))
from run import NAMES, METRICS, OFFICIAL, INPUT, WORK, inventory, git_status, sha, metrics, write_json


def row(summary,model,metric):
    return summary[(summary.model==model)&(summary.metric==metric)].iloc[0]


def table_markdown(frame,columns):
    headers='| '+' | '.join(columns)+' |\n'
    separator='| '+' | '.join(['---']*len(columns))+' |\n'
    return headers+separator+'\n'.join('| '+' | '.join(str(record[c]) for c in columns)+' |' for record in frame.to_dict('records'))+'\n'


def save(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    audit=json.loads((OUT/'audit/data_audit.json').read_text(encoding='utf-8'))
    summary=pd.read_csv(OUT/'summaries/comparison_with_official.csv')
    groups=pd.read_csv(OUT/'summaries/group_metrics.csv')
    per_seed=pd.read_csv(OUT/'summaries/per_seed_metrics.csv')
    reference=None
    for seed in [0,1,2,3,42]:
        for method,filename in [('simplified_km','predictions.csv'),('reflectance_mean','reflectance_mean_predictions.csv')]:
            frame=pd.read_csv(OUT/f'runs/seed_{seed}'/filename,float_precision='round_trip')
            actual=metrics(frame)
            recorded=per_seed[(per_seed.model==method)&(per_seed.seed==seed)].iloc[0]
            for metric in METRICS:
                assert abs(actual[metric]-recorded[metric])<1e-9
            if method=='simplified_km':
                if reference is None:
                    reference=frame[['sample_id','pred_L','pred_a','pred_b']]
                pd.testing.assert_frame_equal(frame[['sample_id','pred_L','pred_a','pred_b']],reference)
    order=['cspnet','optical_only_symmetric_mlp','non_symmetric_concat_mlp','cielab_arithmetic_mean','simplified_km','reflectance_mean']
    comparison_rows=[]
    for model in order:
        record={'Model':NAMES[model],'Test n':134}
        for metric,label in [('de76_mean','Mean ΔE76'),('de76_median','Median ΔE76'),('de76_p95','P95 ΔE76'),
                             ('de76_lt5_percent','ΔE76 below 5 (%)'),('de00_mean','Mean ΔE00'),('mae_Lab','MAE Lab')]:
            value=row(summary,model,metric)
            record[label]=f'{value["mean"]:.3f} ± {value.sample_sd:.3f}' if model in order[:3] else f'{value["mean"]:.3f}'
        comparison_rows.append(record)
    comparison_frame=pd.DataFrame(comparison_rows)
    comparison_frame.to_csv(OUT/'summaries/paper_comparison_table.csv',index=False,encoding='utf-8-sig')
    group_rows=[]
    for label in ['MM','MN','NN']:
        part=groups[(groups.model=='simplified_km')&(groups.group==label)].set_index('metric')
        group_rows.append({'Group':label,'n':int(part.loc['de76_mean','n_per_seed']),
                          **{metric:f'{part.loc[metric,"mean"]:.3f}' for metric in ['de76_mean','de76_median','de76_p95','de00_mean','de00_median']}})
    group_frame=pd.DataFrame(group_rows)
    group_frame.to_csv(OUT/'summaries/paper_group_table.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(9,4.8))
    positions=np.arange(len(order))
    values=np.array([row(summary,m,'de76_mean')['mean'] for m in order])
    colors=['#397C8C']*3+['#777777','#A66528','#B5A08A']
    ax.barh(positions,values,color=colors)
    ax.errorbar(values[:3],positions[:3],xerr=[row(summary,m,'de76_mean').sample_sd for m in order[:3]],
                fmt='none',ecolor='black',capsize=3)
    ax.set_yticks(positions,[NAMES[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlabel(r'Mean $\Delta E_{ab}^{\ast}$')
    ax.spines[['top','right']].set_visible(False)
    save(fig,'overall_comparison')
    fig,ax=plt.subplots(figsize=(6.8,4))
    positions=np.arange(3)
    for shift,model,color in [(-.25,'cspnet','#397C8C'),(0,'simplified_km','#A66528'),(.25,'reflectance_mean','#B5A08A')]:
        values=[groups[(groups.model==model)&(groups.group==g)&(groups.metric=='de76_mean')]['mean'].iloc[0] for g in ['MM','MN','NN']]
        ax.bar(positions+shift,values,width=.24,color=color,label=NAMES[model])
    ax.set_xticks(positions,['MM (n=56)','MN (n=51)','NN (n=27)'])
    ax.set_ylabel(r'Mean $\Delta E_{ab}^{\ast}$')
    ax.legend(frameon=False,fontsize=8)
    ax.spines[['top','right']].set_visible(False)
    save(fig,'material_group_comparison')
    frame=pd.read_csv(OUT/'runs/seed_0/predictions.csv')
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    ax.hist(frame.de76,bins=np.arange(0,51,2.5),color='#A66528',edgecolor='white')
    ax.set_xlabel(r'$\Delta E_{ab}^{\ast}$')
    ax.set_ylabel('Test combinations')
    ax.spines[['top','right']].set_visible(False)
    save(fig,'km_error_distribution')
    source=pd.read_csv(INPUT,float_precision='round_trip').set_index('Label')
    stored=np.load(OUT/'audit/simplified_km_predicted_spectra.npz')
    ids=stored['sample_ids'].tolist()
    examples=[frame[~frame.self_pair].nsmallest(1,'de76').iloc[0],
              frame.nlargest(2,'de76').iloc[0],frame.nlargest(2,'de76').iloc[1],frame[frame.self_pair].iloc[0]]
    fig,axes=plt.subplots(2,2,figsize=(9,6.2),sharex=True,sharey=True)
    w=stored['wavelengths']
    columns=[f'{int(x)}nm_reflectance' for x in w]
    baseline=[c.replace('_reflectance','_baseline') for c in columns]
    for ax,example in zip(axes.flat,examples):
        observed=source.loc[example.sample_id,columns].to_numpy(float)/source.loc[example.sample_id,baseline].to_numpy(float)
        ax.plot(w,observed,color='#397C8C',label='Measured combination')
        ax.plot(w,stored['reflectance'][ids.index(example.sample_id)],color='#A66528',linestyle='--',label='Simplified K–M')
        ax.set_title(example.sample_id+f' (ΔE76={example.de76:.2f})',fontsize=10)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Reflectance')
        ax.spines[['top','right']].set_visible(False)
    axes.flat[0].legend(frameon=False,fontsize=8)
    save(fig,'representative_spectra')
    km=row(summary,'simplified_km','de76_mean')['mean']
    csp=row(summary,'cspnet','de76_mean')
    mean_r=row(summary,'reflectance_mean','de76_mean')['mean']
    km00=row(summary,'simplified_km','de00_mean')['mean']
    before=json.loads((OUT/'audit/integrity_before.json').read_text(encoding='utf-8'))
    after=inventory()
    integrity={'protected_file_count':len(before),'changed_or_missing':[p for p,h in before.items() if after.get(p)!=h],
      'new_files_in_existing_directories':sorted(set(after)-set(before)),
      'git_status_equal':git_status()==(OUT/'audit/git_before.txt').read_text(encoding='utf-8')}
    assert not integrity['changed_or_missing'] and not integrity['new_files_in_existing_directories'] and integrity['git_status_equal']
    write_json(OUT/'audit/integrity_result.json',integrity)
    provenance=f'''# 数据与计算来源核验

- 冻结数据为 `{audit['input_file']}`，SHA-256为 `{audit['input_sha256']}`。944行包含48条单状态和896条组合记录。原始网格200–800 nm、1 nm间隔。
- 正式划分来自 `revision_round_20261116/comparison/split_manifest.csv`。五个种子为0、1、2、3、42，固定628/134/134。五次测试样本及其顺序、真实Lab完全一致，三种学习模型逐样本记录均核验通过。
- 反射率使用每行样本读数除以同波长的批次baseline读数。该流程与冻结源码 `data.py` 一致。`data_process/04_训练总表.py:158–201,266–272`显示baseline来自各批次baseline文件，其物理测量角色未由本次任务独立标定。
- 主计算使用实测360–780 nm、1 nm网格，与原转换器ASTM E308工作范围一致。完整表发现{audit['out_of_range_readings_all_rows_full_grid']}个超出[0,1]的比值，其中单状态185个，所用单状态波段异常数为0。完整异常逐条记录在out_of_range_readings.csv，未裁剪或修补。
- 48状态色度重算平均/最大ΔE76偏差为{audit['single_state_lab_de76_mean']:.3e}/{audit['single_state_lab_de76_max']:.3e}。原转换器使用D65、CIE1931 2°，1 nm采样通过ASTM E308入口调用积分路径，归一化XYZ到0–100后除100进入Lab。
- 单状态输入来自48条不含加号的记录。组合目标光谱仅用于结果生成后的误差案例图。主预测函数仅接收两个输入反射率数组。
- 代码位置为 `src/km_baseline.py`，复用正式源码快照中的 `color_mix/spectrum_lab.py`。环境见environment.json，实际colour-science版本0.4.6。
- 本地README只确认1:1混合。数据中没有逐样本layered/premixed字段，检索的本地文本、数据处理脚本未提供可核验的工艺对应表。MM/MN/NN按C1–C7与C8–C12划分，未推断工艺类别。
'''
    (OUT/'audit/data_provenance.md').write_text(provenance,encoding='utf-8')
    report=fr'''# Simplified single-constant K–M baseline

## A. 数据与来源核验

使用正式五种子实验的冻结数据，944行中含48条单状态和896条唯一无序组合，包含48条自组合。数据哈希为 `{audit['input_sha256']}`。沿用保存的628/134/134划分和五种子0、1、2、3、42，逐一比对测试ID、输入状态和真实Lab。正式测试组为MM56、MN51、NN27。

原始光谱覆盖200–800 nm、1 nm间隔。小数反射率按样本读数/baseline计算。K–M与颜色积分使用360–780 nm、1 nm实测网格。单状态所用反射率范围为{audit['input_range'][0]:.6f}–{audit['input_range'][1]:.6f}。完整表中发现{audit['out_of_range_readings_all_rows_full_grid']}个非物理比值，单状态185个，所用单状态波段异常数为0。异常均在audit/out_of_range_readings.csv显式列出。评估网格内没有输入裁剪、缺失补值或光谱外推。

## B. 物理模型与实现参数

采用以下变换及固定等权混合。

$$F(R)=\frac{{(1-R)^2}}{{2R}},\qquad F_{{mix}}=0.5F(R_A)+0.5F(R_B)$$

$$R_{{pred}}=\frac{{1}}{{1+F_{{mix}}+\sqrt{{F_{{mix}}^2+2F_{{mix}}}}}}$$

实现使用稳定的倒数形式与hypot计算根号。反射率下限保护为epsilon=1e-8，实际输入触发数为0。0.5权重是相等有效散射贡献的近似假设，其值预先固定。预测使用实测单状态反射率作为无限厚度反射率的代理。1:1实验配比与相等光学散射贡献之间缺少独立标定。所有样本都采用同一公式，未拟合吸收系数、散射系数、层厚或混合权重。

无限厚度K/S关系和基底/有限层厚的作用可参见Hecht对漫反射模型的论述。这里的输入来自实际颜料—绢底体系，将其代入该关系保留了近似性质。[Hecht, 1976](https://pmc.ncbi.nlm.nih.gov/articles/PMC5293523/)

另计算直接反射率均值对照 R_mean=0.5R_A+0.5R_B，再用相同色度转换计算Lab。CIELAB mean则读取正式实验的单状态Lab均值预测，两种平均操作的结果分别报告。

## C. 正确性与数据一致性

7项单元测试通过，涵盖正逆变换、自组合恒等、交换对称性、物理范围、零值保护、异常输入拒绝和D65白/黑色度边界。极低反射率的往返测试显式设置与该测试范围相容的epsilon。日志位于audit/unit_tests.txt。

48个单状态均用原项目D65/2°转换器重算Lab，平均/最大ΔE76偏差为{audit['single_state_lab_de76_mean']:.3e}/{audit['single_state_lab_de76_max']:.3e}。无经验颜色修正。Colour 0.4.6的ASTM E308入口对1 nm数据采用积分方法，XYZ采用0–100标尺，进入Lab前除100。光源标准数据的内部网格对齐警告保存在data_audit.json，输入反射率完整覆盖实际积分范围。[Colour 0.4.6 documentation](https://colour.readthedocs.io/en/v0.4.6/generated/colour.sd_to_XYZ.html)

全部896条组合均可无歧义映射到两个单状态，48条自组合保留，mapping_issues.csv为空。与正式记录比较时，真实Lab使用其保存的float32值，保证逐样本评估一致。色度一致性检查使用冻结表的原始双精度Lab。

## D. 五种子预测结果

五个保存的测试集完全相同。K–M与反射率均值是确定性方法，每个种子的134条预测完全一致，只有1组独特测试样本。逐种子数值位于summaries/per_seed_metrics.csv，全部9项指标和样本标准差位于overall_metrics.csv。确定性方法的跨种子SD为0，代表本固定测试集上的重复计算一致性。报告使用134个独特测试组合，未把670次重复记录当作独立样本计算置信区间。

## E. 与正式模型比较

'''
    report+=table_markdown(comparison_frame,list(comparison_frame.columns))
    report+='\n学习模型列为五次训练的均值±样本SD，确定性方法列为固定测试集指标。三种学习模型的保存预测均独立重算并与正式统计逐项核验。跨模型逐样本和逐种子配对差值保存在paired_sample_differences.csv与paired_seed_differences.csv，未作统计显著性推断。\n\n## F. 分组分析与误差案例\n\n'
    report+=table_markdown(group_frame,list(group_frame.columns))
    cases=pd.read_csv(OUT/'summaries/error_cases.csv')
    report+='\nK–M的NN平均误差低于MM与MN，但组样本数和组成不同。这个材料分组结果支持描述性比较。实际layered/premixed标签缺失，当前结果无法建立工艺分层后的误差比较或把差异归因于特定散射机制。\n\n'
    categories=pd.read_csv(OUT/'summaries/self_and_class_pair_metrics.csv')
    selected=categories[(categories.model=='simplified_km')&(categories.seed==0)]
    report+=table_markdown(selected[['self_pair','same_pigment_class','n','de76_mean','de00_mean']],['self_pair','same_pigment_class','n','de76_mean','de00_mean'])
    report+=f'''\n冻结数据中{audit['self_pairs_identical_to_single_Lab']}/48条自组合的Lab与对应单状态完全相同，{audit['self_pairs_identical_to_single_spectrum']}/48条自组合的原始光谱也相同。C5-1+C5-1的Lab与单状态差异为8.636，差异来源未独立确认。正式测试集仅包含两条自组合C1-2+C1-2、C3-2+C3-2，二者目标与输入单状态匹配，K–M预测误差仅有数值精度量级。其余不同状态的同颜料类别组合8条，不同颜料类别组合124条。全部样本沿用冻结定义，未修改标签或删去有利/不利样本。

最大/最小误差案例见error_cases.csv。代表性光谱图包括低误差非自组合、最高误差组合和一条自组合。目标光谱仅用于事后绘图。

'''
    report+=table_markdown(cases[['case','sample_id','group','de76','de00']],['case','sample_id','group','de76','de00'])
    report+=f'''
## G. 物理适用性与限制

均匀、漫散射、光学厚度充分的预混颜料层更接近单常数K–M变换的理想条件。本数据没有独立验证这些条件。实际工艺涉及分层时，层顺序、透射、底层和绢底的贡献需要额外描述。矿物颗粒尺度、遮盖力、有机色料透射和胶结剂都可能改变有效光学行为。现有实验未分离这些因素，因此它们作为可能的模型失配来源讨论。

paired baseline读数的存在不等于取得了绢底或Shell White背衬在匹配涂层条件下的独立光学标定。单状态反射率也未被确认等于R_infinity。未知的独立K、S、有效层厚以及工艺信息限制了完整双常数或分层模型的可识别性。现有反射率数据足以计算透明定义的固定等权近似参考。

## H. Reviewer 02 回应依据

1. 实测反射率、标准D65/2°颜色积分和明确的单常数变换可在现有数据上实施并复现。
2. 等散射贡献、无限厚度和均匀预混条件均缺少材料层面的独立验证，1:1配比本身不足以建立这些假设。
3. 当前缺少匹配的透射率、双背衬/厚度系列和逐样本层序记录，完整K/S及有限厚度标定仍需额外材料测量。
4. 简化K–M可作为无拟合参数的物理启发参考。当前平均ΔE76为{km:.3f}，直接反射率均值为{mean_r:.3f}，CSP-Net为{csp['mean']:.3f}±{csp.sample_sd:.3f}。K–M的表现与其具体假设及数据条件共同相关。
5. 建议将方法、假设、整体与分组结果写入补充材料，并在正文简要引用。表述应限定为Simplified single-constant K–M baseline。

### English technical summary

A simplified single-constant K–M baseline was evaluated using measured single-state reflectances from the frozen CSP-Dataset. Equal-weight averaging in the transformed domain was followed by the stable inverse transform and the existing D65/CIE 1931 2° colorimetric conversion. On the shared 134-sample test set, mean Delta E76 was {km:.3f} and mean Delta E00 was {km00:.3f}, compared with {csp['mean']:.3f} ± {csp.sample_sd:.3f} mean Delta E76 for CSP-Net across five training seeds. Direct reflectance averaging yielded {mean_r:.3f} mean Delta E76. The spectral baselines are deterministic and give identical predictions for the five saved instances of the same test set. The equal effective-scattering and infinite-thickness assumptions remain approximations for the measured pigment–silk system. Sample-level layered/premixed annotations were unavailable, limiting process-specific interpretation. Full finite-thickness or multilayer calibration would require additional optical and preparation measurements.

## 文件、复现与完整性

新代码和结果均位于physical_baseline_km_20261116。首次运行命令为 `.venv/Scripts/python.exe -B physical_baseline_km_20261116/run.py`，已有本目录结果时用 `run.py --recheck` 复核。报告和图表命令为 `.venv/Scripts/python.exe -B physical_baseline_km_20261116/build_report.py`。测试命令为 `.venv/Scripts/python.exe -B physical_baseline_km_20261116/tests/test_km_baseline.py`。

完成核验时保护{integrity['protected_file_count']}个原有文件，内容与开始前一致，原有目录无新增文件，Git状态一致。计算未训练CSP-Net、未拟合权重、未改变任何原始数据或论文。实际运行依赖版本见audit/environment.json，代码与输入哈希见data_audit.json和integrity_before.json。原有工艺测量记录的缺口和自组合标签差异均已列入报告。
'''
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    readme='''# Simplified single-constant K–M baseline

Use the workspace .venv interpreter with NumPy, pandas, SciPy, colour-science and matplotlib. The project environment also contains PyTorch for the saved formal experiment artifacts. Exact versions are in audit/environment.json.

From the workspace root run

```powershell
.venv/Scripts/python.exe -B physical_baseline_km_20261116/run.py --recheck
.venv/Scripts/python.exe -B physical_baseline_km_20261116/build_report.py
```

The completed directory already contains an initial integrity manifest, so --recheck preserves it. For a fresh independent copy, create a new sibling directory, copy run.py, build_report.py, src/ and tests/ into it, and omit --recheck on the first run. Keep the frozen revision_round_20261116 inputs, split manifest, official predictions and source snapshot in place.

Inputs are revision_round_20261116/comparison/inputs/archived_training_table.csv and the saved official per-seed test predictions. No model training or parameter fitting occurs. All output files are confined to this experiment directory. Python -B disables bytecode writes to imported project code.

src/km_baseline.py implements the fixed 0.5/0.5 transform and reflectance-mean diagnostic. tests/ covers seven mathematical/colorimetric cases. runs/seed_*/ contains full predictions and nine metrics. summaries/ contains overall, group and paired comparisons. audit/ contains provenance, warnings, physical-range exceptions, colorimetric reproduction, mapping and integrity checks. figures/ contains PNG and PDF exports. REPORT.md describes assumptions, results, physical limitations and the Chinese/English reviewer evidence.

The five saved test sets are identical. Deterministic results are repeated evaluations of one unique 134-sample set, with zero across-seed variability. Learned-model SD describes training-seed variation. No confidence intervals are inferred by pooling repeated samples.
'''
    (OUT/'README.md').write_text(readme,encoding='utf-8')
    print(comparison_frame.to_string(index=False))
    print(group_frame.to_string(index=False))
    print(integrity)
