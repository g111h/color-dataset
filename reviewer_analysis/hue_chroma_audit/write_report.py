"""Write reviewer-ready text from saved measured-data audit results."""
import argparse,json,hashlib,shutil,zipfile,subprocess,io
from pathlib import Path
import numpy as np
import pandas as pd


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('result_directory',type=Path)
    out=parser.parse_args().result_directory.resolve();workspace=out.parents[3]
    stats=read(out/'chroma_distribution.json');s=stats['archived_D65_2deg'];other=stats['current_source_A_2deg']
    prov=read(out/'provenance.json');verify=read(out/'verification.json')
    # Rebuild supplementary provenance tables, so a fresh analysis directory
    # requires no manually prepared intermediate files.
    single_rows=[]
    for version,key in [('archived_D65','primary_data'),('current_A','current_alternative_data')]:
        d=pd.read_csv(workspace/prov[key],usecols=['Label','L','a','b'],encoding='utf-8-sig',float_precision='round_trip').set_index('Label')
        for label in d.index:
            if '+' not in label:
                difference=d.loc[label].to_numpy(float)-d.loc[label+'+'+label].to_numpy(float)
                single_rows.append({'version':version,'single_input_label':label,'self_combination_label':label+'+'+label,
                                    'max_abs_Lab_coordinate_difference':float(np.max(np.abs(difference)))})
    pd.DataFrame(single_rows).to_csv(out/'single_input_vs_self_combination.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    repo=workspace/'color-dataset';data_path='data/'+Path(prov['current_alternative_data']).name
    before=subprocess.run(['git','-C',str(repo),'show','0ecc3ff^:'+data_path],capture_output=True,check=True)
    after=subprocess.run(['git','-C',str(repo),'show','0ecc3ff:'+data_path],capture_output=True,check=True)
    old=pd.read_csv(io.BytesIO(before.stdout),usecols=['Label']);new=pd.read_csv(io.BytesIO(after.stdout),usecols=['Label'])
    removed=sorted(set(old.Label)-set(new.Label))
    ids=set(pd.read_csv(out/'archived_D65_2deg_retained_896_Lab_chroma_hue.csv').sample_id)
    assert len(removed)==16 and not (set(removed)&ids)
    (out/'historical_excluded_samples.json').write_text(json.dumps({'git_before':'0ecc3ff^','git_after':'0ecc3ff',
        'before_rows':len(old),'after_rows':len(new),'removed_labels':removed,'removed_labels_in_analysis':0},indent=2),encoding='utf-8')
    data=pd.read_csv(out/'chroma_threshold_sensitivity.csv',encoding='utf-8-sig',float_precision='round_trip')
    primary=data[data.data_version.eq('archived_D65_2deg')].to_dict('records')
    secondary=data[data.data_version.eq('current_source_A_2deg')].to_dict('records')
    assert [r['occupied_2deg_bins'] for r in primary]==[170,165,158,119]
    assert [r['retained_samples'] for r in primary]==[896,842,741,493]
    def table(rows):
        lines=['| 条件 | 保留样本数 | 占896比例（%） | 占据2°区间数 | 色相角占据率（%） |','|---|---:|---:|---:|---:|']
        for r in rows:
            lines.append(f"| {r['condition']} | {r['retained_samples']} | {r['percent_of_896']:.2f} | {r['occupied_2deg_bins']}/180 | {r['hue_angle_occupancy_percent']:.2f} |")
        return '\n'.join(lines)
    latex=rf"""Using the archived CIELAB coordinates calculated from measured reflectance spectra under D65 illumination and the CIE 1931 $2^\circ$ standard observer, the 896 retained combinations occupied 170 of 180 $2^\circ$ hue-angle bins (94.44\%). The median chroma was $C_{{ab}}^*={s['median']:.2f}$ (interquartile range, {s['q1']:.2f}--{s['q3']:.2f}). Hue-angle occupancy was 91.67\%, 87.78\%, and 66.11\% after restricting the samples to $C_{{ab}}^*\geq5$, $\geq10$, and $\geq20$, respectively. These results indicate broad hue-angle diversity at the specified bin resolution, with reduced angular coverage at higher chroma. This angular statistic does not quantify the extent or sampling density of the dataset across lightness and chroma and should not be interpreted as perceptual color-gamut coverage.
"""
    (out/'SECTION_3_3_SUGGESTION.tex').write_text(latex,encoding='utf-8')
    response=("We thank the reviewer for highlighting this distinction. We agree that broad hue-angle coverage does not establish broad perceptual color-gamut coverage, particularly when chroma is low. "
        "We audited the retained sample IDs, the original plotting code, and the colorimetric data versions. The original figure used occupied 2° bins without a chroma filter. Its 91.7% annotation is reproducible as 165/180 bins from the A/2° Lab data version. "
        "For consistency with the archived D65/2° dataset used in the formal experiments, reanalysis of the 896 retained combinations gives 170/180 occupied bins (94.44%). No sample had zero chroma. "
        f"Median chroma was {s['median']:.2f}, with an interquartile range of {s['q1']:.2f}–{s['q3']:.2f}. "
        "When restricting the analysis to C*ab ≥5, ≥10, and ≥20, the retained sample counts were 842, 741, and 493, and hue-angle occupancy was 91.67%, 87.78%, and 66.11%, respectively. "
        "Excluding the 54 samples with C*ab <5 removed only five occupied bins, indicating that the high angular occupancy was not primarily contributed by this subset; the thresholds are sensitivity filters rather than CIE chroma categories. "
        "The proposed revision to Section 3.3 corrects the data-version-dependent percentage, uses the term ‘hue-angle occupancy,’ and reports the chroma sensitivity analysis. It explicitly limits the interpretation to angular diversity at the chosen bin resolution. "
        "Because no reference gamut or perceptual gamut-coverage metric has been defined, we do not infer or report a perceptual color-gamut coverage percentage.")
    chinese=("感谢审稿人指出这一概念区别。我们同意，较广的色相角覆盖并不能证明较广的感知色域覆盖，尤其是在彩度较低时。"
        "我们核查了保留样本ID、原绘图代码及不同色度数据版本。原图使用2°区间的占据情况，没有彩度筛选；其91.7%可由较早及当前主表的A/2° Lab数据复现，为165/180个区间。"
        "为与正式实验使用的归档D65/2°数据保持一致，重新分析896个保留组合后，占据170/180个区间，即94.44%；没有零彩度样本。"
        f"彩度中位数为{s['median']:.2f}，四分位区间为{s['q1']:.2f}–{s['q3']:.2f}。"
        "分别限制C*ab≥5、≥10和≥20后，保留842、741和493个样本，色相角占据率分别为91.67%、87.78%和66.11%。"
        "排除54个C*ab<5的样本仅减少5个占据区间，表明较高角度占据率并非主要由这一子集贡献；这些阈值仅用于敏感性分析，不是CIE彩度类别。"
        "建议在Section 3.3中纠正依赖数据版本的百分比，采用“hue-angle occupancy”术语，报告彩度敏感性结果，并明确将结论限制在指定分箱分辨率下的角度多样性。"
        "由于没有定义参考色域及感知色域覆盖度量，我们不据此推断或报告感知色域覆盖率百分比。")
    (out/'RESPONSE_REVIEWER_02_EN.md').write_text(response+'\n',encoding='utf-8')
    (out/'RESPONSE_REVIEWER_02_ZH.md').write_text(chinese+'\n',encoding='utf-8')
    versions=read(out/'legacy_code_and_git_evidence.json')
    singles=pd.read_csv(out/'single_input_vs_self_combination.csv',encoding='utf-8-sig')
    differing=singles[singles.max_abs_Lab_coordinate_difference.gt(0)].to_dict('records')
    summary_table=['| 统计项 | D65/2°归档数据 |','|---|---:|']
    for label,key in [('最小值','minimum'),('最大值','maximum'),('均值','mean'),('中位数','median'),('Q1','q1'),('Q3','q3')]:
        summary_table.append(f"| {label} | {s[key]:.2f} |")
    for t in (5,10,20):summary_table.append(f"| C*ab < {t} | {s[f'lt{t}_count']} / 896（{s[f'lt{t}_percent']:.2f}%） |")
    lines=['# 色相角占据率与彩度敏感性核查','',
        '## 优先结论','',
        '**91.7%是165/180的正确一位小数结果，但不能用来代表经核实的D65/2°全部896个样本；后者为170/180=94.44%。** 当前主表与原图对应A/2°色度值。D65条件下C*ab≥5也恰好得到91.67%，但原代码没有此筛选，不能将这一数值巧合当作原始计算口径。',
        '排除C*ab<5样本后只损失5个区间（2.78个百分点），近中性子集不是高角度占据率的主要来源；限制到C*ab≥20后占据率降至66.11%，说明角度分布依赖彩度。',
        '建议使用“hue-angle occupancy”及限定分辨率的“broad hue-angle diversity”；不声称broad perceptual color-gamut coverage。','',
        '## A. 数据来源、样本筛选与色度口径','',
        f"主分析文件：`{prov['primary_data']}`。SHA-256：`{prov['primary_data_sha256']}`。原表944行，仅选正式manifest中的896个组合ID。",
        f"对照文件：`{prov['current_alternative_data']}`。SHA-256：`{prov['current_alternative_sha256']}`。同一896个ID，Lab数值不同。",
        f"ID清单：`{prov['retained_ID_manifest']}`。同时与项目`load_mix_records(..., use_spectrum=False)`得到的组合ID交叉核对。",
        '896个样本包含自混与其他保留组合；不混入外部验证表、模型预测或候选配方。原表额外48个不含“+”的单颜料输入记录不属于896组合分析清单。47对单颜料/自混Lab完全相同，1对不同，不能把额外记录全部称为相同实测重复项。',
        f"单颜料/自混不一致记录：`{json.dumps(differing,ensure_ascii=False)}`。其不改变本次165/170的占据区间总数，但说明应按样本ID清单而非笼统“去重”定义分析样本。",
        'Git提交0ecc3ff从960行移除16个组合，保留944行；已核对这16个ID均未出现在本次896样本中。详见historical_excluded_samples.json。','',
        '### D65/2°来源逐样本核验','',
        f"所有896行归档Lab均与项目已有`reflectance_to_lab`对同一实测光谱的D65/CIE1931 2°计算一致，最大绝对Lab坐标差为{prov['D65_provenance_check_max_abs_difference']:.3g}。",
        '核验使用存储的200–800 nm、1 nm间隔反射率/对应baseline×100，smooth=False；仅作来源验证，覆盖率及彩度统计使用归档中已经保存的float64 Lab，而非新换算数据。这里的Lab是基于实测反射率的色度计算值，不声称是仪器直接导出的Lab。',
        '所有896行当前主表Lab则与原始5nm计算器CSV第4行的A/2° Lab逐项完全相同。04_训练总表.py读取df.iloc[3,11:14]；该行Observer为2-Degree、Illuminant为A。',
        '03脚本集成表中的ReferenceIlluminant="D65"是另一个硬编码字段，不能据此把04读取的A行Lab标成D65。原计算器的D行还带有5000 K设置，不将其视为D65证据。',
        '两套数据还涉及不同光谱处理/采样路径；本次确认的是色度数据版本和处理口径差异，没有将每一个处理因素的独立贡献分解，也没有修改数据。','',
        '## 原91.7%的代码复核','',
        '- `color-dataset/data_process/13_sRGB色相与彩度分布总览.py:48–60`读取全部有效Lab行，未筛选896组合。',
        '- 同文件64–69直接由原a、b算Chroma/Hue；sRGB转换和裁剪仅用于显示，不是Hue或Chroma的统计来源。',
        '- 同文件134–151：`np.arange(0,362,2)`、`np.histogram`、`counts>0`；确为180个2°区间。占据角度330°=165个区间×2°，330/360=91.666...%，显示91.7%。',
        '- 同文件126–131另有默认5°且要求每bin至少max(2,ceil(0.004N))个样本的hue_coverage函数；原main与绘图函数没有调用它，不将其当作91.7%的实现。',
        '- `data_design/findings_srgb_hue_chroma_distribution.svg`保留“330° / 360° (91.7%)”注释。',
        '- `data_process/08_Lab感知空间占据与邻域均匀性.py`及`data_analysis/dataset_lab_coverage_spacing_connectivity_stats.csv`已有Lab占据、邻域与连通性分析；其“self_only变种去重”口径需与896组合ID清单区分，不将这些既有空间统计当作感知色域覆盖百分比。',
        'Git数据快照提供额外证据：dd43bb7的父版本为165个区间；dd43bb7引入D65光谱换算代码并把表更新为170个区间；当前1db6ded版本又对应165个区间。保存的旧图不能作为更新后D65表的170个区间仍等于91.7%的证据。',
        '当前和归档分别分析944行与896行，区间总数均不变（165和170）；因此本次5个区间差异不是额外48个输入记录造成的。但其样本口径仍需明确。','',
        '## 公式、边界与舍入','',
        '`C*ab=sqrt(a*²+b*²)`；`h_ab=degrees(atan2(b*,a*)) mod360`。用[0,2)、...、[358,360)统计，区间起点固定0°；C*ab=0时将h置NaN且排除。本次两个版本都没有C*ab=0。',
        'np.histogram与floor(h/2)独立计数完全一致。D65全精度为170，float32转换及Lab保留2位小数后总数也为170；A版本对应总数均为165。若先把h保留0或1位小数，D65计数会变为173或169，说明不应提前舍入角度；原绘图公式没有提前舍入。详见rounding_and_precision_diagnostics.csv。',
        f"D65样本到最近2°边界的最小距离为{prov['boundary_distance_min_deg_D65']:.9g}°。百分比只在展示时保留两位小数；Q1/Q3使用NumPy线性插值。",'',
        '## B. 彩度阈值敏感性（主分析：D65/2°）','',table(primary),'',
        '仅为追溯原图保留的A/2°对照结果：','',table(secondary),'',
        '## 彩度分布（D65/2°，n=896）','',*summary_table,'',
        '## C. 解释与表述边界','',
        'C*ab<5的54个样本占6.03%；排除后仍占据165/180个区间。C*ab<10的155个样本占17.30%；排除后仍占据158/180个区间。较高角度占据率并非主要由C*ab<5的近中性样本支撑。',
        '阈值从0、5、10提高到20时，区间数170→165→158→119单调减少。C*ab≥20仍保留55.02%样本，但占据率为66.11%；原始大角度范围不能据此扩展为高彩度处的同等覆盖。',
        '本数据支持在“2°分箱、所报彩度条件”限定下说broad hue-angle diversity。它不说明色相均匀分布，也不说明每个区间样本充足。',
        '不把“低/中彩度”自行定义成CIE官方等级。客观上中位数21.87、中央50%位于12.89–36.06，44.98%低于20，同时55.02%不低于20；这些数值不能不加定义地概括为“主要是低彩度”。阈值5/10/20仅是预设敏感性筛选。',
        'Hue-angle occupancy是一维方向占据：一个角度区间只要有1个样本即可计数。Chroma distribution是a*b*平面上的径向分布。感知色域覆盖还需考虑L*、彩度、色相的联合范围与采样密度，并定义参考色域及度量方法。小彩度处不同角度仍可彼此接近，角度跨度不能代替颜色差异或三维色域范围。',
        '本次没有定义参考色域，没有计算任何“感知色域覆盖率百分比”，也没有用凸包、sRGB面积或裁剪后的RGB作为替代。',
        '概念参考：[CIE关于CIELAB的定义](https://cie.co.at/eilvterm/17-23-076)；[CIE关于colour gamut的定义](https://cie.co.at/eilvterm/17-32-007)。上述概念解释是对定义及本数据的分析，不是CIE规定的色相占据率评价标准。','',
        '## D. Section 3.3英文LaTeX建议（尚未修改正文）','', '```latex',latex.rstrip(),'```','',
        '该段以正式归档D65/2°数据为准。若采用，建议后续将对应图及图注统一到同一数据版本；本任务没有覆盖或重新生成任何图件。','',
        '## E. Reviewer 02英文回复草稿','',response,'','### 中文翻译','',chinese,'',
        '以上为建议文本，使用proposed revision，不声称已经修改了LaTeX正文。','',
        '## 复现与文件管理','',
        '分析脚本：`color-dataset/reviewer_analysis/hue_chroma_audit/analyze_hue_chroma.py`。报告生成：`color-dataset/reviewer_analysis/hue_chroma_audit/write_report.py`。从工作区根目录运行：','',
        '```powershell','./.venv/Scripts/python.exe -B -u color-dataset/reviewer_analysis/hue_chroma_audit/analyze_hue_chroma.py',
        './.venv/Scripts/python.exe -B color-dataset/reviewer_analysis/hue_chroma_audit/write_report.py <上一步新建的输出目录>','```','',
        f"本次输出目录：`{out.relative_to(workspace).as_posix()}`。保护{verify['original_files_protected']}个原文件，另核验896个源CSV。没有训练模型、修改数据/模型/历史结果/原分析代码/论文正文或生成新图。",
        'analysis_driver.py为实际执行快照；根目录入口后来仅澄清额外48行记录的文字标签。附表数据均来自本次真实计算。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'CONCEPTUAL_SOURCES.md').write_text('CIELAB: https://cie.co.at/eilvterm/17-23-076\nColour gamut: https://cie.co.at/eilvterm/17-32-007\n',encoding='utf-8')
    shutil.copy2(__file__,out/'write_report.py')
    original=read(out/'protected_original_files_sha256.json')
    assert all(hashlib.sha256((workspace/p).read_bytes()).hexdigest()==h for p,h in original.items())
    assert all(hashlib.sha256((workspace/p).read_bytes()).hexdigest()==h for p,h in read(out/'raw_calculator_files_sha256.json').items())
    with zipfile.ZipFile(out/'reviewer_hue_chroma_materials.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for q in out.rglob('*'):
            if q.is_file() and q.suffix!='.zip':z.write(q,q.relative_to(out).as_posix())
    print('Saved REPORT_ZH.md, LaTeX suggestion, English response and Chinese translation; originals unchanged.')


if __name__=='__main__':main()
