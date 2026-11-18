"""Build source audits, requirements matrix and feasibility report."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
WORK=next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(ROOT/'cache')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def markdown(frame,columns):
    result='| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'
    for record in frame.to_dict('records'):
        result+='| '+' | '.join(str(record[c]).replace('|','/') for c in columns)+' |\n'
    return result


def location(repo,file,needle):
    lines=(ROOT/'external'/repo/file).read_text(encoding='utf-8').splitlines()
    number=next(i for i,line in enumerate(lines,1) if needle in line)
    return f'{file}:{number}'


def save(fig,name):
    fig.tight_layout()
    for suffix in ['png','pdf']:
        fig.savefig(ROOT/'figures'/f'{name}.{suffix}',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    audit=read(ROOT/'audit/csp_audit_summary.json')
    verification=read(ROOT/'results/forward_verification_summary.json')
    environment=read(ROOT/'audit/environment.json')
    original=read(ROOT/'audit/external_before.json')
    pt='painting_tools'
    pg='Pigmento-PaintingAnalysis'
    km='painting_tools/rendering/kubelka_munk.py'
    painting='painting_tools/painting/painting.py'
    layer='painting_tools/painting/paint_layer.py'
    helper='KS_helper_autograd.py'
    solver='Solve_KM_layer_model_fixed_KS_with_autograd.py'
    pt_core=location(pt,km,'def kubelka_munk(')
    pg_core=location(pg,helper,'def equations_in_RealPigments(')
    capabilities=[]
    def add(feature,ps,pe,px,gs,ge,gx):
        capabilities.extend([{'repository':pt,'capability':feature,'status':ps,'source':pe,'finding':px},
                             {'repository':pg,'capability':feature,'status':gs,'source':ge,'finding':gx}])
    add('Finite-layer (K,S,t,Rg) -> R','Supported',pt_core,'Unmodified JAX core executed with explicit nonwhite substrate.',
        'Supported',pg_core,'Core executed through documented Python3/NumPy compatibility extraction.')
    add('K and S data structure','Supported',km+':20; '+layer+':18','Core [H,W,L]; mixing measurements [P,L,2]. Painting pigments [P,L,3] include wavelength.',
        'Supported',pg_core+'; KM_rendering.py:14','Arrays or scalars; image pigment matrix H is [M,2L], first L columns K, next L columns S.')
    add('Variable layer thickness','Supported',pt_core+'; '+location(pt,layer,'def depth('),'Explicit t and per-layer Haiku t maps; synthetic t varied.',
        'Supported',pg_core+'; '+location(pg,solver,'Thickness=x0.reshape'),'Core h explicit; image layering uses a thickness map.')
    add('Physical thickness unit calibration','Unverified',pt_core,'No physical length unit specified; notebook fixes white scattering scale.',
        'Unverified',pg_core+'; README.md','h is relative to coefficient scale; no measured micrometer unit supplied.')
    add('Explicit substrate reflectance','Supported',pt_core+'; '+location(pt,painting,'self.substrate ='),'Core accepts arbitrary Rg; Painting defaults to ones only when substrate omitted.',
        'Supported',pg_core+'; '+location(pg,solver,'R_vector=np.ones'),'Core r explicit; layer image objective hard-codes initial white background.')
    add('Native transmittance output','Not supported',km,'Inspected forward API returns only backed reflectance.',
        'Not supported',pg_core,'Inspected core returns reflectance only.')
    add('Ordered multilayer computation','Supported',location(pt,painting,'for layer in self.layers:'),'Native Painting iterates bottom to top; core recursion executed. Haiku image pipeline not run.',
        'Partially supported',location(pg,solver,'for i in range(M):'),'Native image loop orders layers over white; adapter composes same core on explicit arbitrary Rg.')
    add('Mixing separate from layering','Supported',location(pt,km,'def mix_pigments('),'Linear K/S coefficient mixing and ordered application are separate operations; both executed.',
        'Supported',location(pg,helper,'def KM_mixing_multiplepigments(')+'; '+solver+':67','Normalized coefficient mixing is distinct from repeated finite-layer calls.')
    add('Arbitrary spectral grids','Partially supported',pt_core,'Core accepts arbitrary L but no coordinate validation. Adapter verifies grids; 5-point irregular and 421-point tests passed.',
        'Partially supported',pg_core+'; Constant_Values.py','Core supports arbitrary array length. Original RGB path uses its bundled spectral/color constants.')
    add('Full reflectance spectrum output','Supported',pt_core,'Returns all L reflectances before any color conversion.',
        'Supported',pg_core,'Core returns complete R array; KM_rendering image wrapper converts it to RGB.')
    add('Independent supplied K/S parameters','Supported',pt_core+'; notebooks/02_oilpaint_dataset/02_captured_parameter_estimation.ipynb, cell 3',
        'Core accepts supplied K/S. Example parameter estimation assumes opaque masstones, known white mixtures and S_white=1.',
        'Supported',pg_core+'; README.md','Forward core accepts supplied K/S. Original inverse pipeline uses/initializes from external pigment parameters.')
    add('Standalone forward use without image optimization','Partially supported',pt_core+'; painting_tools/__init__.py:1',
        'Executed unchanged core under private package namespace; normal package import eagerly requires cv2 and other unrelated components.',
        'Partially supported',pg_core+'; README.md','Python2 source requires compatibility extraction. Only three math functions are executed; no image optimizer or autograd.')
    add('Upper/lower order exchange changes R','Supported',location(pt,painting,'for layer in self.layers:'),'Measured synthetic max order difference 0.149720.',
        'Supported',location(pg,solver,'for i in range(M):'),'Measured synthetic max order difference 0.149718.')
    add('Large optical depth numerical robustness','Not supported',location(pt,'painting_tools/util/math.py','def coth('),
        'Raw cosh/sinh implementation returns NaN in the executed large-thickness example.',
        'Not supported',location(pg,helper,'def mycoth('),'Raw exp(2x) coth returns NaN in the executed large-thickness example.')
    add('Zero-coefficient analytic limits','Partially supported',km+':28','EPS/zero-b behavior differs materially from pure absorption, pure scattering and transparent limits.',
        'Partially supported',pg_core,'Positive clamps approximate zeros; observed deviations about 2.5e-9 to 4.2e-9 on tested limits.')
    cap=pd.DataFrame(capabilities)
    cap.to_csv(ROOT/'audit/open_source_capabilities.csv',index=False)
    repositories=[]
    for name,url,license_name,notes in [
        (pt,'https://github.com/rubenwiersma/painting_tools','MIT (code)',
         'LICENSE says MIT; setup.py classifier mentions Apache and is inconsistent. README separately assigns linked dataset CC-BY-NC-SA.'),
        (pg,'https://github.com/JianchaoTan/Pigmento-PaintingAnalysis','Non-commercial research/use restrictions',
         'license.txt restricts KS_helper, KS_helper_autograd, Constant_values and Cross_bilateral_Filter to non-commercial research; other code non-commercial.')]:
        repositories.append({'repository':name,'url':url,'commit':original[name]['commit'],'license':license_name,
            'license_notes':notes,'upstream_files_modified':False,'runtime':'isolated Python3.10.9, NumPy2.2.6; painting_tools JAX0.6.2 CPU x64',
            'scope':'forward cores and synthetic verification; full original image inverse pipeline not reproduced'})
    pd.DataFrame(repositories).to_csv(ROOT/'audit/repository_provenance.csv',index=False)
    for name,file in [(pt,'painting_tools_source_audit.md'),(pg,'pigmento_source_audit.md')]:
        subset=cap[cap.repository==name]
        repo=next(r for r in repositories if r['repository']==name)
        text=f"# {name} source audit\n\nOfficial repository {repo['url']}. Pinned commit `{repo['commit']}`. License `{repo['license']}`.\n\n{repo['license_notes']}\n\n"
        text+=markdown(subset,['capability','status','source','finding'])
        if name==pt:
            text+='\nDirect top-level import was attempted and failed at the eager OpenCV registration import. The adapter loads the unchanged rendering/kubelka_munk.py and util/math.py under a private package namespace. Equations, EPS and coth are unchanged. Haiku, CUDA/image registration and the full optimizer were not installed.\n\nThe parameter-estimation notebook cell 3 fixes S_white=1 and estimates pigments using masstone plus known-ratio white mixtures under opaque assumptions. This is a scale convention and calibration procedure for that example. Its oil-paint coefficients were not assigned to CSP states.\n'
        else:
            text+='\nOnly mycoth, equations_in_RealPigments and KM_mixing_multiplepigments are extracted from KS_helper_autograd.py. Python2 print syntax is converted in memory, decorators removed and NumPy supplied instead of the autograd backend. The extracted audit copy preserves attribution and license references. No equation/clamp/exp-coth changes are made. Native layer objective starts on white. The arbitrary-background adapter composes the supplied core, with bottom-to-top ordering stated explicitly.\n\nThe paper Eq.1 matches the core finite-layer formula. Eq.2 matches normalized coefficient mixing. Section3.2 uses white background and thickness1 for its image inverse formulation and describes coefficient/thickness scale ambiguity. These image assumptions are recorded separately from the generic core API. [Author-hosted paper](https://cragl.cs.gmu.edu/pigmento/Pigmento-%20Pigment-Based%20Image%20Analysis%20and%20Editing%20%28Jianchao%20Tan%2C%20Stephen%20DiVerdi%2C%20Jingwan%20Lu%2C%20Yotam%20Gingold%29.pdf)\n'
        (ROOT/'audit'/file).write_text(text,encoding='utf-8')
    (ROOT/'audit/open_source_model_comparison.md').write_text('# Open-source model comparison\n\n'+markdown(cap,['repository','capability','status','source','finding'])+
      '\nFor a future CSP adapter, painting_tools offers the clearer modular interface and MIT code license. Both mathematical cores can model ordered layers when calibrated inputs are supplied. Both raw implementations need numerical treatment at extreme optical depth. The new stable reference provides an independently checked mathematical implementation, and carries no calibrated CSP parameters.\n',encoding='utf-8')
    # Preserve notebook source evidence without base64 output cells.
    notebook=ROOT/'external/painting_tools/notebooks/02_oilpaint_dataset/02_captured_parameter_estimation.ipynb'
    cell=''.join(read(notebook)['cells'][3]['source'])
    (ROOT/'audit/painting_tools_parameter_estimation_cell.md').write_text('# Notebook source evidence\n\nSource notebook cell3, at pinned repository commit. MIT code attribution to Ruben Wiersma.\n\n```python\n'+cell+'\n```\n',encoding='utf-8')
    requirements=[]
    def req(model,param,meaning,unit,available,evidence,identifiability,estimation,measurement,risk):
        requirements.append({'Model':model,'Required parameter':param,'Physical meaning':meaning,'Unit':unit,
            'Available in CSP-Dataset':available,'Evidence':evidence,'Identifiability':identifiability,
            'Estimation possibility':estimation,'Additional measurement required':measurement,'Risk if assumed':risk})
    req('All','Measured R_state(lambda)','Single-state backed reflectance','dimensionless','Yes, 48 states',
        'Frozen table, audit/phase1_recomputed.csv','Measured reflectance; K/S interpretation conditional',
        'Use directly as measured input','None for measured R','Treating backed R as R_infinity imports an unverified assumption')
    req('Opaque approximation','K/S(lambda)','Absorption/scattering ratio','dimensionless','Conditional proxy only',
        'F(R) computed from measured R','Physical ratio identifiable only under opaque/homogeneous assumptions',
        'F(R) is computable; physical equality unverified','Opacity/thickness or independent R/T check','Proxy ratio can absorb substrate and layer effects')
    for parameter,meaning in [('K(lambda)','Absorption coefficient'),('S(lambda)','Scattering coefficient')]:
        req('Finite thickness / multilayer',parameter,meaning,'inverse length, reciprocal to t','No independent record found',
            'One R spectrum per prepared state; no independent T or matched-background calibration',
            'Not unique jointly with thickness; even known t leaves one R equation for two per-band coefficients',
            'Effective optical parameters could be calibrated after additional constraints',
            'R/T or controlled two-background measurements; thickness for absolute coefficient units',
            'Arbitrary coefficient scale and nonunique K/S-thickness combinations')
    req('Finite thickness / multilayer','t','Dry layer physical/effective thickness','length or calibrated application unit',
        'No thickness or dry dose/area record found','Frozen rules record binder/dilution ratios only',
        'Scale ambiguity with K,S','Relative optical layer calibration possible if independently constrained',
        'Dry thickness or dose/area/density plus reproducible application protocol','Inferring micrometers from dilution or particle grade')
    req('Finite thickness / multilayer','R_substrate(lambda)','Optical response of actual matched bare support/backing','dimensionless',
        'Partial: 7 silk candidates','Raw batch11 silk-01..07 and Lab基底总表.csv',
        'Candidate spectra measured; Shell White backing/geometry matching unverified',
        'Can be adopted only after preparation/geometry linkage is documented',
        'Measure actual uncolored support with the same Shell White backing/binder/geometry','White Rg=1 or unmatched silk can bias fitted layer parameters')
    req('Multilayer','Layer order','Which prepared state is above which','categorical','Unknown',
        'No verified group rule or per-sample record located; 896 audit rows',
        'Unknown from labels A+B alone','Recover original protocol or create controlled coupons',
        'Record A-over-B and B-over-A explicitly, especially MN','Conflating unordered combination ID with physical order')
    req('Mixing','Effective weights','Volume/mass or optical mixing contributions','dimensionless','Nominal1:1 only',
        'Project README; unit interpretation unavailable','Effective optical ratio unverified',
        'Requires verified preparation amounts and mixing model','Record mass/volume and dry composition','Equal nominal amounts need not mean equal scattering contributions')
    req('Calibration','T(lambda)','Prepared-layer diffuse transmittance','dimensionless','No record found',
        'Raw spectra contain wavelength and RawData reflectance readings; no T-specific records located',
        'Cannot be recovered uniquely from one backed R','Can provide second constraint for optical layer calibration',
        'Integrating-sphere transmission or two controlled backings','Unconstrained finite-layer inversion')
    req('Preparation','Binder and pigment/binder ratios','Recorded glue and pigment preparation ratios','recorded g/ml ratios',
        'Yes, state-level table','Frozen rules_0.csv; state_preparation_metadata.csv',
        'Known as recorded; no direct mapping to K/S/t','Use as covariates or protocol controls after validation',
        'Dry film thickness and optical characterization','Treating recipe ratio as measured dry thickness')
    req('Interfaces','Surface/interface correction','Geometry, gloss and refractive boundary effects','dimensionless correction factors',
        'Unverified','No calibrated Saunderson parameters or geometry matching record located',
        'Not separated by current single R','Possible with controlled geometry/material measurements',
        'Record illumination/collection geometry, specular inclusion, binder/interface conditions','Effective coefficients can absorb interface mismatch')
    pd.DataFrame(requirements).to_csv(ROOT/'audit/physical_parameter_requirements.csv',index=False)
    identifiability=r'''# Parameter identifiability

The finite-layer core depends on a=1+K/S and optical depth u=t sqrt(K(K+2S)). For any positive c, replacing (K,S,t) by (cK,cS,t/c) preserves K/S and u. The complete predicted spectrum is identical. Absolute K, S and physical t therefore cannot all be recovered without an independent scale constraint.

Even a known matched substrate gives only one backed-reflectance observation per wavelength. A state with L reflectance bands has 2L unknown coefficient values plus an unknown shared thickness. Fixing thickness still leaves L observations for 2L coefficient values. Smoothness or priors can select an estimate but do not independently establish the actual material coefficients. If R is truly R_infinity, K/S can be inferred, while S and thickness remain unresolved.

## Synthetic evidence

results/scale_nonidentifiability.csv uses five exact scale transformations. Their maximum spectral differences are at floating-point precision. results/single_wavelength_nonidentifiability.csv changes K/S as well as thickness on a fixed substrate and fixed S, reproducing the same reflectance through four distinct parameter sets. The latter is a synthetic algebraic example, with no CSP fitting or test-label use. The local Jacobian with respect to log(K),log(S),log(t) has rank1 and a two-dimensional nullspace for a single scalar reflectance.

## What is required for forward prediction

Absolute micrometer thickness is not always essential if independently calibrated dimensionless optical-layer parameters Kt and St, or equivalent free-layer reflectance/transmittance, are available for a reproducible application. The current dataset has neither independently calibrated Kt/St nor paired R/T or matched-background records. Candidate silk reflectance reduces one potential unknown only after backing and geometry matching are established. It does not separate layer absorption, scattering and thickness.

## Training-calibrated alternatives

Multiple combination spectra could constrain a carefully defined effective model under verified preparation rules, matched substrates and explicit scale/regularization assumptions. Observation counts alone do not validate those assumptions. Current layer order and thickness metadata are incomplete. A future training-only calibrated physical model would be a separate experiment, with validation-based choices and one final test. This stage selects feasibility branch C and performs no such calibration.
'''
    (ROOT/'audit/identifiability_analysis.md').write_text(identifiability,encoding='utf-8')
    measurement='''# Minimal additional measurement plan — proposed, not executed

1. Recover the original preparation sheet. Confirm MM/MN/NN mechanisms, MN upper/lower order, nominal1:1 mass/volume definition, drying sequence, binder recipe, substrate and Shell White backing, and reflectance geometry/specular settings. Link each verified group rule to sample IDs.
2. Measure the actual uncolored support with the final backing and binder under the same instrument geometry. The existing seven silk spectra are candidates pending that linkage. Distinguish instrumental baseline from actual R_substrate.
3. Pilot a small prespecified set covering mineral, dilution and formulation states. Include C5-1 to repeat the single/self discrepancy. Record dry application mass/area or thickness, drying and coating count. Replicates assess application variability.
4. Acquire a second independent optical constraint for each prepared layer. Options include diffuse reflectance plus transmittance, or the same reproducible layer measured against two known backgrounds when the geometry permits. Black/white references and coating thickness must be documented. A backed silk composite's effective properties require separating the support contribution before interpreting them as pigment-only coefficients.
5. If absolute thickness is unavailable, calibrate and label reproducible effective optical layers (Kt,St or R/T) instead of assigning physical inverse-length K/S units. Predict only controlled application units for which calibration is valid.
6. Validate held-out A-over-B and B-over-A coupons and repeated A applications. Use them for prospective model validation, with calibration and validation samples separate from the formal CSP test labels. Expand from pilot states to all48 only if the forward assumptions and numerical model pass these checks.
'''
    (ROOT/'audit/minimal_additional_measurements.md').write_text(measurement,encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    spectra=pd.read_csv(ROOT/'smoke/layer_order_spectra.csv')
    reference=spectra[spectra.implementation=='stable_reference']
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    ax.plot(reference.wavelength_nm,reference.A_over_B,label='A over B',color='#397C8C')
    ax.plot(reference.wavelength_nm,reference.B_over_A,label='B over A',color='#A66528')
    ax.set_xlabel('Wavelength (nm)');ax.set_ylabel('Reflectance');ax.set_title('Synthetic layer-order verification')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    save(fig,'synthetic_layer_order')
    substrates=pd.read_csv(ROOT/'audit/substrate_candidate_spectra.csv')
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for column in substrates.columns[1:]:
        ax.plot(substrates.wavelength_nm,substrates[column],linewidth=1,label=column)
    ax.set_xlabel('Wavelength (nm)');ax.set_ylabel('Measured reflectance');ax.set_title('Silk candidates — backing match unverified')
    ax.legend(frameon=False,ncol=2,fontsize=8);ax.spines[['top','right']].set_visible(False)
    save(fig,'silk_substrate_candidates')
    frozen=pd.read_csv(WORK/'experiments/formal/revision_round_20261116/comparison/inputs/archived_training_table.csv',float_precision='round_trip').set_index('Label')
    w=np.arange(360,781)
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for label,color in [('C5-1','#397C8C'),('C5-1+C5-1','#A66528')]:
        record=frozen.loc[label]
        r=record[[f'{x}nm_reflectance' for x in w]].to_numpy(float)/record[[f'{x}nm_baseline' for x in w]].to_numpy(float)
        ax.plot(w,r,label=label,color=color)
    ax.set_xlabel('Wavelength (nm)');ax.set_ylabel('Measured reflectance');ax.set_title('C5-1 original-record diagnostic')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    save(fig,'c5_self_pair_diagnostic')
    boundary=pd.read_csv(ROOT/'smoke/upstream_boundary_checks.csv')
    order_max=verification['layer_order'][0]['max_order_exchange_difference']
    c5=audit['c5_issue']
    report=f'''# 第二阶段有限厚度与分层 K–M 可行性报告

## 1. Executive Summary

已实际获取、固定版本并审计 painting_tools 与 Pigmento 源码，使用第二阶段隔离环境运行前向核心、混合和叠层适配器。正常参数下两者与独立传递矩阵参考一致，A/B顺序交换导致不同光谱。稳定参考核通过{verification['unit_tests_passed']}项测试，原上游的极厚层溢出和零系数边界偏差已独立记录。

当前选择 **情况C**。48个实测单状态反射率、7个绢底候选样本和胶结剂配方记录可获得，但独立K/S、物理层厚或经标定光学厚度、匹配背衬条件和逐样本层序尚缺可靠记录。本阶段实际结果是源码复现、合成验证和物理参数可辨识性结论。

## 2. Open-source Implementation Audit

painting_tools 固定commit `{original[pt]['commit']}`，代码LICENSE为MIT，setup.py的Apache分类字段与之不一致。Pigmento 固定commit `{original[pg]['commit']}`，许可限制非商业研究/非商业使用。完整许可保留在external目录，逐文件哈希和git状态用于确认源码未修改。

painting_tools 原包初始化会导入OpenCV等图像依赖；本次用私有包命名空间加载未修改的kubelka_munk.py和math.py，CPU JAX x64执行其原始公式。Haiku图像优化未运行。Pigmento面向Python2.7，本次对三项数学函数做内存语法兼容提取，去掉装饰器并提供NumPy后端。原公式、clamp和coth保留。适配范围及逐项Supported/Partially supported/Not supported/Unverified结论见open_source_capabilities.csv及两个source_audit.md。

两者核心均可执行(K,S,t,R_substrate)到完整反射光谱。painting_tools原生Painting允许显式基底，默认值为白底；Pigmento核心允许传基底，但图像layer objective从白底开始。混合与叠层通过不同操作实现。两者核心均不直接返回透射率，本项目stable_reference.py另由双通量方程推导R/T用于交叉验证。

后续优先采用painting_tools式的模块化参数接口，配合已独立验证的稳定数值核。其MIT代码许可、显式基底与独立混合/叠层结构更便于维护。两套原代码的高层图像反演任务都未被解释为CSP真实材料参数标定。

## 3. CSP-Dataset Preparation Protocol

冻结数据及编号规则哈希已核验。896条组合全部建立preparation_protocol_audit.csv，材料分组、输入状态与配方来源可追踪。冻结规则包含胶水比例、颜料/胶比例、温度、稀释和部分配方记录。这些是状态制备记录，缺少对应干膜厚度和每面积施加量。

尚未找到能确认MM分层、MN分层、NN预混以及MN上下层顺序的原始协议。A+B无序编号本身不提供物理层序，各组合机制与上/下层字段均保留Unknown。用户提供的组级背景作为待核实描述，未生成逐样本层序。

实际找到batch11的silk-01至silk-07七个原始xlsx及其baseline.xlsx，逐值匹配Lab基底总表。它们是有效的实测基底候选记录，Shell White背衬、胶结和测量几何与最终组合是否一致仍未确认。substrate_candidate_audit.csv与原始路径/哈希保留该证据，未把基底赋值为1。

## 4. Parameter Identifiability

有限层公式依赖K/S和 t*sqrt(K(K+2S))。把(K,S,t)变换为(cK,cS,t/c)，光谱保持不变。合成例中5组尺度变换的最大光谱差异为{verification['scale_invariance_max_difference']:.3e}。另有4组不同K/S和厚度在同一S与同一基底上产生相同单波长反射率，详见single_wavelength_nonidentifiability.csv。单波长对log(K),log(S),log(t)的Jacobian秩为1，存在两个不可辨识方向。

即使基底已知，单一背衬上的每波长反射率仍只有一个方程，而K和S是两个波长相关未知量。无穷厚假设成立时可确定比值，独立K、S与层厚的尺度仍需额外约束。前向预测也可使用独立标定的Kt、St或等效层R/T，未必需要绝对微米厚度，但当前这些光学层参数同样尚未取得。训练组合数据可以支持后续有效参数研究，前提是工艺模型、尺度约束和验证流程事先明确。

## 5. Forward-model Verification

隔离环境为Python{environment['python']}、NumPy{environment['packages']['numpy']}、SciPy{environment['packages']['scipy']}、JAX{environment['packages']['jax']}，CPU x64。原项目虚拟环境未安装依赖。pip freeze、pyvenv.cfg、测试输入和输出分别保存于audit和smoke目录。

{verification['unit_tests_passed']}项测试覆盖独立矩阵指数核对、有限层、零厚度、无限厚极限、纯吸收/散射、能量平衡、非零基底、上下层交换、重复同层、混合、波长网格、非法参数及尺度不变性，均通过。另保存21条原代码/稳定参考的边界检查，结果见下表。这些合成参数不代表任何CSP颜料。

'''
    report+=markdown(boundary[['case','implementation','finite','in_physical_range','max_abs_error_vs_stable_reference']],
        ['case','implementation','finite','in_physical_range','max_abs_error_vs_stable_reference'])
    report+=f'''
正常参数下painting_tools与参考最大差异约1.51e-6，Pigmento约1.11e-16。painting_tools的EPS使零厚度相对基底偏差约1.05e-5。大光学厚度下原cosh/sinh与exp-coth均返回NaN；零吸收/零散射极限还暴露painting_tools明显偏差。参考核通过tanh/sech等价形式避免这些数值问题。原始输出和局限均保留，未将稳定参考当作未修改的第三方实现。

同一合成A/B交换顺序，参考最大反射率差为{order_max:.6f}，两套上游核心也出现约0.14972的差异。叠加两次A与一次2t厚度A一致，最大差异{verification['repeated_layer_matches_double_thickness_max_error']:.3e}，与一次t厚度A则不同。这体现有限厚度叠层的顺序和厚度效应。

## 6. CSP-Dataset Feasibility

情况C的依据是当前物理参数约束不足。计算公式和已运行适配器具备所需前向能力，但无法由48条单基底反射率唯一确定各状态的真实K、S和t，且实际分层机制/层序、匹配基底仍未核实。当前没有科学可信的独立参数输入可供正式134样本前向预测。本阶段未进行训练集有效参数拟合或测试目标反向标定。

## 7. Experimental Results

本阶段结果是明确参数的合成前向验证与真实记录审计。真实数据的新增有限厚度/分层预测精度表为空，results/feasibility_decision.json明确记录该分支未执行。

第一阶段既有结果从五个保存预测重新核验，固定134样本平均ΔE76为14.906633，MM/MN/NN分别15.358690、15.510356、12.828665。组差异是已观测的统计事实。缺少已核实工艺规则时，不能据此建立NN预混机制的因果结论。分层、散射、透射和基底可能影响近似误差，其各自作用尚未被本数据分离。

### C5-1 自组合核查

单状态原始记录来自batch02/C5-1.csv，自组合来自batch06/C5-1+C5-1.csv。两条冻结记录及各自baseline与对应原始文件均逐值一致，96条单状态/自组合原始映射全部通过。C5两记录的Lab差为{c5['frozen_target_vs_single_de76']:.6f}，可见光校正反射率最大差为{c5['max_corrected_spectral_difference_360_780']:.6f}。独立重算的Lab分别与冻结标签吻合到约1e-10精度。

因此差异已经存在于原始测量记录，当前读取映射和Lab转换可核实。重复施涂、厚度、批次/基底或实验差异的具体原因仍未确认。其余47条冻结自组合与单状态Lab相同。原始标签均保留，自组合误差未被强制归零。

## 8. Limitations and Additional Measurements

优先恢复MM/MN/NN制备协议、MN层序、名义1:1的计量定义和仪器几何。确认七条绢底记录是否具有相同Shell White背衬条件，必要时重测匹配未上色基底。随后对少量预先选定状态进行已知干膜厚度或可重复施加单位的R/T或双已知背衬测量。若先标定有效Kt/St，应明确单位与适用涂布条件，并通过A-over-B、B-over-A和重复涂层样本独立验证，再扩展48状态。详细操作建议见minimal_additional_measurements.md。

## 9. Reviewer 02 Implications

可据此说明有限厚度和有序分层K–M前向模型确实存在，且已在给定参数下复现。第一阶段结果衡量的是等权、无限厚代理的具体近似。当前尚缺独立光学层参数和经过核验的工艺顺序，更完整模型的真实验证应以材料标定为前提。

建议保留第一阶段物理参考基线并讨论适用性，将第二阶段源码/合成验证和参数需求作为研究依据。实际性能差异与可能的物理解释应分别表述。REVIEWER02_TECHNICAL_SUMMARY.md提供英文技术依据，论文和已有回复文件保持原内容。

## Reproducibility and integrity

README列出固定仓库版本、依赖与全部运行命令。external保留原许可，适配器和稳定参考均位于src。audit含源码能力表、参数矩阵、逐组合工艺表、绢底与自组合证据。smoke含合成参数、每波长期望/实际结果和测试日志。所有参数选择均为前向合成验证设计，未依据CSP测试误差选取。
'''
    (ROOT/'REPORT.md').write_text(report,encoding='utf-8')
    implications='''# Technical implications for Reviewer 02

Finite-thickness and ordered-layer K–M forward formulations are available in both audited repositories. Their spectral forward cores were executed on explicitly synthetic parameters and checked against an independent two-flux transfer-matrix calculation. Exchanging the upper and lower layers changed the predicted reflectance, and repeated application of a layer increased its optical thickness. Raw upstream implementations exhibited numerical limitations at extreme optical depth, which are documented separately from the stable reference implementation.

For CSP-Dataset, measured single-state reflectances, preparation ratios and seven silk-substrate candidate spectra are available. Independent absorption/scattering or calibrated optical-layer parameters, thickness information, matched backing conditions and verified application order remain incomplete. Single backed reflectance does not uniquely identify these parameters. The present evidence therefore supports reporting the existing simplified K–M approximation with explicit assumptions and treating more complete layered prediction as a calibration-dependent extension. Material-group error differences alone do not establish a preparation-mechanism effect. No new finite-layer accuracy claim is made from arbitrarily assigned material parameters.

This file provides technical research evidence for a future response. It does not record manuscript edits or a newly completed real-sample layered-prediction experiment.
'''
    (ROOT/'REVIEWER02_TECHNICAL_SUMMARY.md').write_text(implications,encoding='utf-8')
    (ROOT/'results/feasibility_decision.json').write_text(json.dumps({'branch':'C','real_CSP_layered_predictions_performed':False,
       'training_calibration_performed':False,'test_targets_used_for_parameter_fitting':False,
       'reason':'Independent optical-layer parameters and verified layer/substrate preparation metadata unavailable',
       'measured_substrate_candidates':7,'verified_layer_order_records':0},indent=2),encoding='utf-8')
    readme='''# Finite-thickness and layered K–M feasibility research

All stage2 files are isolated in this directory. The original projects and the first-stage baseline are protected by audit/integrity_before.json. The two external repositories are pinned by commit and their tracked files remain unchanged. See audit/repository_provenance.csv for licenses and scope.

## Environment

The local .venv was created using E:/python/python.exe -m venv. include-system-site-packages is false. Only this environment received dependencies. Exact versions are audit/pip_freeze.txt. Recreate with

```powershell
E:/python/python.exe -m venv physical_layer_km_20261116/.venv
$env:PIP_CACHE_DIR = Join-Path (Get-Location) 'experiments/physical/physical_layer_km_20261116/cache/pip'
physical_layer_km_20261116/.venv/Scripts/python.exe -m pip install -r physical_layer_km_20261116/audit/pip_freeze.txt
```

For a fresh checkout, clone the official repositories into external/ and check out the exact commits recorded in repository_provenance.csv. Existing repository snapshots are already present, so no Git state changes are needed for this completed run.

## Run from the workspace root

```powershell
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/audit_csp.py
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/verify_forward.py
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/build_reports.py
physical_layer_km_20261116/.venv/Scripts/python.exe -B physical_layer_km_20261116/protect.py
```

protect.py already has a baseline and now checks it. A fresh independent experiment directory should record its baseline before running analysis. -B prevents bytecode writes into imported external and existing source. JAX/Matplotlib caches are directed into this stage2 directory.

painting_tools_adapter.py executes unmodified JAX core files through a private import namespace to bypass unrelated package initializers. pigmento_adapter.py extracts only the licensed forward math using documented Python3/NumPy compatibility changes. stable_reference.py is a separate numerically stable reference. It is not an unchanged upstream implementation. Full image optimization pipelines, automatic differentiation and real CSP parameter calibration are outside the executed scope.

The result is feasibility branch C. All forward examples are synthetic. The data audit contains actual record checks and candidate substrate spectra. No calibrated real CSP finite-layer predictions have been generated.
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    print('Generated source audits, 896 protocol rows, requirements, identifiability report and three figures.')
