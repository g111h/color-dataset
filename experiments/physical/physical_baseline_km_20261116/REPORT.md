# Simplified single-constant K–M baseline

## A. 数据与来源核验

使用正式五种子实验的冻结数据，944行中含48条单状态和896条唯一无序组合，包含48条自组合。数据哈希为 `004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`。沿用保存的628/134/134划分和五种子0、1、2、3、42，逐一比对测试ID、输入状态和真实Lab。正式测试组为MM56、MN51、NN27。

原始光谱覆盖200–800 nm、1 nm间隔。小数反射率按样本读数/baseline计算。K–M与颜色积分使用360–780 nm、1 nm实测网格。单状态所用反射率范围为0.033959–0.964004。完整表中发现2491个非物理比值，单状态185个，所用单状态波段异常数为0。异常均在audit/out_of_range_readings.csv显式列出。评估网格内没有输入裁剪、缺失补值或光谱外推。

## B. 物理模型与实现参数

采用以下变换及固定等权混合。

$$F(R)=\frac{(1-R)^2}{2R},\qquad F_{mix}=0.5F(R_A)+0.5F(R_B)$$

$$R_{pred}=\frac{1}{1+F_{mix}+\sqrt{F_{mix}^2+2F_{mix}}}$$

实现使用稳定的倒数形式与hypot计算根号。反射率下限保护为epsilon=1e-8，实际输入触发数为0。0.5权重是相等有效散射贡献的近似假设，其值预先固定。预测使用实测单状态反射率作为无限厚度反射率的代理。1:1实验配比与相等光学散射贡献之间缺少独立标定。所有样本都采用同一公式，未拟合吸收系数、散射系数、层厚或混合权重。

无限厚度K/S关系和基底/有限层厚的作用可参见Hecht对漫反射模型的论述。这里的输入来自实际颜料—绢底体系，将其代入该关系保留了近似性质。[Hecht, 1976](https://pmc.ncbi.nlm.nih.gov/articles/PMC5293523/)

另计算直接反射率均值对照 R_mean=0.5R_A+0.5R_B，再用相同色度转换计算Lab。CIELAB mean则读取正式实验的单状态Lab均值预测，两种平均操作的结果分别报告。

## C. 正确性与数据一致性

7项单元测试通过，涵盖正逆变换、自组合恒等、交换对称性、物理范围、零值保护、异常输入拒绝和D65白/黑色度边界。极低反射率的往返测试显式设置与该测试范围相容的epsilon。日志位于audit/unit_tests.txt。

48个单状态均用原项目D65/2°转换器重算Lab，平均/最大ΔE76偏差为3.619e-11/6.890e-11。无经验颜色修正。Colour 0.4.6的ASTM E308入口对1 nm数据采用积分方法，XYZ采用0–100标尺，进入Lab前除100。光源标准数据的内部网格对齐警告保存在data_audit.json，输入反射率完整覆盖实际积分范围。[Colour 0.4.6 documentation](https://colour.readthedocs.io/en/v0.4.6/generated/colour.sd_to_XYZ.html)

全部896条组合均可无歧义映射到两个单状态，48条自组合保留，mapping_issues.csv为空。与正式记录比较时，真实Lab使用其保存的float32值，保证逐样本评估一致。色度一致性检查使用冻结表的原始双精度Lab。

## D. 五种子预测结果

五个保存的测试集完全相同。K–M与反射率均值是确定性方法，每个种子的134条预测完全一致，只有1组独特测试样本。逐种子数值位于summaries/per_seed_metrics.csv，全部9项指标和样本标准差位于overall_metrics.csv。确定性方法的跨种子SD为0，代表本固定测试集上的重复计算一致性。报告使用134个独特测试组合，未把670次重复记录当作独立样本计算置信区间。

## E. 与正式模型比较

| Model | Test n | Mean ΔE76 | Median ΔE76 | P95 ΔE76 | ΔE76 below 5 (%) | Mean ΔE00 | MAE Lab |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CSP-Net | 134 | 5.643 ± 0.091 | 5.041 ± 0.249 | 12.088 ± 0.402 | 50.000 ± 3.656 | 4.158 ± 0.106 | 2.802 ± 0.052 |
| Optical-only symmetric MLP | 134 | 6.671 ± 0.107 | 5.608 ± 0.099 | 14.090 ± 0.707 | 42.388 ± 3.998 | 4.790 ± 0.143 | 3.334 ± 0.027 |
| Asymmetric-concatenation MLP | 134 | 5.921 ± 0.057 | 4.972 ± 0.118 | 13.378 ± 0.353 | 50.448 ± 1.873 | 4.320 ± 0.057 | 2.971 ± 0.031 |
| CIELAB mean | 134 | 13.631 | 12.649 | 27.249 | 8.955 | 10.071 | 6.906 |
| Simplified single-constant K–M baseline | 134 | 14.907 | 12.811 | 31.367 | 14.179 | 11.265 | 7.260 |
| Reflectance mean | 134 | 16.258 | 14.770 | 32.182 | 11.194 | 11.491 | 8.279 |

学习模型列为五次训练的均值±样本SD，确定性方法列为固定测试集指标。三种学习模型的保存预测均独立重算并与正式统计逐项核验。跨模型逐样本和逐种子配对差值保存在paired_sample_differences.csv与paired_seed_differences.csv，未作统计显著性推断。

## F. 分组分析与误差案例

| Group | n | de76_mean | de76_median | de76_p95 | de00_mean | de00_median |
| --- | --- | --- | --- | --- | --- | --- |
| MM | 56 | 15.359 | 13.840 | 31.382 | 11.671 | 10.624 |
| MN | 51 | 15.510 | 13.372 | 32.616 | 11.381 | 8.854 |
| NN | 27 | 12.829 | 12.786 | 21.961 | 10.203 | 10.839 |

K–M的NN平均误差低于MM与MN，但组样本数和组成不同。这个材料分组结果支持描述性比较。实际layered/premixed标签缺失，当前结果无法建立工艺分层后的误差比较或把差异归因于特定散射机制。

| self_pair | same_pigment_class | n | de76_mean | de00_mean |
| --- | --- | --- | --- | --- |
| False | False | 124 | 15.7189446416 | 11.8989757975 |
| False | True | 8 | 6.04245831252 | 4.24833205052 |
| True | True | 2 | 5.26636413384e-07 | 3.39142008151e-07 |

冻结数据中47/48条自组合的Lab与对应单状态完全相同，47/48条自组合的原始光谱也相同。C5-1+C5-1的Lab与单状态差异为8.636，差异来源未独立确认。正式测试集仅包含两条自组合C1-2+C1-2、C3-2+C3-2，二者目标与输入单状态匹配，K–M预测误差仅有数值精度量级。其余不同状态的同颜料类别组合8条，不同颜料类别组合124条。全部样本沿用冻结定义，未修改标签或删去有利/不利样本。

最大/最小误差案例见error_cases.csv。代表性光谱图包括低误差非自组合、最高误差组合和一条自组合。目标光谱仅用于事后绘图。

| case | sample_id | group | de76 | de00 |
| --- | --- | --- | --- | --- |
| lowest_error | C1-2+C1-2 | MM | 3.63815037789e-07 | 2.82133348003e-07 |
| lowest_error | C3-2+C3-2 | MM | 6.89457788979e-07 | 3.96150668299e-07 |
| lowest_error | C7-2+C7-3 | MM | 0.900077152047 | 0.730623681704 |
| lowest_error | C4-4+C12-2 | MN | 1.13289107739 | 0.797987714529 |
| lowest_error | C1-3+C6-1 | MM | 1.63398003719 | 1.64614822969 |
| highest_error | C4-4+C6-1 | MM | 46.7830666024 | 32.3379735811 |
| highest_error | C5-3+C8-1 | MN | 40.6250607252 | 42.0569452839 |
| highest_error | C2-4+C5-2 | MM | 39.7499364884 | 30.6838326131 |
| highest_error | C3-3+C6-3 | MM | 35.2155378867 | 26.1330384554 |
| highest_error | C5-3+C10-4 | MN | 34.8079296161 | 24.6938828697 |

## G. 物理适用性与限制

均匀、漫散射、光学厚度充分的预混颜料层更接近单常数K–M变换的理想条件。本数据没有独立验证这些条件。实际工艺涉及分层时，层顺序、透射、底层和绢底的贡献需要额外描述。矿物颗粒尺度、遮盖力、有机色料透射和胶结剂都可能改变有效光学行为。现有实验未分离这些因素，因此它们作为可能的模型失配来源讨论。

paired baseline读数的存在不等于取得了绢底或Shell White背衬在匹配涂层条件下的独立光学标定。单状态反射率也未被确认等于R_infinity。未知的独立K、S、有效层厚以及工艺信息限制了完整双常数或分层模型的可识别性。现有反射率数据足以计算透明定义的固定等权近似参考。

## H. Reviewer 02 回应依据

1. 实测反射率、标准D65/2°颜色积分和明确的单常数变换可在现有数据上实施并复现。
2. 等散射贡献、无限厚度和均匀预混条件均缺少材料层面的独立验证，1:1配比本身不足以建立这些假设。
3. 当前缺少匹配的透射率、双背衬/厚度系列和逐样本层序记录，完整K/S及有限厚度标定仍需额外材料测量。
4. 简化K–M可作为无拟合参数的物理启发参考。当前平均ΔE76为14.907，直接反射率均值为16.258，CSP-Net为5.643±0.091。K–M的表现与其具体假设及数据条件共同相关。
5. 建议将方法、假设、整体与分组结果写入补充材料，并在正文简要引用。表述应限定为Simplified single-constant K–M baseline。

### English technical summary

A simplified single-constant K–M baseline was evaluated using measured single-state reflectances from the frozen CSP-Dataset. Equal-weight averaging in the transformed domain was followed by the stable inverse transform and the existing D65/CIE 1931 2° colorimetric conversion. On the shared 134-sample test set, mean Delta E76 was 14.907 and mean Delta E00 was 11.265, compared with 5.643 ± 0.091 mean Delta E76 for CSP-Net across five training seeds. Direct reflectance averaging yielded 16.258 mean Delta E76. The spectral baselines are deterministic and give identical predictions for the five saved instances of the same test set. The equal effective-scattering and infinite-thickness assumptions remain approximations for the measured pigment–silk system. Sample-level layered/premixed annotations were unavailable, limiting process-specific interpretation. Full finite-thickness or multilayer calibration would require additional optical and preparation measurements.

## 文件、复现与完整性

新代码和结果均位于physical_baseline_km_20261116。首次运行命令为 `.venv/Scripts/python.exe -B physical_baseline_km_20261116/run.py`，已有本目录结果时用 `run.py --recheck` 复核。报告和图表命令为 `.venv/Scripts/python.exe -B physical_baseline_km_20261116/build_report.py`。测试命令为 `.venv/Scripts/python.exe -B physical_baseline_km_20261116/tests/test_km_baseline.py`。

完成核验时保护6126个原有文件，内容与开始前一致，原有目录无新增文件，Git状态一致。计算未训练CSP-Net、未拟合权重、未改变任何原始数据或论文。实际运行依赖版本见audit/environment.json，代码与输入哈希见data_audit.json和integrity_before.json。原有工艺测量记录的缺口和自组合标签差异均已列入报告。
