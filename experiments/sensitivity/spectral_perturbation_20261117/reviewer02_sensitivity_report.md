# 光谱假设扰动敏感性分析

## 目的与实际完成情况

评估指定光谱扰动下的颜色目标变化、固定预测的评价敏感性，以及训练标签扰动后的预测性能。完成896个组合的颜色转换核查、每水平100次Monte Carlo、五个固定模型预测的目标敏感性，以及4水平×5种子的20次正式训练。另完成2轮试运行，单独保存且未进入统计。

## 真实数据与计算设置

冻结原始表包含48个单状态和896个组合，原始光谱为200–800 nm、1 nm间隔。小数反射率等于样品读数除以配对baseline。沿用项目360–780 nm、1 nm的颜色转换网格、D65与CIE 1931 2°观察者，关闭平滑。该网格896条光谱均有效，范围为0.029404–0.964004。全200–800 nm范围存在2306个越界校正比值，均位于颜色转换区间之外，记录在audit/full_grid_out_of_range.csv。网络输入光谱仍为340–780 nm、5 nm间隔，和本次颜色积分网格分别记录。

逐条调用原项目转换函数重算全部896个未扰动Lab，平均/最大ΔE*ab差为3.925e-11/8.154e-11。批量计算复用原项目xyz_basis_matrix及相同XYZ_to_Lab步骤，与原逐条函数的最大分量差为2.776e-13。每个水平另抽取20条扰动光谱直接交叉核对。

## 扰动及统计定义

每个样品独立抽取ε~Uniform(-p,p)，同一样品所有颜色转换波长共用该ε，R′=clip(R(1+ε),0,1)。实验A每个水平100次独立模拟，以每次模拟的Mean/Median/P95为统计单位，报告模拟均值、样本SD及2.5%–97.5%分位模拟区间。区间描述指定模拟器的重复结果。固定模型分析将同一模拟目标用于五个已保存模型，先在每次MC内对五个模型的指标取平均，再在100次MC之间汇总，逐模型记录也完整保存。

实验B训练种子固定为0、1、2、3、42。每个水平和种子生成独立训练扰动实例，该实例在整个训练中固定。扰动随机数使用独立Generator，模型初始化不受其随机数消耗影响，逐种子初始化哈希与0%组一致。仅替换628条训练组合的目标，48个单状态输入、验证/测试原始记录固定。输入标准化与正式checkpoint逐值一致，目标标准化按原流程用该组训练标签拟合。原训练函数负责网络、AdamW、MSE、学习率调度、梯度裁剪和验证集选模，使用相同超参数与628/134/134划分。网络每状态107维，共128067个可训练参数，pigment hidden/output为64/64，pair hidden为128，残差块为2，dropout=0.02。最大300轮，batch=64，AdamW学习率0.002、weight decay=0.001，MSE，梯度裁剪5；调度factor=0.5、patience=20，早停patience=80、min_delta=0.0001。0%五次新训练的测试预测与正式五种子预测逐值一致。主指标以原测试记录的原始float32 Lab复算。

实验B报告五种子均值和样本SD，配对差值按相同种子比较。相对变化先逐种子计算100(Ep−E0)/E0，再求均值和SD。Student t区间为五个种子均值或配对差值均值的95%区间（df=4），样本量较小且条件于固定划分。

## 实验A目标变化

| p (±%) | Mean ΔE*ab | Median ΔE*ab | P95 ΔE*ab | Mean ΔE00 | Median ΔE00 | P95 ΔE00 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 [0.0000, 0.0000] |
| 1 | 0.1327 ± 0.0025 [0.1274, 0.1372] | 0.1273 ± 0.0042 [0.1185, 0.1341] | 0.2749 ± 0.0046 [0.2661, 0.2844] | 0.1039 ± 0.0019 [0.1000, 0.1074] | 0.1010 ± 0.0033 [0.0942, 0.1064] | 0.2093 ± 0.0021 [0.2046, 0.2125] |
| 3 | 0.3954 ± 0.0067 [0.3822, 0.4076] | 0.3779 ± 0.0107 [0.3574, 0.3993] | 0.8215 ± 0.0149 [0.7911, 0.8475] | 0.3096 ± 0.0051 [0.2996, 0.3188] | 0.2994 ± 0.0090 [0.2827, 0.3175] | 0.6266 ± 0.0067 [0.6131, 0.6400] |
| 5 | 0.6585 ± 0.0129 [0.6330, 0.6809] | 0.6289 ± 0.0203 [0.5915, 0.6634] | 1.3716 ± 0.0228 [1.3360, 1.4206] | 0.5154 ± 0.0100 [0.4962, 0.5326] | 0.4987 ± 0.0166 [0.4670, 0.5255] | 1.0446 ± 0.0123 [1.0247, 1.0709] |

前三个及后三个统计分别对应CIE 1976与CIEDE2000。每格为MC均值±SD [95%模拟区间]。

| p (±%) | Group | N | Mean ΔE*ab | Mean ΔE00 |
| --- | --- | --- | --- | --- |
| 0 | MM | 406 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 0 | MN | 280 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 0 | NN | 210 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 1 | MM | 406 | 0.1245 ± 0.0036 | 0.0972 ± 0.0027 |
| 1 | MN | 280 | 0.1366 ± 0.0047 | 0.1069 ± 0.0037 |
| 1 | NN | 210 | 0.1434 ± 0.0055 | 0.1131 ± 0.0043 |
| 3 | MM | 406 | 0.3734 ± 0.0103 | 0.2914 ± 0.0078 |
| 3 | MN | 280 | 0.4068 ± 0.0136 | 0.3181 ± 0.0106 |
| 3 | NN | 210 | 0.4230 ± 0.0171 | 0.3335 ± 0.0133 |
| 5 | MM | 406 | 0.6199 ± 0.0190 | 0.4829 ± 0.0148 |
| 5 | MN | 280 | 0.6771 ± 0.0252 | 0.5299 ± 0.0195 |
| 5 | NN | 210 | 0.7082 ± 0.0255 | 0.5587 ± 0.0200 |

## 固定模型的目标敏感性

| p (±%) | Mean prediction ΔE*ab | Mean prediction ΔE00 | Change ΔE*ab | Change ΔE00 |
| --- | --- | --- | --- | --- |
| 0 | 5.6434 | 4.1583 | +0.0000 | +0.0000 |
| 1 | 5.6443 | 4.1592 | +0.0009 | +0.0008 |
| 3 | 5.6632 | 4.1729 | +0.0198 | +0.0146 |
| 5 | 5.6892 | 4.1944 | +0.0457 | +0.0361 |

这些结果衡量固定预测相对于扰动参考标签的指标变化。五个模型在各次MC内平均，训练权重固定。

## 实验B训练目标扰动

| p (±%) | MAE Lab | Mean ΔE*ab | Median ΔE*ab | P95 ΔE*ab | ΔE*ab <5 (%) | Mean ΔE00 | P95 ΔE00 | Paired mean ΔE*ab change [95% CI] | Paired relative change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.8019 ± 0.0523 | 5.6434 ± 0.0911 | 5.0414 ± 0.2492 | 12.0880 ± 0.4021 | 50.0000 ± 3.6560 | 4.1583 ± 0.1056 | 9.0766 ± 0.4312 | +0.0000 [+0.0000, +0.0000] | +0.00 ± 0.00% |
| 1 | 2.7734 ± 0.0779 | 5.5825 ± 0.1681 | 4.9304 ± 0.2906 | 11.7805 ± 0.5262 | 50.4478 ± 3.9700 | 4.1071 ± 0.1851 | 8.7312 ± 0.5067 | -0.0609 [-0.2942, +0.1724] | -1.06 ± 3.33% |
| 3 | 2.8373 ± 0.0323 | 5.6811 ± 0.0615 | 5.1345 ± 0.2116 | 11.8713 ± 0.2538 | 48.0597 ± 2.6173 | 4.1804 ± 0.0493 | 9.0130 ± 0.4164 | +0.0377 [-0.0974, +0.1727] | +0.69 ± 1.92% |
| 5 | 2.8626 ± 0.0476 | 5.7406 ± 0.0761 | 5.1013 ± 0.1218 | 12.4942 ± 0.6121 | 48.8060 ± 2.0163 | 4.2502 ± 0.1121 | 9.6752 ± 0.3803 | +0.0972 [-0.0779, +0.2723] | +1.75 ± 2.54% |

所有指标均按原始测试标签计算，真实改善或降低均保留。原始测试标签是固定测量参考。

## 图表与复现

Figure S1展示各组平均目标色差与95%模拟区间，Figure S2展示五种子的测试指标与均值±样本SD。两图横轴明确标为simulated perturbations。CSV保留完整精度。inputs保存已核验光谱及MC系数，runs保存训练标签、噪声系数、配置、日志、权重、逐样本预测和完成标记。运行环境为已有Python 3.10.9、PyTorch 2.13.0+cpu，精确版本在audit/environment.json。

5项单元测试、20个run的测试目标与指标复算、来源及文件保护检查均通过。共6508个受保护既有文件保持一致。

## 中文解释与局限

结果量化了指定整体光谱幅度扰动下的敏感程度。单位置采集、真实空间分布和仪器重复性仍缺少直接重复观测，模拟幅度由实验设计指定。幅度缩放对色层厚度、散射与纹理引起的波长相关变化覆盖有限。固定测试集、五个训练种子和单个噪声实例/种子限制了训练结果的推广范围。可依据表中实际变化描述性能，跨扰动水平的变化可能不单调，且训练随机性与标签扰动实例共同作用于观察到的差异。

## Additional model evaluation

We evaluated sensitivity to hypothetical spectral perturbations using the archived D65/CIE 1931 2° colorimetric pipeline. For each sample, one multiplicative coefficient was drawn uniformly within ±0%, ±1%, ±3%, or ±5%, followed by clipping reflectance to [0, 1]. Each level used 100 independent Monte Carlo realizations. At ±5%, the mean target shifts across 896 combinations were 0.6585 in CIE 1976 color difference and 0.5154 in CIEDE2000. We additionally trained CSP-Net at each level using seeds 0, 1, 2, 3, and 42, with perturbations applied only to the 628 training targets and original validation/test observations retained. Mean test CIE 1976 errors at 0%, 1%, 3%, and 5% were 5.6434 ± 0.0911, 5.5825 ± 0.1681, 5.6811 ± 0.0615, 5.7406 ± 0.0761, respectively (mean ± sample SD across five seeds). Corresponding CIEDE2000 errors were 4.1583 ± 0.1056, 4.1071 ± 0.1851, 4.1804 ± 0.0493, 4.2502 ± 0.1121. Input scaling was held fixed, and target scalers were fitted to the training targets of each run. All model inputs and hyperparameters followed the frozen configuration, and checkpoints were selected using the original validation criterion. Paired seed differences and conditional intervals are provided in the supplementary data. Empirical measurement repeatability was not assessed. Sensitivity to hypothetical spectral perturbations was evaluated computationally. The assumed perturbation bounds were not estimated from instrument repeats or spatial measurements. Uniform sample-wise gains do not represent the full wavelength-dependent response of pigment thickness, scattering, texture, or spatial heterogeneity. Original measured test labels were fixed reference observations and may contain measurement error. The Monte Carlo intervals are conditional on the specified simulator, and the five-seed training intervals are conditional on one fixed data partition. At nonzero levels, between-run variability includes training-seed variation and distinct perturbation realizations.

## Reviewer 02 response draft

We thank the reviewer for raising the potential influence of local pigment distribution, thickness, and silk texture on single-position spectral measurements. Because repeated spatial measurements of the original specimens were unavailable, we added a computational spectral-perturbation sensitivity analysis. The unperturbed colorimetric conversion agreed with archived labels to a maximum CIE 1976 difference of 8.15e-11. We evaluated 100 Monte Carlo realizations per perturbation level, fixed-prediction evaluation sensitivity, and 20 matched-seed training runs. At the ±5% simulated bound, mean target changes were 0.6585 (CIE 1976) and 0.5154 (CIEDE2000). Across five training seeds, original-label test CIE 1976 error changed from 5.6434 ± 0.0911 at baseline to 5.7406 ± 0.0761 at ±5%. These results characterize sensitivity under explicit hypothetical scenarios and do not establish empirical measurement repeatability. The assumed percentages describe simulation bounds. The appendix reports the complete results, paired differences, and limitations.

## Limitations statement

Empirical measurement repeatability was not assessed. Sensitivity to hypothetical spectral perturbations was evaluated computationally. The assumed perturbation bounds were not estimated from instrument repeats or spatial measurements. Uniform sample-wise gains do not represent the full wavelength-dependent response of pigment thickness, scattering, texture, or spatial heterogeneity. Original measured test labels were fixed reference observations and may contain measurement error. The Monte Carlo intervals are conditional on the specified simulator, and the five-seed training intervals are conditional on one fixed data partition. At nonzero levels, between-run variability includes training-seed variation and distinct perturbation realizations.
