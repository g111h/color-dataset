# 六种方法正式评估整合报告

## 数据来源与核验

采用 comparison 冻结数据，SHA-256 为 `004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`。944 行含 48 个单状态与 896 个组合。正式划分为 628/134/134，训练种子为 0、1、2、3、42。六种方法均与正式 134 个测试 ID、输入状态及保存的 float32 目标 Lab 逐值一致。共核对 26 份预测文件，含 15 份学习型模型、1 份 CIELAB mean 和两种光谱规则各 5 份重复记录。

正式逐样本来源为 revision_round_20261116/comparison/runs、revision_round_20261116/deterministic_reference 和 physical_baseline_km_20261116/runs。reviewer02_reconciled_20261116/baseline_per_seed.csv 与 baseline_summary.csv 覆盖三个学习型方法，数值与正式记录一致。CIELAB mean 的正式结果保存在 revision_round_20261116/deterministic_reference。现有独立表格还涉及状态留出分析。此次新增目录提供完整六方法版本。

两种光谱规则的输入均从同一冻结单状态记录读取原始读数及配对 baseline，按读数/baseline 得到小数反射率。按原函数重算 360–780 nm、1 nm 光谱后与保存 NPZ 核对，再用原 D65/1931 2°转换器复算 Lab，与保存预测一致。输入波段有效值范围内无需裁剪。

## 配置与参数量

| Model | Input | Prediction strategy | Trainable parameters |
| --- | --- | --- | --- |
| CIELAB mean | Measured single-state CIELAB | Arithmetic mean of the two CIELAB vectors | 0 |
| Optical-only symmetric MLP | CIELAB and reflectance 340–780 nm at 5 nm (92 features per state) | Shared MLP encoder, symmetric mean/absolute-difference/product fusion, CIELAB head | 53315 |
| Asymmetric-concatenation MLP | CIELAB, mesh, dilution, pigment property, 12 pigment-class indicators, reflectance 340–780 nm at 5 nm (107 features per state) | Ordered A/B concatenation (214 inputs), MLP CIELAB prediction | 35971 |
| Simplified single-constant K–M | Measured single-state reflectance 360–780 nm at 1 nm (421 channels) | Fixed equal-weight K–M transform averaging, inverse transform, D65/2° CIELAB conversion | 0 |
| Reflectance mean | Measured single-state reflectance 360–780 nm at 1 nm (421 channels) | Direct equal-weight reflectance averaging, D65/2° CIELAB conversion | 0 |
| CSP-Net | CIELAB, mesh, dilution, pigment property, 12 pigment-class indicators, reflectance 340–780 nm at 5 nm (107 features per state) | Shared residual encoder, symmetric mean/absolute-difference/product fusion, split CIELAB heads | 128067 |

Parameter counts were verified by reconstructing the saved architectures, loading each of the 15 checkpoints strictly, and counting requires_grad parameters. Spectral channel counts describe inputs.

参数量由 15 个 checkpoint 对应实际模型的 requires_grad 参数逐项计数，严格加载权重并核对正式记录。Optical-only 模型每状态有 92 个特征，完整特征模型每状态有 107 个特征，其中网络光谱为 89 个通道。

## 统计口径

每个学习型模型分别对五种子的 134 个预测计算 Mean、Median、P95 和严格小于 5 的百分比，再计算各统计量的种子算术均值及样本标准差（ddof=1）。确定性方法验证重复记录一致后保留单次指标，n_seeds=0，SD=N/A；五份保存记录对应一个独特测试集。P95 沿用 NumPy linear 分位数。百分比标准差单位为百分点。MAE_Lab 保留在逐种子辅助表。

## ΔE*ab

| Model | Mean | Median | P95 | <5 (%) |
| --- | --- | --- | --- | --- |
| CIELAB mean | 13.63 | 12.65 | 27.25 | 8.96 |
| Optical-only symmetric MLP | 6.67 ± 0.11 | 5.61 ± 0.10 | 14.09 ± 0.71 | 42.39 ± 4.00 |
| Asymmetric-concatenation MLP | 5.92 ± 0.06 | 4.97 ± 0.12 | 13.38 ± 0.35 | 50.45 ± 1.87 |
| Simplified single-constant K–M | 14.91 | 12.81 | 31.37 | 14.18 |
| Reflectance mean | 16.26 | 14.77 | 32.18 | 11.19 |
| CSP-Net | 5.64 ± 0.09 | 5.04 ± 0.25 | 12.09 ± 0.40 | 50.00 ± 3.66 |

## ΔE00

| Model | Mean | Median | P95 | <5 (%) |
| --- | --- | --- | --- | --- |
| CIELAB mean | 10.07 | 9.32 | 20.31 | 17.16 |
| Optical-only symmetric MLP | 4.79 ± 0.14 | 4.07 ± 0.08 | 10.35 ± 0.50 | 62.84 ± 0.97 |
| Asymmetric-concatenation MLP | 4.32 ± 0.06 | 3.60 ± 0.11 | 9.95 ± 0.09 | 70.75 ± 2.44 |
| Simplified single-constant K–M | 11.26 | 9.57 | 25.50 | 25.37 |
| Reflectance mean | 11.49 | 10.34 | 21.66 | 17.91 |
| CSP-Net | 4.16 ± 0.11 | 3.65 ± 0.18 | 9.08 ± 0.43 | 69.25 ± 1.93 |

Learning-based methods report the arithmetic mean ± sample SD (ddof=1) of the five per-seed statistics on one fixed 134-sample test set. Deterministic methods are evaluated once and training-seed SD is N/A. P95 uses linear interpolation. Threshold percentages use strictly <5. Percentage SD is in percentage points.

## 分组结果

| Model | Group | N | Mean ΔE*ab | Mean ΔE00 |
| --- | --- | --- | --- | --- |
| Simplified single-constant K–M | MM | 56 | 15.359 | 11.671 |
| Simplified single-constant K–M | MN | 51 | 15.510 | 11.381 |
| Simplified single-constant K–M | NN | 27 | 12.829 | 10.203 |
| Reflectance mean | MM | 56 | 18.420 | 12.522 |
| Reflectance mean | MN | 51 | 15.660 | 11.033 |
| Reflectance mean | NN | 27 | 12.902 | 10.220 |

六种方法的全部分组统计及对应种子 SD 保存在 baseline_group_comparison.csv，另保留逐种子分组表。K–M 的 MM/MN/NN 数量及均值与第一阶段记录一致。

## 数值一致性与模型适用性

全部 674 项数值检查通过。主表所有指标均从保存的预测和目标 Lab 复算，复用正式 driver 的 numerical_metrics 函数。CIEDE2000 采用 Colour 0.4.6 默认参考尺度、textiles=False。正式及最新审稿核验汇总均只作为交叉核对来源。配置、参数量、划分和 checkpoint 选择规则来自已核验的正式配置与实际权重。

各 run 的原训练器 metrics.json 或 original_function_result.json 使用 float32 汇总，与此次 float64 逐样本复算之间的最大绝对差为 3.72835018858e-06。CSP-Net 原训练器还将标准化目标逆变换后用于计算误差，存在 float32 往返舍入。按原精度和目标解码路径重算，60 项原训练器统计均逐值复现。差异记录在 original_precision_comparison.csv；正式 per_seed_metrics.csv 使用保存原始目标和 float64 指标，与当前复算一致。用户提供的三位小数核对表全部匹配，未发现测试版本或标签差异。第一阶段确定性方法的重复评估 SD=0 已按本次要求显示为 N/A。

Simplified single-constant K–M 使用实测单状态反射率作为无限厚度代理，固定等权 K–M 变换对应等有效散射贡献的近似，缺少独立材料标定。Reflectance mean 直接平均反射率后进行色度积分。两者可在当前记录上确定性计算，参数需求与统计性质已单独注明。第二阶段情况 C 的独立 K/S、厚度、匹配基底与真实层序约束仍不充分，完整有限厚度或分层模型的真实样本精度尚待标定后验证。

## 输出与文件保护

tables 包含配置、两种色差性能、统一长格式、逐种子、分组及逐种子分组 CSV，并提供两位小数 Markdown 和独立 LaTeX 片段。audit 包含来源哈希、26 份记录对齐、逐样本误差、参数计数、光谱核对及汇总一致性证据。README 提供复算命令。

最终 SHA-256 校验通过，6425 个受保护既有文件保持一致，既有目录新增文件数为 0。保护范围为既有项目文件，排除隐藏环境目录、cache、__pycache__ 和 node_modules；保护清单及结果保存在 audit。本次执行为已有记录重算与表格输出，训练次数为 0，绘图调用次数为 0。

## Technical implications for Reviewer 02

On the same frozen 134-combination test set, CSP-Net achieved mean CIE 1976 and CIEDE2000 errors of 5.643 ± 0.091 and 4.158 ± 0.106, respectively, across five training seeds. The corresponding deterministic errors were 13.631 and 10.071 for CIELAB mean, 14.907 and 11.265 for the simplified single-constant K–M approximation, and 16.258 and 11.491 for reflectance mean. All statistics were recomputed from saved predicted and target CIELAB values. Seed SD quantifies training variability conditional on the fixed partition. The K–M approximation uses measured reflectance proxies and fixed equal weights, with material calibration and finite-layer effects remaining limitations of its physical interpretation.
