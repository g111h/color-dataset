# 源码与历史实验审计

本报告先于新训练生成。历史 checkpoint 字段已读取，详见 historical_checkpoint_inventory.csv 和 audit_evidence.json。

1. 正式 CSP-Net 为 seed=42、split_seed=None（有效划分42），pair_hidden_dim=128。
2. 归档 cpu_seed_sweep/seed_0–3 有完整权重：pair_hidden_dim=128，但训练和划分 seed 一起改变。
3. cpu_tune_pair256_seeds/seed_0–3 同时改变 seed 和划分，pair_hidden_dim=256。
4. cpu_fixedsplit_pair256_seeds/seed_0–3 固定划分42，但 pair_hidden_dim=256，不能代替正式128维配置。
5. outputs/seed_sweep_flat_lab_results.csv 记录0–9，但其所列运行目录缺失，完整配置未证实；不能将该表与另一批0–3结果混合。
6. 正式 baseline、smoke、50轮检查及已有复现均为seed=42；未找到不同 seed 的学习型 baseline 记录。
7. 主项目及归档 aaa_final 相同哈希的权重是副本；同 seed 复现不计为新增独立 seed。
8. group_bootstrap_ci.csv 来自正式 checkpoint 的验证集 MM/MP/PP 组内样本重采样；不是训练 seed 的SD或CI。

## 源码证据（工作区相对路径和原始行号）

- color-dataset/src/color_mix/train.py:20–24：Python、NumPy、PyTorch CPU/CUDA seed；419–438：split_seed 回退；502：训练入口设seed。
- 同文件626–631：AdamW、ReduceLROnPlateau和MSE；683–708：仅验证平均ΔE76及min_delta选权重；713–717：早停和恢复最佳权重；810：保存training_args。
- color-dataset/src/color_mix/data.py:34–35,336–370：无序状态对分组、局部random.Random(seed)划分；不按训练随机状态隐式重划分。
- color-dataset_reproduce_520_currentcode_olddata/scripts/evaluate_baselines.py:358–463：原baseline训练、验证选择、恢复best_state和最终测试。
- 同文件601,646–680：只在整个main开始设seed一次，先optical、后concatenation。本次在每个模型初始化前独立设seed，是明确记录的seed控制变化。
- color-dataset/outputs/baselines_aaa_final/baseline_comparison.json:20–26,99–101,1633–1635：正式seed、划分、best/trained epochs。
- color-dataset/outputs/aaa_final/metrics.json:2–26：正式best epoch=69、628/134/134及测试指标。
- color-dataset/reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b/protocol.json:60–64：归档数据哈希、原baseline顺序seed协议。
- color-dataset/data_process/16_CSP-Net分组误差与颜料响应分析.py:33–36,57–59,176–218：验证集及bootstrap对象。

二进制 best.pt 没有文本行号；证据字段为 training_args、model_config、best_epoch、target_scaler。上述保存源码说明这些字段来源。

## 新实验预先固定协议

5个training seeds：0、1、2、3、42；split_seed固定42，归档数据固定，628/134/134。三种模型都新训练，CPU相同环境。
每个模型初始化前重设Python/NumPy/PyTorch seed并保存状态；不启用原协议没有启用的确定性算法。
架构和原训练函数不改；原始源码按字节复制到source_snapshot，原数据和正式结果按哈希保护。
最大300轮、batch64、AdamW lr0.002/wd0.001、dropout0.02、clip5、MSE；scheduler factor0.5/patience20；early-stop80/min_delta0.0001。
仅验证平均ΔE76选择best checkpoint。测试仅在权重选择结束后评价，不按测试或ΔE00筛选seed/模型。
CIELAB-mean是(Lab_A+Lab_B)/2的确定性规则，只计算一次。

## 统计方法（预先固定）

每个seed的134个测试预测先单独算9项指标，再对5个seed的指标算mean、sample SD(ddof=1)。
MAE_Lab为所有样本三个Lab坐标绝对误差的平均；两种色差均由同一组反标准化预测Lab与真实Lab计算。
百分比使用未舍入误差严格<5；P95采用NumPy线性插值。CIEDE2000使用kL=kC=kH=1。
95%CI = seed均值 ± t(0.975,n−1)×SD/√n，为训练seed层面均值的t区间；n=5、df=4，近似区间，未覆盖测试样本抽样、数据划分或跨环境不确定性。
不合并各seed的逐样本预测来计算SD。可选配对差异只按同一seed逐项相减再汇总，不计算显著性p值；CI不做多重比较校正。
