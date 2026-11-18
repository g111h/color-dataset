# 三种 Baseline：可复现性核查与 CIEDE2000 补充评价

运行ID：`baseline_seed42_20261108_212808_9af74b`

## 核查结论

**三个 baseline 的旧正式 ΔE76 指标均精确复现（原脚本 float32 口径，包括 mean、median、P95、<5比例）。**
两个学习型模型的每轮训练损失、学习率、最佳轮次和停止轮次与正式记录一致；中间部分验证汇总值存在微小数值差异，完整历史并非逐位一致。逐项差异另存 `training_history_differences.csv` 和 `training_history_difference_summary.csv`，不隐去这些差异。
正式学习型 baseline 权重未找到，本次使用归档原脚本重新训练，并保存验证集 ΔE76 选择的最佳权重。尽管最终指标、最佳轮次和停止轮次一致，原运行逐样本预测未留存，不能据此声称已经恢复原始权重或证明旧新逐样本预测逐位相同。
本报告中的 ΔE76 与 ΔE00 均来自本次相同预测；旧正式 ΔE76 只在独立对照表中出现。没有按 ΔE00 选择模型，也没有拼接不同运行的指标。

## 数据与训练协议

归档数据SHA-256：`004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`。源表944行，896个监督组合，train/val/test=628/134/134；完整ID与顺序记录于 `split_manifest.csv`。
输入与目标标准化参数、验证/测试样本ID和真实Lab已与正式CSP-Net记录核对。整体只设置一次seed=42，顺序训练optical-only再训练concatenation；未在两者之间额外初始化模型或执行额外预测。
原模型定义、MSE、AdamW（lr=0.002，weight_decay=0.001）、batch=64、dropout=0.02、最大300轮、梯度裁剪5.0、scheduler patience=20/factor=0.5以及early stopping patience=80/min_delta=0.0001均保持原协议。模型选择只监控验证平均ΔE76，按原脚本绝对改善条件更新。
当前环境：Python 3.10.9，PyTorch 2.13.0+cpu，device=cpu，CPU线程=6。历史运行环境没有记录；本次重现成功不等于证明历史硬件或框架版本。

## 本次运行测试集双指标

下表用保存的同一批真实/预测Lab以float64计算，n=134。

| Baseline | 指标 | Mean | Median | P95 | <5：数量（比例） |
|---|---|---:|---:|---:|---:|
| cielab_arithmetic_mean | CIE76 | 13.6312 | 12.6490 | 27.2489 | 12/134（8.96%） |
| cielab_arithmetic_mean | CIEDE2000 | 10.0714 | 9.3156 | 20.3050 | 23/134（17.16%） |
| optical_only_symmetric_mlp | CIE76 | 6.8198 | 5.6715 | 14.3309 | 55/134（41.04%） |
| optical_only_symmetric_mlp | CIEDE2000 | 4.9821 | 4.1441 | 10.8064 | 82/134（61.19%） |
| non_symmetric_concat_mlp | CIE76 | 6.0144 | 5.1116 | 14.0751 | 66/134（49.25%） |
| non_symmetric_concat_mlp | CIEDE2000 | 4.4080 | 3.9041 | 9.9775 | 93/134（69.40%） |

## 与旧正式运行的ΔE76差异

为排除计算精度影响，下表按原脚本float32汇总口径核查。两种学习型baseline均为新重训运行。

| Baseline | 统计项 | 旧正式ΔE76 | 本次ΔE76（原口径） | 新−旧 |
|---|---|---:|---:|---:|
| cielab_arithmetic_mean | mean | 13.631213 | 13.631213 | +0.000000 |
| cielab_arithmetic_mean | median | 12.648955 | 12.648955 | +0.000000 |
| cielab_arithmetic_mean | p95 | 27.248898 | 27.248898 | +0.000000 |
| cielab_arithmetic_mean | lt5_percent | 8.955224 | 8.955224 | +0.000000 |
| optical_only_symmetric_mlp | mean | 6.819819 | 6.819819 | +0.000000 |
| optical_only_symmetric_mlp | median | 5.671471 | 5.671471 | +0.000000 |
| optical_only_symmetric_mlp | p95 | 14.330937 | 14.330937 | +0.000000 |
| optical_only_symmetric_mlp | lt5_percent | 41.044776 | 41.044776 | +0.000000 |
| non_symmetric_concat_mlp | mean | 6.014380 | 6.014380 | +0.000000 |
| non_symmetric_concat_mlp | median | 5.111575 | 5.111575 | +0.000000 |
| non_symmetric_concat_mlp | p95 | 14.075068 | 14.075068 | +0.000000 |
| non_symmetric_concat_mlp | lt5_percent | 49.253731 | 49.253731 | +0.000000 |

双指标表与原口径之间仅有float64/float32数值精度差，详见 `reproduction_vs_formal_de76.csv` 中 `new_run_float64_minus_legacy` 列。这不属于重训导致的预测差异。

## 最佳权重与训练历史

| Baseline | 最佳epoch | 实际epochs | 参数量 | 与旧正式完整历史一致 |
|---|---:|---:|---:|---|
| optical_only_symmetric_mlp | 106 | 186 | 53315 | 否 |
| non_symmetric_concat_mlp | 128 | 208 | 35971 | 否 |

最佳checkpoint已重新加载，恢复的预测与导出CSV逐位一致。checkpoint保存模型state、结构参数、输入/目标scaler、数据/脚本哈希、环境和初始化前随机状态。该文件用于恢复最佳模型推理，不声称包含最佳epoch对应的optimizer/scheduler训练断点状态。

## 计算和验证口径

- CIE76：原始Lab坐标欧氏距离；CIEDE2000：reference数值域，textiles=False，kL=kC=kH=1。
- Mean/Median/P95针对全部134个测试样本；P95为线性插值。<5按未四舍五入色差严格计算，百分比单位为%。
- 相同数值阈值在两种指标中不代表相同感知容差，不能直接证明文物修复可接受性。
- Sharma等34组参考数据通过，最大绝对差0.00004950，容差5e-5。
- 84个原有文件的SHA-256复核通过，正式代码、数据、模型与结果未覆盖。
- 所有验证/测试CSV重新读取并独立重算两种指标，全部通过。
- 训练后导出scheduler.mode_worse=Infinity时遇到JSON格式问题；仅修正新目录中的元数据表示并从保存权重完成核验，没有再次训练。

参考数据：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt

## 文件与复现

- `paired_test_metrics.csv`：本次同预测双指标汇总；`paired_metrics_all_splits.csv`及`paired_metrics.json`另含验证集。
- `reproduction_vs_formal_de76.csv`：旧正式与新运行的四项ΔE76指标及精度差。
- 每个baseline目录：`per_sample_test.csv`、`per_sample_val.csv`，含样本ID、数据哈希、checkpoint哈希、真实/预测Lab及双指标。
- 两个学习型baseline目录：`best.pt`、`training_history.csv`、`original_protocol_training_result.json`。
- `inputs/`与`source_snapshot/`：本次实际读取的数据、正式结果与源码快照。
- `protocol.json`、`environment.json`、`optimizer_runtime_settings.json`及`verification.json`：配置与验证证据。scheduler的Infinity哨兵明确保存为字符串。
- 父目录的 `run_audit.py --device cpu`：重新执行原协议并创建新的独立目录；`finalize_existing.py <本目录>`：不训练，重新加载本次权重并核验输出。
`run_audit_driver.py`保存此次训练实际执行的驱动源码；父目录驱动随后仅修正了JSON Infinity哨兵的序列化处理。
