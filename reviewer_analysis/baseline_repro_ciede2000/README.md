# Baseline 可复现性与 CIEDE2000 补充评价

本目录独立于正式实验，只新增结果，不修改模型定义、正式数据或正式输出。

从工作区根目录执行完整原协议重训，每次创建一个新的运行目录：

```powershell
./.venv/Scripts/python.exe -B -u color-dataset/reviewer_analysis/baseline_repro_ciede2000/run_audit.py --device cpu
```

使用归档项目 `color-dataset_reproduce_520_currentcode_olddata` 的训练表及源码；只设置一次 seed=42，按原顺序训练两个模型，依据验证集平均 ΔE76 选择权重。补充 ΔE00 计算发生在模型选择和训练结束之后。

已有运行可在不训练的情况下独立复核：

```powershell
./.venv/Scripts/python.exe -B -u color-dataset/reviewer_analysis/baseline_repro_ciede2000/finalize_existing.py color-dataset/reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b
```

请优先阅读运行目录的 `REPORT.md`。每个学习型 baseline 目录内保存最佳权重、预处理统计量、验证/测试逐样本真实及预测 Lab、训练历史、数据和 checkpoint 哈希。

`paired_test_metrics.csv` 只包含本次同一组预测的双指标；`reproduction_vs_formal_de76.csv` 单独比较新旧运行。不要将本次的 ΔE00 写成原始权重恢复所得，也不要将新旧运行的两种色差拼接成同一次实验。

首个运行的训练已完成，导出 scheduler 的 Infinity 哨兵时曾遇到 JSON 格式错误；已仅修正新驱动的元数据序列化，并用已保存权重完成独立核验，无再次训练。`run_audit_driver.py` 保留此次训练实际执行的原驱动；当前父目录驱动包含该序列化修正。
