# 五随机种子 baseline 结果（2026-11-21）

训练种子为 **17、31、42、54、94**，划分 seed 固定 42，训练/验证/测试为 628/134/134。两种学习型 baseline 各从头训练五次，共 10 次；CIELAB 均值、简化单常数 K–M、反射率均值三种确定性方法各计算一次。完整模型直接使用本轮已经完成的 CSP-Net 五种子结果。

[双色差完整对比表](tables/baseline_comparison.md) 给出 Mean、Median、P95 和严格 <5 百分比。学习型方法先逐 seed 计算指标，再报告均值 ± 样本标准差（ddof=1）；确定性方法的训练 seed SD 不适用。

| 方法 | 平均 ΔE76 | 平均 ΔE00 |
| --- | ---: | ---: |
| CIELAB mean | 13.6312 | 10.0714 |
| Optical-only symmetric MLP | 6.9007 ± 0.3246 | 4.9810 ± 0.3012 |
| Asymmetric-concatenation MLP | 5.9592 ± 0.1793 | 4.3605 ± 0.1322 |
| Simplified single-constant K–M | 14.9066 | 11.2646 |
| Reflectance mean | 16.2578 | 11.4915 |
| CSP-Net（已有参考实验） | 5.5526 ± 0.2321 | 4.0993 ± 0.2122 |

## 文件入口

- [五个 seed 各一行的 baseline 指标](tables/five_seed_baseline_metrics.csv)：两种学习型 baseline 及 CSP-Net 的两种色差、Median、P95、<5 比例。
- [逐次 baseline 指标](tables/per_seed_metrics.csv)：10 次训练与 3 次确定性计算，含最佳 epoch、实际训练轮数和 checkpoint 哈希。
- [全部方法逐次指标](tables/comparison_per_seed_metrics.csv)、[汇总数值](tables/summary_both_metrics.csv)、[模型定义和参数量](tables/baseline_configuration.csv)。
- [逐测试样本预测](predictions/aligned_test_predictions.csv)：18 组评估，共 2412 行；每组均为同一 134 个测试样本。
- [独立重载核验](audit/independent_verification.json)、[训练核验](audit/verification.json)、[环境](audit/environment.json)、[训练协议](audit/protocol.json)、[来源哈希](audit/source_manifest.csv)。

## 运行与验证

本次在 RTX 4090、PyTorch 2.11.0+cu128、6 个计算和 interop 线程环境运行。与参考 CSP-Net 的 Python、NumPy、PyTorch、CUDA/cuDNN、colour-science 及浮点配置均已核对。AdamW lr=0.002、weight decay=0.001，batch=64，最多 300 epochs，dropout=0.02；仅验证集平均 ΔE76 选模，早停 patience=80、min_delta=0.0001。

10 个新 checkpoint 的完整编码器、光学与目标标准化器均已独立重建，20 份验证/测试预测在 CUDA 重推理后逐值一致。重新拟合训练集标准化器、回放选模及早停、复算种子均值和样本 SD 均通过；三种确定性结果与历史同规则预测相符（Lab 最大绝对差 <4e-13）。项目现有 26 项测试通过。

完整训练产物位于 `experiments/new_runs/baselines_seeds_17_31_42_54_94_20261121/`，含权重、初始参数、RNG、训练历史和验证/测试预测。该目录按仓库规则不自动纳入 Git；本报告保留可直接复算指标的逐样本预测。原 CSP-Net、冻结源码及历史结果哈希均保持一致。

使用相同环境和本地参考输入，选择新目录可重新训练：

```bash
python -B scripts/train_baseline_seeds.py \
  --reference experiments/new_runs/gpu_seeds_17_31_42_54_94_VLE7Wt \
  --seeds 17 31 42 54 94 \
  --output experiments/new_runs/baselines_seeds_17_31_42_54_94_rerun
```

参考 CSP-Net 目录及其 protocol 所指向的输入包是该训练命令的本地依赖；本报告的 CSV 和预测文件可独立用于数值复算。
