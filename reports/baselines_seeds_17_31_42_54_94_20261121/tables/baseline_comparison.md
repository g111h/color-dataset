# Baseline：17、31、42、54、94

划分 seed=42；训练/验证/测试=628/134/134；RTX 4090 CUDA。
学习型 baseline 每个种子从头训练；验证集平均 ΔE76 选模；每种统计量先按种子计算，再求均值 ± 样本 SD（ddof=1）。
三种确定性方法各计算一次，训练种子 SD 不适用。CSP-Net 使用本轮已完成的五种子 checkpoint 和预测。

## CIE 1976（ΔE*ab）

| 方法 | Mean | Median | P95 | <5 (%) |
| --- | ---: | ---: | ---: | ---: |
| CIELAB mean | 13.6312 | 12.6490 | 27.2489 | 8.9552 |
| Optical-only symmetric MLP | 6.9007 ± 0.3246 | 5.6720 ± 0.2500 | 14.9030 ± 0.7960 | 41.1940 ± 4.5821 |
| Asymmetric-concatenation MLP | 5.9592 ± 0.1793 | 5.1371 ± 0.3029 | 13.4812 ± 0.3575 | 48.6567 ± 3.6712 |
| Simplified single-constant K–M | 14.9066 | 12.8115 | 31.3672 | 14.1791 |
| Reflectance mean | 16.2578 | 14.7701 | 32.1820 | 11.1940 |
| CSP-Net | 5.5526 ± 0.2321 | 4.8083 ± 0.2519 | 11.8255 ± 0.4183 | 52.3881 ± 3.4361 |

## CIEDE2000（ΔE00）

| 方法 | Mean | Median | P95 | <5 (%) |
| --- | ---: | ---: | ---: | ---: |
| CIELAB mean | 10.0714 | 9.3156 | 20.3050 | 17.1642 |
| Optical-only symmetric MLP | 4.9810 ± 0.3012 | 4.1668 ± 0.2411 | 11.2331 ± 0.7701 | 59.7015 ± 3.7313 |
| Asymmetric-concatenation MLP | 4.3605 ± 0.1322 | 3.7022 ± 0.2296 | 9.9703 ± 0.2752 | 68.3582 ± 3.2357 |
| Simplified single-constant K–M | 11.2646 | 9.5682 | 25.4986 | 25.3731 |
| Reflectance mean | 11.4915 | 10.3357 | 21.6578 | 17.9104 |
| CSP-Net | 4.0993 ± 0.2122 | 3.5341 ± 0.1881 | 9.0762 ± 0.5007 | 70.5970 ± 2.2138 |

复现入口：`scripts/train_baseline_seeds.py`。配置见 `protocol.json`；每次选择新的输出目录。
`per_seed_metrics.csv` 含 10 次新训练和 3 次确定性计算；`comparison_per_seed_metrics.csv` 另含 5 组 CSP-Net 结果。
逐样本预测、权重、初始参数、RNG、训练历史和选模核验保存在对应 `runs/`、`deterministic/`、`reference/` 目录。
