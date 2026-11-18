# 当前目录导航

2026-11-18 已将外层研究内容迁入本仓库。所有路径以包含 `pyproject.toml` 的主项目为根。

| 路径 | 内容 |
|---|---|
| `src/color_mix/` | 主项目的数据读取、编码器、模型、训练、推理 |
| `src/generate_table/` | 候选状态插值和配方检索表生成 |
| `data/` | 主项目结构化数据与编号规则 |
| `data_origin/`、`data_process/`、`data_analysis/` 等 | 原始资料、处理脚本及统计；保持原布局 |
| `outputs/aaa_final/` | 历史单次约 5.19 模型与检索表，不是五种子正式运行位置 |
| `experiments/formal/revision_round_20261116/` | 正式五种子、两类神经网络基线、三项消融、冻结数据和源码 |
| `experiments/holdout/state_holdout_20261116/` | 状态留出和对照实验 |
| `experiments/physical/physical_baseline_km_20261116/` | 简化物理模型、光谱平均基线 |
| `experiments/physical/physical_layer_km_20261116/` | 有限厚度与分层模型可行性研究 |
| `experiments/sensitivity/spectral_perturbation_20261117/` | 光谱扰动、固定模型分析和重新训练结果 |
| `reports/five_seed_564_handoff/` | 本次迁移后重新复算的六种学习配置逐种子及两套色差表 |
| `reports/baseline_expanded_20261116/` | 六方法基线正式汇总，含 1976 和 2000 |
| `reports/ablation_reproducible_20261116/` | 正式消融汇总及配对差值 |
| `reports/reviewer02_reconciled_20261116/` | 状态留出与正式五种子对齐后的报告和论文片段 |
| `reports/reviewer02_groupwise_20261117/` | MM/MN/NN 分组；历史及当前版本分开 |
| `audits/version_difference_audit_20261117/` | 新旧版本差异审计 |
| `audits/pigment_name_normalization_20261117/` | 颜料名称统一与数值保护核验 |
| `audits/directory_migration_20261118/` | 本次路径映射、迁移前后哈希、修改前脚本及核验 |
| `reviewer_analysis/` | 主项目此前已有的审稿分析，第一阶段保持原位 |
| `archive/reproduction/`、`archive/bundles/` | 本地复现副本及 tar，已忽略，不随 Git 分发 |

各历史实验包内部的文件名和布局保持原样。历史 README、JSON、CSV 中的路径记录保留作为来源证据；活跃脚本的项目根和跨包路径已修正。旧完整性脚本仍可能因历史布局或现有文件变化拒绝重跑，不要覆盖历史清单来消除报错。结果复算统一使用 `scripts/summarize_five_seed.py`，新输出和历史结果分开。

`archive/`、缓存、环境和第三方 `external/` 已加入 Git 忽略规则。物理模型外部实现需要另行按其历史报告获取；五种子汇总不依赖这些目录。

外层仍保留运行环境、迁移前盘点文档，以及物理模型旧环境和外部 Git 元数据。Windows 不允许整体移动该目录时，已逐项移动研究文件并保留这些基础设施；不是第二份活跃实验。Git 同步不包含这些外层基础设施。
