# 颜料 1:1 混合 Lab 预测

## 指定五种子的 GPU baseline（2026-11-21）

训练种子 **17、31、42、54、94** 的 baseline 已完成：两种学习型方法各从头训练五次，另计算三种确定性方法。与本轮 CSP-Net 使用相同 CUDA 环境及固定划分，双色差对比、五组逐次指标与预测见 [实验报告](reports/baselines_seeds_17_31_42_54_94_20261121/README.md)。训练入口为 `scripts/train_baseline_seeds.py`，具体命令见 [运行与检查说明](docs/RUNNING_AND_CHECKS.md)。

## 五随机种子正式结果与协作入口（2026-11-18）

迁移后的安装、测试、报告重建入口见 [运行与检查说明](docs/RUNNING_AND_CHECKS.md)。历史报告请选择新目录重建，不直接覆盖原审计结果。

当前可复现的五种子 CSP-Net 结果为：CIE 1976 平均色差 **5.6434 ± 0.0911**，CIEDE2000 平均色差 **4.1583 ± 0.1056**（五个种子间样本标准差）。训练种子为 **0、1、2、3、42**，划分种子固定为 **42**，训练/验证/测试为 **628/134/134**。

请先阅读 [五种子协作说明](docs/FIVE_SEED_HANDOFF.md) 和 [当前目录导航](docs/PROJECT_STRUCTURE.md)。外层实验现已归入本 Git 仓库的 `experiments/`、`reports/`、`audits/`；本地复现副本位于不纳入 Git 的 `archive/`。

```bash
python -B scripts/summarize_five_seed.py --output reports/recomputed_five_seed_564
```

该命令无需外层工作区、复现副本或历史审稿目录，直接从仓库内冻结预测复算两种色差。附加 `--verify-inference` 可重载完整模型及消融 checkpoint 核对预测。输出必须为尚不存在的新目录。

迁移后的完整 CSP-Net 五种子从头训练已在独立 Git 导出目录验证，与原正式五种子的参数、训练历史和预测逐值一致。使用当前 CPU 协议执行：

```bash
python -B scripts/train_five_seed.py --output experiments/new_runs/cspnet_five_seed
```

该入口不依赖外层归档，也不加载旧权重初始化。它只训练完整 CSP-Net 的五个种子，不重新训练基线或消融。验证记录见 [从头训练报告](audits/training_validation_20261118/REPORT.md)。

历史 `outputs/aaa_final/best.pt` 对应约 **5.1993** 的单次模型，继续独立保留。其重新推理可复现，不等于从头训练已经复现；同种子新旧训练结果差异尚未解释。下方原始项目使用说明保留，不能当作本次五种子实验的完整协议。

这是一个用于训练颜料 1:1 混合正向模型的 PyTorch 项目。

模型输入：

- 颜料 A 的 Lab
- 颜料 B 的 Lab
- 颜料 A/B 的数值属性：目数、稀释度、颜料编号 one-hot、颜料属性、单颜料反射光谱

模型输出：

- A 与 B 以 1:1 混合后的 `L,a,b`

模型结构从设计上保证对称性：`predict(A, B) == predict(B, A)`。它先用共享编码器分别编码两个颜料，再用 `mean / abs-diff / product` 构造无序 pair 表示。

## 项目结构

```text
data/
  Lab训练总表.csv      # 训练集宽表，含单颜料行、混合行、200-800nm reflectance/baseline
  Lab验证总表.csv      # 外部验证集宽表，含小数编号测试颜料
  编号规则.csv         # 训练颜料属性表
  测试组编号.csv       # 验证颜料属性表
src/color_mix/
  data.py        # CSV 读取、颜料 Lab/光谱表构建、数据集与 DataLoader
  features.py    # 数值特征编码、标准化器
  model.py       # 对称混合预测网络
  train.py       # 训练入口
  predict.py     # 单条预测入口
scripts/
  train.py       # 命令行训练脚本
  predict.py     # 命令行预测脚本
tests/
  test_symmetry.py
```

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 训练

默认读取 `data/Lab训练总表.csv` 训练，读取 `data/Lab验证总表.csv` 验证，并自动合并 `data/编号规则.csv` 与 `data/测试组编号.csv`：

```bash
python scripts/train.py \
  --output-dir outputs/run_003_train_val \
  --epochs 300 \
  --batch-size 64 \
  --spectrum-min 340 \
  --spectrum-max 780 \
  --spectrum-step 1
```

也可以显式指定：

```bash
python scripts/train.py \
  --train-csv data/Lab训练总表.csv \
  --val-csv data/Lab验证总表.csv \
  --rules-csv data/编号规则.csv \
  --extra-rules-csv data/测试组编号.csv \
  --output-dir outputs/run_003_train_val \
  --spectrum-min 340 \
  --spectrum-max 780 \
  --spectrum-step 1
```

训练完成后会生成：

- `outputs/run_003_train_val/best.pt`：最佳模型 checkpoint
- `outputs/run_003_train_val/metrics.json`：验证集指标和训练历史

主要指标：

- `mae_Lab`：三个 Lab 通道的平均绝对误差
- `delta_e76_mean`：CIE ΔE76 平均误差
- `delta_e76_p95`：ΔE76 95 分位误差

如果要回到旧的“单个 Lab 表随机切分 train/val/test”模式，可以传：

```bash
python scripts/train.py --lab-csv path/to/Lab总表.csv
```

## 预测

```bash
python scripts/predict.py \
  --checkpoint outputs/run_003_train_val/best.pt \
  --color-a C1-1 \
  --color-b C8-2
```

也可以覆盖输入颜料 Lab，用于预测尚未写入自混合行但属性已知的颜料：

```bash
python scripts/predict.py \
  --checkpoint outputs/run_003_train_val/best.pt \
  --color-a C1-1 \
  --color-b C8-2 \
  --lab-a 29.87 9.56 6.18 \
  --lab-b 52.0 -3.2 8.1
```

## 设计要点

- 固定 1:1 混合，不输入配比，避免让模型学习不存在的变量。
- 每个颜料输入 `L, a, b, 目数, 稀释度, 颜料编号 one-hot, 颜料属性` 以及单颜料反射光谱向量。
- 支持两种 Lab 表格式：老的 `Spectrum` JSON 列，以及当前 `200nm_reflectance`/`200nm_baseline` 到 `800nm_reflectance`/`800nm_baseline` 的宽表格式；宽表光谱输入使用 `reflectance / baseline * 100`，训练时可用 `--spectrum-min/--spectrum-max` 选择光谱范围，用 `--spectrum-step` 选择采样间隔，默认使用 `340-780nm` 且每 `1nm` 一个点。
- 颜料编号按 `C1...C12` 做 one-hot 编码，避免把颜色编号当作连续数值；颜料属性按 `植物=1, 矿物=0` 编码，`复合植物颜料` 也编码为 `1`。
- 通过共享颜料编码器和对称 pair pooling 保证 A/B 顺序不影响预测。
- 使用单颜料行作为基础颜料 Lab 与光谱来源；`C1-1+C1-1` 仍作为混合训练样本。
- 使用外部验证总表时，训练集不再随机切出验证集；若提供 `--lab-csv`，才按无序颜料对随机切分。
- 所有数值特征和目标 Lab 都只用训练集拟合标准化参数。
