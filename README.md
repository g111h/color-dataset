# 颜料 1:1 混合 Lab 预测

这是一个用于训练颜料 1:1 混合正向模型的 PyTorch 项目。

模型输入：

- 颜料 A 的 Lab
- 颜料 B 的 Lab
- 颜料 A/B 的数值属性：目数、稀释度、颜料 ID、颜料属性、单颜料反射光谱

模型输出：

- A 与 B 以 1:1 混合后的 `L,a,b`

模型结构从设计上保证对称性：`predict(A, B) == predict(B, A)`。它先用共享编码器分别编码两个颜料，再用 `mean / abs-diff / product` 构造无序 pair 表示。

## 项目结构

```text
data/
  Lab总表.csv
  编号规则.csv
src/color_mix/
  data.py        # CSV 读取、颜料 Lab 表构建、数据集与 DataLoader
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

```bash
python scripts/train.py \
  --lab-csv data/Lab总表.csv \
  --rules-csv data/编号规则.csv \
  --output-dir outputs/run_002_spectrum \
  --epochs 300 \
  --batch-size 64
```

训练完成后会生成：

- `outputs/run_001/best.pt`：最佳模型 checkpoint
- `outputs/run_001/metrics.json`：验证集/测试集指标

主要指标：

- `mae_Lab`：三个 Lab 通道的平均绝对误差
- `delta_e76_mean`：CIE ΔE76 平均误差
- `delta_e76_p95`：ΔE76 95 分位误差

## 预测

```bash
python scripts/predict.py \
  --checkpoint outputs/run_001/best.pt \
  --lab-csv data/Lab总表.csv \
  --rules-csv data/编号规则.csv \
  --color-a C1-1 \
  --color-b C8-2
```

也可以覆盖输入颜料 Lab，用于预测尚未写入自混合行但属性已知的颜料：

```bash
python scripts/predict.py \
  --checkpoint outputs/run_001/best.pt \
  --lab-csv data/Lab总表.csv \
  --rules-csv data/编号规则.csv \
  --color-a C1-1 \
  --color-b C8-2 \
  --lab-a 29.87 9.56 6.18 \
  --lab-b 52.0 -3.2 8.1
```

## 设计要点

- 固定 1:1 混合，不输入配比，避免让模型学习不存在的变量。
- 每个颜料输入 `L, a, b, 目数, 稀释度, 颜料ID, 颜料属性` 以及单颜料反射光谱向量。
- 颜料属性按 `植物=1, 矿物=0` 编码；`复合植物颜料` 也编码为 `1`。光谱使用所有单颜料行共同非空的 reflectance 波段。
- 通过共享颜料编码器和对称 pair pooling 保证 A/B 顺序不影响预测。
- 使用 `C1-1` 这类单颜料行作为基础颜料 Lab 来源；`C1-1+C1-1` 仍作为混合训练样本。
- 按无序颜料对分组切分训练/验证/测试集，降低数据泄漏风险。
- 所有数值特征和目标 Lab 都只用训练集拟合标准化参数。

