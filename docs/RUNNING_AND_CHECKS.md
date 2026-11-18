# 安装、运行与迁移后检查

所有命令均在内层 Git 仓库根目录执行，即含 `pyproject.toml` 的目录。外层同名目录不是有效 Git 仓库。

## 安装与主项目测试

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider
```

项目测试使用 pytest；不要用 unittest discover 运行这些 pytest 函数。`pythonpath` 和 `testpaths` 已写入配置，普通 pytest 仅收集主测试，不会递归执行冻结源码、历史实验或第三方测试。SciPy 是正式评估直接依赖，现已显式声明。

## 可直接使用的评估入口

```powershell
python -B scripts/summarize_five_seed.py --verify-inference --output reports/recomputed_five_seed
python -B scripts/rebuild_report.py baseline --output reports/recomputed_baseline
python -B scripts/rebuild_report.py ablation --output reports/recomputed_ablation
python -B scripts/rebuild_report.py groupwise --output reports/recomputed_groupwise
```

每次选择不存在的新输出目录。三项报告重建使用原评估函数，建立新的文件保护基线，输出独立文件；不训练、不覆盖历史结果、不改旧完整性清单。不要在报告保护核验期间同时修改仓库文件。

历史报告目录中的直接执行入口已加提示：它们不应在原输出目录再次运行。迁移前 README 命令是历史记录，运行以这里的新入口为准。旧正式训练脚本仍作为原实验记录保留；从头训练使用下面的新入口。

## 完整 CSP-Net 五种子从头训练

```powershell
python -B scripts/train_five_seed.py --output experiments/new_runs/cspnet_five_seed
```

训练种子固定为 0、1、2、3、42，划分种子固定 42；CPU、6 个计算/interop 线程、最多 300 epochs、原早停及验证选模规则。训练数据、规则、源码均从仓库内冻结包复制到新输出。每个种子重新初始化，不读取旧模型参数作为初始权重。

可先检查输入、划分和标准化：

```powershell
python -B scripts/train_five_seed.py --validate-only --output experiments/new_runs/cspnet_preflight
```

预检也建立独立目录，正式训练应选择另一个新目录。完整训练输出包含五个 checkpoint、RNG、配置、历史、验证/测试预测，以及 `per_seed_metrics.csv`、`summary_both_metrics.csv`。`experiments/new_runs/` 默认不纳入 Git。

2026-11-18 已在独立 Git 导出目录从头完成五种子训练，并核对全部参数张量、初始 RNG、训练历史与验证/测试预测逐值一致。环境见 `audits/training_validation_20261118/environment.json`。该结论针对当前 CPU 运行环境；并不保证任意软硬件版本逐位相同。

光谱敏感性与协调报告读取保存的训练配置时，现已将运行所需输入路径解析到仓库内冻结数据。保存 JSON 和 checkpoint 中的旧绝对路径仍保留为历史证据，不直接拿来打开文件。

## 实验测试

```powershell
python -B experiments/physical/physical_baseline_km_20261116/tests/test_km_baseline.py
python -B experiments/sensitivity/spectral_perturbation_20261117/tests/test_perturbation.py
```

分层物理模型使用独立环境，还需要被 Git 忽略的第三方源码。五种子汇总和前三项检查不依赖它们。按 `experiments/physical/physical_layer_km_20261116/audit/repository_provenance.csv` 获取来源和许可，分别克隆到该实验的 `external/` 下，并检出：

- `painting_tools`：`72f2ced444c1508dfa13ccf5e5d4e25af83fbc38`。
- `Pigmento-PaintingAnalysis`：`2d571c141a12ff9fe8e144a68349bc0405724a70`。

该历史实验测试环境为 Python 3.10.9、NumPy 2.2.6、JAX 0.6.2（CPU x64）；完整依赖见其 `audit/pip_freeze.txt`。Pigmento 适配器依赖 `lib2to3`，应在 Python 3.10–3.12 的独立环境运行。不可将缺少第三方源码或 JAX 的环境宣称为已完成这部分复现。

```powershell
python -B experiments/physical/physical_layer_km_20261116/tests/test_forward_models.py
```

## 验证范围

检查覆盖测试、模型重载、两种色差汇总、基线/消融/分组报告重建、命令行帮助、独立 Git 导出，以及当前完整 CSP-Net 的五种子从头训练。基线和消融没有在此次再次训练。原有可视化/资料整理脚本未逐一重新生成。历史 5.19 CUDA 训练与当前 5.64 流程之间的差异仍未解决，不能据此推出新旧训练等价。
