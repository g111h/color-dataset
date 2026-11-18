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

历史报告目录中的直接执行入口已加提示：它们不应在原输出目录再次运行。迁移前 README 命令是历史记录，运行以这里的新入口为准。正式训练原入口仍是历史运行记录：默认拒绝覆盖完成目录，fresh 训练依赖历史输入/本地 archive，不作为同学克隆后的开箱即用训练命令。本次验证未重新训练正式模型。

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

本次检查覆盖测试、模型重载、两种色差汇总、基线/消融/分组报告重建、命令行帮助和独立 Git 导出。原有可视化/资料整理脚本数量较多，未逐一重新生成所有图件。历史 checkpoint 的从头训练复现差异仍未解决，不能由此次运行检查推出新旧训练等价。
