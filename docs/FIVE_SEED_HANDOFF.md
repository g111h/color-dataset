# CSP-Net 5.64 版本：五随机种子及双色差协作说明

## 先看哪些文件

1. `reports/five_seed_564_handoff/per_seed_metrics.csv`：六种学习配置各五个种子的 30 次正式训练结果。
2. `reports/five_seed_564_handoff/summary_both_metrics.csv`：逐种子统计后再汇总的均值、样本 SD 和种子均值的 t 置信区间。
3. `reports/five_seed_564_handoff/aligned_test_predictions.csv`：每个模型、种子、测试样本的真实/预测 Lab 及两种色差。
4. `experiments/formal/revision_round_20261116/comparison/protocol.json`、`split_manifest.csv`：训练协议、冻结划分及数据哈希。
5. `experiments/formal/revision_round_20261116/comparison/runs/cspnet/seed_*/`：五个完整模型的权重、配置、训练历史、验证/测试预测及完成记录。
6. `reports/baseline_expanded_20261116/tables/`：六种方法的 CIE 1976 和 CIEDE2000 正式比较表。
7. `reports/ablation_reproducible_20261116/tables/`：三项输入消融、完整模型和配对差值；第三项仅移除 pigment-property indicator，不是 category–ratio encoding。

## 随机性和训练规则

- 五个**训练随机种子**：`0, 1, 2, 3, 42`，不是五次随机重划分，也不是新增五个输入特征。
- **划分种子固定为 42**，训练 628、验证 134、测试 134。所有种子使用同一份冻结样本 ID 清单，无序组合不得跨集合。
- 每个模型、每个种子开始前独立设置 Python `random`、NumPy、PyTorch 和 CUDA 随机种子。实际 CPU 运行，6 个计算线程、6 个 interop 线程。历史正式环境记录在各 seed 的 `config.json`；Python 3.10.9、NumPy 2.2.6、PyTorch 2.13.0+cpu、colour-science 0.4.6。
- 本轮未启用 deterministic algorithms；没有声称在任意硬件/软件版本上重新训练均逐位相同。设置相同 seed 不能单独保证新旧训练等价。
- 输入/目标标准化只拟合训练集。原始 107 维完整输入、网络和训练超参数保持原定义。
- AdamW：学习率 0.002、weight decay 0.001；batch 64，最多 300 epochs，dropout 0.02，MSE，梯度裁剪 5。验证平台调度 patience 20、早停 patience 80、min_delta 0.0001。
- checkpoint 按**验证集平均 CIE 1976 色差**选择；测试集只做最终评估。评估 CIEDE2000 时使用同一个 checkpoint，不另外根据测试结果选模型。
- 原始运行器和训练源码分别保存在 `comparison/run_multiseed_driver.py` 与 `comparison/source_snapshot/archive_project/`。前者本次只修改路径，其修改前副本保存在迁移审计目录；冻结训练源码未改。

## 五个完整模型的结果

| Training seed | Mean ΔE*ab | Mean ΔE00 |
|---:|---:|---:|
| 0 | 5.669140 | 4.140632 |
| 1 | 5.738889 | 4.284478 |
| 2 | 5.563360 | 4.017351 |
| 3 | 5.533020 | 4.111344 |
| 42 | 5.712732 | 4.237880 |
| Mean ± sample SD | 5.643428 ± 0.091074 | 4.158337 ± 0.105638 |

两种色差从同一组物理 CIELAB 坐标计算，先逆目标标准化。CIE 1976 为 Lab 欧氏距离；CIEDE2000 使用 colour-science 的 reference domain，参数 kL=kC=kH=1。MAE_Lab 是所有测试样本三个坐标的平均绝对误差。

对每种指标先计算各 seed 的 mean/median/P95/阈值比例，再取五次指标的均值和样本 SD（ddof=1）。P95 不是把五种子 670 行当独立样本后计算。t 区间是固定划分下训练随机性的均值区间（df=4），不是对 134 个测试组合做 bootstrap 的区间，也不是新材料状态的泛化保证。MM/MN/NN 报告中的样本 bootstrap 另行说明。

## 同学克隆仓库后如何复算

在本 Git 仓库根目录执行（不需要外层目录或本地 archive）：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r docs/requirements-evaluation.txt
.venv/Scripts/python.exe -B scripts/summarize_five_seed.py --output reports/recomputed_564
```

如需核对权重重新推理结果，在该环境安装适合平台的 PyTorch 后执行：

```powershell
.venv/Scripts/python.exe -B scripts/summarize_five_seed.py --verify-inference --output reports/recomputed_564_with_inference
```

脚本校验五种子、固定划分、目标、数据哈希、checkpoint 哈希和保存指标。启用推理核验时重载完整模型和三项消融共 20 个 checkpoint。不同平台允许很小的 float32 推理舍入差；本次现有 CPU 环境实测差为零。每次选择一个不存在的输出目录，历史结果不会被覆盖。新运行目录和重算缓存不自动提交。

## 如何更新另一位同学的 5.19 版本

当前 5.64 流程已有独立训练入口，且五种子全部从头验证通过：

```powershell
python -B scripts/train_five_seed.py --output experiments/new_runs/cspnet_five_seed
```

这条命令复跑当前冻结 CPU 流程，不会自动切换成同学的原始 5.19 训练环境或源码。详细验证见 `audits/training_validation_20261118/REPORT.md`。

1. 在对方自己的原始源码和训练环境中重复训练；使用上述五个训练 seed，保持划分、输入、标准化、超参数和验证选模规则固定。每个 seed 都从头初始化，不能把同一 checkpoint 重复推理五次称为五种子训练。
2. 保留每个 seed 的实际源码版本、环境、配置、权重、验证选模记录和测试预测。不要根据测试成绩挑选 seed。不同源码/环境与本轮不一致时明确注明。
3. 若使用同一 134 个冻结测试 ID，可将结果组织为 `seed_0/...` 至 `seed_42/...`，每个目录至少提供 `predictions_test.csv`，列为 `sample_id,true_L,true_a,true_b,pred_L,pred_a,pred_b`；可附加 `training_seed,split_seed,split`。样本 ID 与目标应对应本仓库冻结数据，不能只按行序拼接。
4. 用同一个统计脚本汇总：

```powershell
python -B scripts/summarize_five_seed.py --runs-root D:/colleague_runs/cspnet_519 --label colleague_519 --output reports/recomputed_colleague_519
```

自定义运行目录仅更换待评估预测来源，不更换冻结测试集。若对方确实使用不同数据或划分，应先审计差异，不能直接强行通过本脚本的等价性断言。没有 `best.pt` 的自定义目录只验证预测，不宣称已做 checkpoint 核验；`--verify-inference` 要求兼容本网络/编码器的 checkpoint。

**5.1993 是历史单次 checkpoint 的结果，5.6434 是当前流程五种子的平均结果。原 checkpoint 重推理可复现，但同 seed=42 新训练为 5.7127，原因仍未解释。不能将本轮五种子均值/SD 当成 5.19 模型的重复实验结果，也不能承诺原模型复训后均值仍为 5.19。**

## Git 与迁移边界

本仓库共享冻结数据、训练源码、正式权重、逐样本预测、配置和汇总。环境、缓存、archive 复现副本、第三方 external 源码不提交。历史审计记录中的旧路径保持原字节，通过 `audits/directory_migration_20261118/migration_map.json` 对应新路径；历史完整性清单不应覆盖。当前重算脚本不依赖这些旧保护清单，也不依赖任何外层目录。
