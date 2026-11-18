# 在原训练同学的 CUDA 环境复核 seed=42

当前状态：**原始 CUDA 训练尚未复跑**。本机只完成两次CPU诊断，以及冻结原权重的推理核验。

请将材料包解压到独立目录，并使用当时训练 CSP-Net 的原 Python 解释器。
不要为了运行此包先升级/替换原 PyTorch、CUDA、NumPy 等依赖；缺少依赖时先记录缺失项。
如果原环境已重建、迁移或升级，请明确说明，不能称为完全相同原环境。

## 运行前请补充的原始记录

- 当时的 Python 解释器路径、Python/PyTorch 版本及构建后缀。
- PyTorch CUDA build、cuDNN、NVIDIA 驱动和GPU型号。
- 是否启用 deterministic algorithms、cuDNN benchmark、TF32或设置CUBLAS_WORKSPACE_CONFIG。
- 当时执行的命令、代码commit/源码副本；是否在notebook中先执行过其他随机操作。
- 是否保留原日志、初始参数或RNG记录。没有记录的内容请标为未知，不要回忆成确定值。

## 执行命令

先进入本材料包根目录，在原训练环境执行：

```text
python -B -u replay_seed42.py . --device cuda --label original_cuda_seed42
```

`python` 必须对应原训练解释器；也可用该解释器的绝对路径替换。
脚本要求真实可用的 CUDA；不允许回退CPU。若CUDA不可用，它只保存环境及未启动状态并退出。
默认保留该CUDA环境的线程数和进度条库，不主动覆盖TF32、确定性或cuDNN设置。
若有证据证明原训练显式设置了线程数，可额外传 `--threads 原线程数`。

该命令只训练一次，不搜索seed/超参数：

- bundled `source/src/color_mix/` 是归档正式源码的逐字节副本；不改网络或训练函数。
- bundled `inputs/archived_training_table.csv` 为正式归档数据，SHA-256为
  `004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`。
- seed=42、split_seed=None（有效42），628/134/134，原始checkpoint内训练配置。
- 仅改变数据/规则文件路径、独立输出路径和显式device；网络、损失、AdamW、scheduler、early stopping和最大epochs保持原配置。
- 只按验证平均ΔE76更新best.pt，测试和ΔE00仅用于最终评价。
- `runs/original_cuda_seed42` 若已存在则拒绝覆盖。失败重试请另设label，保留失败记录，不根据测试表现筛选复跑结果。

训练成功后，对冻结的旧正式权重再执行一次推理核验：

```text
python -B evaluate_frozen_formal.py . --device cuda --label original_cuda_seed42
```

此步骤不训练、不选择模型；它与从头训练的结果分开保存。

## 请回传的内容

回传 `runs/original_cuda_seed42/` 整个目录，包括environment.json、torch_build_config.txt、
resolved_training_args.json、training.log、original_function_result.json、instrumentation.json、
rng_after_seed.pt、initial_model_state.pt、best.pt、predictions_val/test.csv、paired_metrics.csv、
frozen_formal_evaluation.json及status.json。同时附上上面列出的已知原始环境记录。

本包中的 `REPORT.md` 解释了本机CPU诊断；其中的CPU对照结果不能当作原CUDA复现。
`replay_seed42_cpu_diagnostics_driver.py` 保存本机CPU两次诊断实际执行的入口；
当前 `replay_seed42.py` 仅完善了CUDA不可用时的退出、环境记录和CUDA线程默认保留逻辑。
