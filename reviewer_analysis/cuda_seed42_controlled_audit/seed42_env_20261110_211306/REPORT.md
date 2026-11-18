# seed=42 受控复核：原 CUDA 环境待复跑

**原 CUDA 训练尚未复核；本次不能认定原始结果与CPU批次的差异来自GPU/CPU。**

用户已确认原始训练由另一位同学在不同环境完成。本机GPU为RTX 2060；两个已有Python环境的PyTorch分别为2.13.0+cpu和2.9.1+cpu，cuda_build均为null。没有安装或更新任何依赖。
原checkpoint的training_args仅记录device="cuda"，没有Python/PyTorch/CUDA/cuDNN版本、GPU型号及确定性/TF32设置。requirements.txt只有torch>=2.1等下限，无法恢复原运行环境。checkpoint zip中的version=3是文件格式信息，不用来推断PyTorch版本。

## 已完成的诊断训练

| Run | Best epoch | Trained epochs | Test mean ΔE76 |
|---|---:|---:|---:|
| old_formal | 69 | 149 | 5.199316025 |
| previous_cpu_batch | 52 | 132 | 5.712731838 |
| cpu_torch213_repeat | 52 | 132 | 5.712731838 |
| cpu_torch291_control | 52 | 132 | 5.738210201 |

两次新训练均使用归档正式代码、相同归档数据及其哈希、原始训练参数、seed=42和原split_seed=None（有效42），628/134/134；仅验证平均ΔE76选权重。没有根据结果重新挑选模型。
PyTorch 2.13.0 CPU复跑与已保存CPU批次的全部132轮history及最终验证/测试字典完全一致；这是同seed复现检查，不计为新的独立seed。
同机2.9.1 CPU对照的初始化参数、第一批训练张量和AdamW默认参数与2.13.0一致。NumPy/Pandas/Colour/SciPy及其所比对的Python/二进制文件逐字节相同。两次均加载相同vendor/tqdm源码；其__version__字符串根据环境的发行元数据分别显示4.68.4/4.67.3，并不表示加载了不同进度条源码。
这组结果表明当前CPU软件构建条件也能影响训练数值轨迹，但不能据此分解或解释旧CUDA结果与新CPU结果之间的全部差异。PyTorch构建含底层数值库，不能将观察结果进一步归因于某一个算子或算法。

## 冻结原始权重的推理核验

原始checkpoint SHA-256：c34e54ba6169dfd0583436a9b9c27da510d8a51f7f40f3578de2a2ad15234494。冻结权重、不训练、不重新选模型，在两个CPU构建上分别评价。

| CPU构建 | 冻结原权重：测试mean ΔE76 | 测试Lab与正式保存预测的最大绝对差 |
|---|---:|---:|
| cpu_torch213_repeat | 5.199316802 | 1.90734863e-05 |
| cpu_torch291_control | 5.199317032 | 1.52587891e-05 |

冻结原权重的结果均约为5.199317，与旧保存预测约5.199316一致到所报精度。它核验了当前归档数据/特征/权重的推理结果，不能证明重新训练过程已复现。训练表为float32、补充指标统一float64；正式训练函数原float32结果另列，未混合运行。

## 尚未控制的原始条件

原始Python/PyTorch发行构建、CUDA/cuDNN/驱动、GPU型号、CPU线程数、确定性/TF32/环境变量、当时实际代码commit及源码哈希仍缺少完整原始记录。checkpoint保存了配置与权重，但没有当时的初始参数/RNG和首批训练张量，不能把当前对照当作这些条件已相同。
归档源码与本次使用的源码快照哈希一致；其与历史实际执行源码的不可变对应关系，仍需原训练同学确认。

## 源码证据

- color-dataset/src/color_mix/train.py:20–24 设置seed；419–438 划分seed回退；502 训练入口设seed。
- 同文件626–631 AdamW/scheduler/MSE；683–708 仅验证ΔE76选择；713–717 早停及加载最佳权重；810 保存training_args。
- color-dataset/requirements.txt:1–6、pyproject.toml:9–17 仅依赖下限，没有原CUDA环境锁文件。
- inputs/formal_cspnet_reference.pt 的training_args、model_config、best_epoch为二进制证据，无文本行号；原training history见inputs/formal_cspnet_metrics.json。

## 下一步

请原训练同学在原解释器运行ORIGINAL_ENVIRONMENT_RUN.md中的命令，回传runs/original_cuda_seed42/整个目录。复核脚本不会CPU回退、安装依赖、修改原项目或按测试选择模型；会保存实际环境、训练配置、初始参数/首批张量证据、原始逐轮记录、最佳权重及最终Lab预测。原CUDA结果回来之前，结论维持为“原因未完全确定”。
