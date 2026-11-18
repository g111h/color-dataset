# Reviewer 02 分组评估

## 来源与版本

附件给出的5.20/4.60/11.44/2.62/56.72%对应历史原始checkpoint，因此指定输出文件报告该版本。当前论文采用的5.64五种子版本另存current_five_seed文件，两个版本分别保留。训练入口位于冻结源码src/color_mix/train.py，evaluate与predict流程使用原编码器和目标逆标准化。指标复用scripts/evaluate_baselines.py中的delta_e76及aggregate_metrics。原始权重使用color-dataset/outputs/aaa_final/best.pt，历史预测使用comparison/inputs/formal_cspnet_test_predictions.csv，数据使用comparison/inputs/archived_training_table.csv。原始seed=42、split_seed=None有效回退42，按无序状态对分组划分，628/134/134。本次通过原划分函数恢复并与保存清单逐项比对。

## 数值核验

48个状态分类与编号规则核对一致，896个组合的组数量与任务提供数值相符。历史预测和当前清单测试成员与目标相同，历史保存行序不同，导出保留历史顺序并按ID对应。重新加载原权重和保存标准化参数后，推理Lab与历史保存预测最大分量差为1.9073486e-05，均值复评为5.199316732。主表复算历史保存预测，所有整体指标均与文中两位小数结果吻合。float64复算与原训练器float32汇总的微小差异已记录。原始checkpoint可重新推理复现5.1993，并不意味着已能从头训练复现该结果；新旧训练结果差异的原因仍未解决，本次分组评估不建立两套训练流程的等价性。每个测试样本恰好归入一组，误差均有限且非负；组数量合计134，按样本数量加权的组均值与整体均值一致。

## 历史5.20版本

| Group | n | Mean ΔE*ab | Median | P95 | <5 (%) | MAE Lab | Mean 95% bootstrap CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MM | 56 | 4.9539 | 4.1045 | 11.2578 | 58.9286 | 2.4370 | [4.1633, 5.8642] |
| MN | 51 | 5.5903 | 4.9821 | 9.4513 | 50.9804 | 2.8717 | [4.8662, 6.3662] |
| NN | 27 | 4.9700 | 3.2851 | 11.9392 | 62.9630 | 2.5049 | [3.7534, 6.3405] |
| Overall | 134 | 5.1993 | 4.5989 | 11.4396 | 56.7164 | 2.6161 | [4.6886, 5.7563] |

## 当前5.64五种子版本

| Group | n | Mean ΔE*ab ± seed SD | Median ± seed SD | P95 ± seed SD | <5 (%) ± seed SD | MAE Lab ± seed SD | Mean 95% sample-bootstrap CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MM | 56 | 5.2158 ± 0.2039 | 4.5210 ± 0.1255 | 11.6989 ± 1.8311 | 57.5000 ± 3.4349 | 2.5668 ± 0.1090 | [4.4536, 6.0733] |
| MN | 51 | 6.3013 ± 0.2927 | 5.7506 ± 0.3099 | 12.2735 ± 0.5206 | 37.6471 ± 6.5620 | 3.1677 ± 0.1843 | [5.5964, 7.0511] |
| NN | 27 | 5.2877 ± 0.7117 | 4.4745 ± 0.7710 | 11.4207 ± 1.5219 | 57.7778 ± 9.2962 | 2.5982 ± 0.3368 | [4.2023, 6.4598] |
| Overall | 134 | 5.6434 ± 0.0911 | 5.0414 ± 0.2492 | 12.0880 ± 0.4021 | 50.0000 ± 3.6560 | 2.8019 ± 0.0523 | [5.1606, 6.1669] |

五种子为已有0、1、2、3、42，指标先逐种子计算再取均值，SD为样本SD（ddof=1）。样本bootstrap在134个独特测试ID内进行，每次保留同一ID的五个模型误差，再取平均。因此样本bootstrap区间条件于这五个固定模型，训练种子SD另列。历史表区间条件于单个原始模型。两种区间均采用普通非参数百分位bootstrap、10000次组内有放回抽样、2.5%与97.5%分位数（linear）。bootstrap固定种子为20261117，各组使用SeedSequence([20261117, group_index])。该随机数仅用于统计重采样，模型种子与原划分沿用原记录。

## 数据集覆盖

| Group | Planned | Retained | Excluded | Retention (%) | Planned share (%) | Retained share (%) |
| --- | --- | --- | --- | --- | --- | --- |
| MM | 406 | 406 | 0 | 100.00 | 34.52 | 45.31 |
| MN | 560 | 280 | 280 | 50.00 | 47.62 | 31.25 |
| NN | 210 | 210 | 0 | 100.00 | 17.86 | 23.44 |
| Overall | 1176 | 896 | 280 | 76.19 | 100.00 | 100.00 |

计划数量还由48个实测状态的完整无序组合（含自组合）独立核算，缺失的280个组合全部属于MN。28个矿物状态中14个无保留MN组合，另14个各有20个，具体状态与目数在audit/mineral_state_MN_coverage.csv。系统剔除改变了材料状态配对的覆盖范围。制备中持续斑驳或覆盖不均的原因来自任务提供的制备记录说明，当前核验可确认覆盖缺口与分组数量。覆盖率和测试预测误差分别统计，覆盖比例变化不对应相同比例的精度变化。

## 解释与边界

历史版本保留MN的观察平均误差为5.5903，与MM之差为+0.6364，与NN之差为+0.6203。当前五种子版本保留MN的观察平均误差为6.3013，与MM之差为+1.0854，与NN之差为+1.0136。这些是保留测试子集上的描述性差异，材料配对与制备流程共同变化，不能将差异完全归于流程。280个剔除组合缺少经验证参考目标，其预测误差无法由现有测试集量化。未见状态、剔除组合或新流程需要单独验证。中国绘画中的斑驳可具有艺术纹理价值，当前研究聚焦视觉颜色再现与色度表征范围。现有剔除记录不足以判断粗粒组合的颜色重复性。

## 文件保护与复现

新增训练次数为0。6741个受保护既有文件校验一致，主项目Git状态与任务开始时一致。该Git仓库原有的修改/未跟踪文件已在audit/git_before.txt记录。本次新文件全部位于本独立目录，未覆盖既有结果。执行命令及清单见README和audit/created_files.csv。

## English interpretation

The systematic exclusion of 280 MN combinations reduced MN retention to 50.00% and its dataset share from 47.62% of the planned design to 31.25% of the retained dataset. The retained dataset contains 406 MM, 280 MN, and 210 NN combinations. Fourteen of the 28 mineral states have no retained MN combinations, while the other fourteen each have 20. The original held-out set includes 56 MM, 51 MN, and 27 NN combinations. For the historical manuscript checkpoint, the corresponding mean CIE 1976 errors were 4.9539, 5.5903, and 4.9700, with an overall mean of 5.1993. The current five-seed evaluation yielded group means of 5.2158, 6.3013, and 5.2877, respectively, and an overall mean of 5.6434. These evaluations characterize prediction under the retained material and preparation conditions. Percentile bootstrap intervals used 10,000 resamples of retained test combinations within each subset. Material pairing and preparation procedure vary together, so the observed group differences cannot be attributed solely to preparation protocol. The excluded combinations lack validated reference targets, and their prediction errors and generalization remain unquantified. Persistent mottling can have artistic textural value in Chinese painting. The present evaluation addresses visual color reproduction within the dataset colorimetric scope.
