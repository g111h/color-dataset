# CSP-Net：审稿补充色差评价

此目录独立于现有训练及评价流程，只读取 `outputs/aaa_final/error_analysis/` 中已保存的测试集结果，不加载模型或重新训练。测试样本134个，真实值和预测值一一配对，不筛选样本。

从工作区根目录重新运行：

```powershell
./.venv/Scripts/python.exe color-dataset/reviewer_analysis/color_difference_comparison/analyze.py
```

依赖沿用现有环境的 numpy、colour-science、matplotlib；不需要安装新依赖。结果写入本目录的 `results/`，重复运行只更新本目录产物。

主要结果：

- `results/comparison_report.md`：中英文符号的双指标对照表、分段分布、口径与验证说明。
- `results/summary_comparison.csv`：两列指标的数值汇总，UTF-8 BOM 编码，便于 Excel 打开。比例单位为百分数。
- `results/error_distribution.csv`：分段数量及比例，区间覆盖所有样本且互不重叠。
- `results/per_sample_comparison.csv`：保留样本标识、原始 Lab 及原有误差列，增加复算 ΔE76、ΔE00 及各阈值标记；样本顺序与输入一致。
- `results/error_distribution.png`：分段分布与经验累计分布图。
- `results/summary.json`：完整精度数值、依赖版本、输入哈希及计算参数。
- `results/reference_validation.csv`：全部34组公开参考数据的计算核对。

`original_files_sha256.json` 记录分析开始前主项目已有文件的 SHA-256（排除本分析目录、.git 和 Python 缓存）。运行前后核对这些文件，发现变化则停止。此快照只用于确认本次未修改原有文件；若以后有意修改主项目，不应据此静默更新快照或误报仍未变化。

计算方法：ΔE76 为 Lab 欧氏距离；ΔE00 使用 `colour.difference.delta_E_CIE2000(..., textiles=False)`，在 reference 数值域计算，参数 kL=kC=kH=1。输入直接使用现有 Lab，不重新进行光谱或色空间转换。

CIEDE2000 校验数据由浏览工具取得后按原数值保存（分隔空白已标准化），来源：

- Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations. *Color Research & Application*, 30(1), 21–30. DOI: 10.1002/col.20070.
- 论文：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/ciede2000noteCRNA.pdf
- 34组参考数据：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt

论文建议表述：ΔE76 用于量化 CIELAB 坐标预测误差，并保持与既有模型评价的一致性；ΔE00 提供进一步的感知色差评价。保留两种指标作为互补评价，不需要为了新增评价重新训练或更换输出色空间。ΔE00 数字较小不能作为模型性能提升的证据。阈值1、2、3、5在这里是描述性统计界限，其感知解释需要相应文献与观察条件支撑，不能直接证明修复可接受性。

注意主项目已有分组分析脚本使用的是验证集。本目录固定分析论文5.20及56.72%对应的测试集，请勿将两个划分的数据混用。
