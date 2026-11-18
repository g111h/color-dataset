# 数据与计算来源核验

- 冻结数据为 `revision_round_20261116\comparison\inputs\archived_training_table.csv`，SHA-256为 `004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`。944行包含48条单状态和896条组合记录。原始网格200–800 nm、1 nm间隔。
- 正式划分来自 `revision_round_20261116/comparison/split_manifest.csv`。五个种子为0、1、2、3、42，固定628/134/134。五次测试样本及其顺序、真实Lab完全一致，三种学习模型逐样本记录均核验通过。
- 反射率使用每行样本读数除以同波长的批次baseline读数。该流程与冻结源码 `data.py` 一致。`data_process/04_训练总表.py:158–201,266–272`显示baseline来自各批次baseline文件，其物理测量角色未由本次任务独立标定。
- 主计算使用实测360–780 nm、1 nm网格，与原转换器ASTM E308工作范围一致。完整表发现2491个超出[0,1]的比值，其中单状态185个，所用单状态波段异常数为0。完整异常逐条记录在out_of_range_readings.csv，未裁剪或修补。
- 48状态色度重算平均/最大ΔE76偏差为3.619e-11/6.890e-11。原转换器使用D65、CIE1931 2°，1 nm采样通过ASTM E308入口调用积分路径，归一化XYZ到0–100后除100进入Lab。
- 单状态输入来自48条不含加号的记录。组合目标光谱仅用于结果生成后的误差案例图。主预测函数仅接收两个输入反射率数组。
- 代码位置为 `src/km_baseline.py`，复用正式源码快照中的 `color_mix/spectrum_lab.py`。环境见environment.json，实际colour-science版本0.4.6。
- 本地README只确认1:1混合。数据中没有逐样本layered/premixed字段，检索的本地文本、数据处理脚本未提供可核验的工艺对应表。MM/MN/NN按C1–C7与C8–C12划分，未推断工艺类别。
