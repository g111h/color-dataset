# 第二阶段有限厚度与分层 K–M 可行性报告

## 1. Executive Summary

已实际获取、固定版本并审计 painting_tools 与 Pigmento 源码，使用第二阶段隔离环境运行前向核心、混合和叠层适配器。正常参数下两者与独立传递矩阵参考一致，A/B顺序交换导致不同光谱。稳定参考核通过14项测试，原上游的极厚层溢出和零系数边界偏差已独立记录。

当前选择 **情况C**。48个实测单状态反射率、7个绢底候选样本和胶结剂配方记录可获得，但独立K/S、物理层厚或经标定光学厚度、匹配背衬条件和逐样本层序尚缺可靠记录。本阶段实际结果是源码复现、合成验证和物理参数可辨识性结论。

## 2. Open-source Implementation Audit

painting_tools 固定commit `72f2ced444c1508dfa13ccf5e5d4e25af83fbc38`，代码LICENSE为MIT，setup.py的Apache分类字段与之不一致。Pigmento 固定commit `2d571c141a12ff9fe8e144a68349bc0405724a70`，许可限制非商业研究/非商业使用。完整许可保留在external目录，逐文件哈希和git状态用于确认源码未修改。

painting_tools 原包初始化会导入OpenCV等图像依赖；本次用私有包命名空间加载未修改的kubelka_munk.py和math.py，CPU JAX x64执行其原始公式。Haiku图像优化未运行。Pigmento面向Python2.7，本次对三项数学函数做内存语法兼容提取，去掉装饰器并提供NumPy后端。原公式、clamp和coth保留。适配范围及逐项Supported/Partially supported/Not supported/Unverified结论见open_source_capabilities.csv及两个source_audit.md。

两者核心均可执行(K,S,t,R_substrate)到完整反射光谱。painting_tools原生Painting允许显式基底，默认值为白底；Pigmento核心允许传基底，但图像layer objective从白底开始。混合与叠层通过不同操作实现。两者核心均不直接返回透射率，本项目stable_reference.py另由双通量方程推导R/T用于交叉验证。

后续优先采用painting_tools式的模块化参数接口，配合已独立验证的稳定数值核。其MIT代码许可、显式基底与独立混合/叠层结构更便于维护。两套原代码的高层图像反演任务都未被解释为CSP真实材料参数标定。

## 3. CSP-Dataset Preparation Protocol

冻结数据及编号规则哈希已核验。896条组合全部建立preparation_protocol_audit.csv，材料分组、输入状态与配方来源可追踪。冻结规则包含胶水比例、颜料/胶比例、温度、稀释和部分配方记录。这些是状态制备记录，缺少对应干膜厚度和每面积施加量。

尚未找到能确认MM分层、MN分层、NN预混以及MN上下层顺序的原始协议。A+B无序编号本身不提供物理层序，各组合机制与上/下层字段均保留Unknown。用户提供的组级背景作为待核实描述，未生成逐样本层序。

实际找到batch11的silk-01至silk-07七个原始xlsx及其baseline.xlsx，逐值匹配Lab基底总表。它们是有效的实测基底候选记录，Shell White背衬、胶结和测量几何与最终组合是否一致仍未确认。substrate_candidate_audit.csv与原始路径/哈希保留该证据，未把基底赋值为1。

## 4. Parameter Identifiability

有限层公式依赖K/S和 t*sqrt(K(K+2S))。把(K,S,t)变换为(cK,cS,t/c)，光谱保持不变。合成例中5组尺度变换的最大光谱差异为2.220e-16。另有4组不同K/S和厚度在同一S与同一基底上产生相同单波长反射率，详见single_wavelength_nonidentifiability.csv。单波长对log(K),log(S),log(t)的Jacobian秩为1，存在两个不可辨识方向。

即使基底已知，单一背衬上的每波长反射率仍只有一个方程，而K和S是两个波长相关未知量。无穷厚假设成立时可确定比值，独立K、S与层厚的尺度仍需额外约束。前向预测也可使用独立标定的Kt、St或等效层R/T，未必需要绝对微米厚度，但当前这些光学层参数同样尚未取得。训练组合数据可以支持后续有效参数研究，前提是工艺模型、尺度约束和验证流程事先明确。

## 5. Forward-model Verification

隔离环境为Python3.10.9、NumPy2.2.6、SciPy1.15.3、JAX0.6.2，CPU x64。原项目虚拟环境未安装依赖。pip freeze、pyvenv.cfg、测试输入和输出分别保存于audit和smoke目录。

14项测试覆盖独立矩阵指数核对、有限层、零厚度、无限厚极限、纯吸收/散射、能量平衡、非零基底、上下层交换、重复同层、混合、波长网格、非法参数及尺度不变性，均通过。另保存21条原代码/稳定参考的边界检查，结果见下表。这些合成参数不代表任何CSP颜料。

| case | implementation | finite | in_physical_range | max_abs_error_vs_stable_reference |
| --- | --- | --- | --- | --- |
| ordinary | stable_reference | True | True | 0.0 |
| ordinary | painting_tools_upstream | True | True | 1.5092432713026405e-06 |
| ordinary | pigmento_extracted_core | True | True | 1.1102230246251563e-16 |
| zero_thickness | stable_reference | True | True | 0.0 |
| zero_thickness | painting_tools_upstream | True | True | 1.0513993476901629e-05 |
| zero_thickness | pigmento_extracted_core | True | True | 1.3877787807814454e-16 |
| thin_layer | stable_reference | True | True | 0.0 |
| thin_layer | painting_tools_upstream | True | True | 1.0513993476873871e-05 |
| thin_layer | pigmento_extracted_core | True | True | 8.326672684688674e-17 |
| large_optical_thickness | stable_reference | True | True | 0.0 |
| large_optical_thickness | painting_tools_upstream | False | False | nan |
| large_optical_thickness | pigmento_extracted_core | False | False | nan |
| pure_absorption | stable_reference | True | True | 0.0 |
| pure_absorption | painting_tools_upstream | True | True | 0.1202423555967906 |
| pure_absorption | pigmento_extracted_core | True | True | 3.992440336664238e-09 |
| pure_scattering | stable_reference | True | True | 0.0 |
| pure_scattering | painting_tools_upstream | True | True | 0.5346017755937057 |
| pure_scattering | pigmento_extracted_core | True | True | 4.126472497034683e-09 |
| transparent_layer | stable_reference | True | True | 0.0 |
| transparent_layer | painting_tools_upstream | True | True | 0.8499882354325243 |
| transparent_layer | pigmento_extracted_core | True | True | 2.5349999599466604e-09 |

正常参数下painting_tools与参考最大差异约1.51e-6，Pigmento约1.11e-16。painting_tools的EPS使零厚度相对基底偏差约1.05e-5。大光学厚度下原cosh/sinh与exp-coth均返回NaN；零吸收/零散射极限还暴露painting_tools明显偏差。参考核通过tanh/sech等价形式避免这些数值问题。原始输出和局限均保留，未将稳定参考当作未修改的第三方实现。

同一合成A/B交换顺序，参考最大反射率差为0.149718，两套上游核心也出现约0.14972的差异。叠加两次A与一次2t厚度A一致，最大差异2.220e-16，与一次t厚度A则不同。这体现有限厚度叠层的顺序和厚度效应。

## 6. CSP-Dataset Feasibility

情况C的依据是当前物理参数约束不足。计算公式和已运行适配器具备所需前向能力，但无法由48条单基底反射率唯一确定各状态的真实K、S和t，且实际分层机制/层序、匹配基底仍未核实。当前没有科学可信的独立参数输入可供正式134样本前向预测。本阶段未进行训练集有效参数拟合或测试目标反向标定。

## 7. Experimental Results

本阶段结果是明确参数的合成前向验证与真实记录审计。真实数据的新增有限厚度/分层预测精度表为空，results/feasibility_decision.json明确记录该分支未执行。

第一阶段既有结果从五个保存预测重新核验，固定134样本平均ΔE76为14.906633，MM/MN/NN分别15.358690、15.510356、12.828665。组差异是已观测的统计事实。缺少已核实工艺规则时，不能据此建立NN预混机制的因果结论。分层、散射、透射和基底可能影响近似误差，其各自作用尚未被本数据分离。

### C5-1 自组合核查

单状态原始记录来自batch02/C5-1.csv，自组合来自batch06/C5-1+C5-1.csv。两条冻结记录及各自baseline与对应原始文件均逐值一致，96条单状态/自组合原始映射全部通过。C5两记录的Lab差为8.636255，可见光校正反射率最大差为0.050264。独立重算的Lab分别与冻结标签吻合到约1e-10精度。

因此差异已经存在于原始测量记录，当前读取映射和Lab转换可核实。重复施涂、厚度、批次/基底或实验差异的具体原因仍未确认。其余47条冻结自组合与单状态Lab相同。原始标签均保留，自组合误差未被强制归零。

## 8. Limitations and Additional Measurements

优先恢复MM/MN/NN制备协议、MN层序、名义1:1的计量定义和仪器几何。确认七条绢底记录是否具有相同Shell White背衬条件，必要时重测匹配未上色基底。随后对少量预先选定状态进行已知干膜厚度或可重复施加单位的R/T或双已知背衬测量。若先标定有效Kt/St，应明确单位与适用涂布条件，并通过A-over-B、B-over-A和重复涂层样本独立验证，再扩展48状态。详细操作建议见minimal_additional_measurements.md。

## 9. Reviewer 02 Implications

可据此说明有限厚度和有序分层K–M前向模型确实存在，且已在给定参数下复现。第一阶段结果衡量的是等权、无限厚代理的具体近似。当前尚缺独立光学层参数和经过核验的工艺顺序，更完整模型的真实验证应以材料标定为前提。

建议保留第一阶段物理参考基线并讨论适用性，将第二阶段源码/合成验证和参数需求作为研究依据。实际性能差异与可能的物理解释应分别表述。REVIEWER02_TECHNICAL_SUMMARY.md提供英文技术依据，论文和已有回复文件保持原内容。

## Reproducibility and integrity

README列出固定仓库版本、依赖与全部运行命令。external保留原许可，适配器和稳定参考均位于src。audit含源码能力表、参数矩阵、逐组合工艺表、绢底与自组合证据。smoke含合成参数、每波长期望/实际结果和测试日志。所有参数选择均为前向合成验证设计，未依据CSP测试误差选取。
