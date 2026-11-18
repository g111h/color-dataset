# Hue-resolved chroma analysis

## 数据与计算口径

两个色度版本分别分析，不合并样本或指标。只使用正式ID清单中的896个保留组合；额外48条单颜料输入记录和历史排除组合均不纳入。
Chroma/Hue直接由保存的实测色度值计算：C*ab=sqrt(a*²+b*²)，h=atan2(b*,a*) mod 360°。未使用预测、候选配方或RGB值。
12个区间为[0°,30°)、…、[330°,360°)。C*=0的色相未定义，排除并单独计数。
分位数采用NumPy linear方法。CSV中的Proportion为区间内比例（0–1），下表以百分比展示。
N<30标为样本量较少，仅提示P90等分位数解读应谨慎；不排除样本，不是统计显著性、精度保证或CIE分类标准。
C*ab≥20是本分析的操作性阈值，不是CIE官方‘高彩度’等级。没有进行显著性检验。
样本ID清单：`reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b/split_manifest.csv`；SHA-256 `54b45b16db1699bd7cb30e990e693e638166d56a921be35bfad7984e6fd5dbcd`。

## A_2deg

数据：`E:\桌面\python\color-dataset\color-dataset\data\Lab训练总表.csv`；SHA-256 `8e3c95a5640f7fcf25b9bb535604cc9d45651d0bf8ba7c963539f5f6bb4c4071`。
有效分析样本=896；零彩度排除=0；12区间N之和=896，校验通过。
独立核验2°占据率：165/180=91.67%。30°分区用于本表，不替代原2°分箱指标。

| 色相区间（°） | N | Median C* | Q1 | Q3 | P90 | N(C*≥20) | 区间内比例（%） | L* P5 | L* P95 | 小样本提示 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [0, 30) | 159 | 30.03 | 17.26 | 39.30 | 48.27 | 112 | 70.44 | 35.19 | 78.08 | — |
| [30, 60) | 258 | 39.63 | 22.44 | 55.22 | 67.55 | 209 | 81.01 | 34.99 | 71.48 | — |
| [60, 90) | 108 | 35.46 | 6.11 | 44.42 | 65.97 | 73 | 67.59 | 47.01 | 93.07 | — |
| [90, 120) | 42 | 23.59 | 9.36 | 28.17 | 36.74 | 24 | 57.14 | 51.25 | 85.07 | — |
| [120, 150) | 23 | 15.42 | 7.31 | 20.88 | 23.33 | 6 | 26.09 | 35.58 | 82.48 | N<30，谨慎解读 |
| [150, 180) | 44 | 12.31 | 9.34 | 17.47 | 28.59 | 6 | 13.64 | 36.32 | 80.19 | — |
| [180, 210) | 60 | 16.69 | 11.45 | 26.81 | 32.84 | 23 | 38.33 | 43.05 | 82.56 | — |
| [210, 240) | 51 | 17.88 | 11.78 | 23.23 | 28.22 | 18 | 35.29 | 39.31 | 78.16 | — |
| [240, 270) | 63 | 24.17 | 16.66 | 33.25 | 38.26 | 43 | 68.25 | 28.47 | 69.15 | — |
| [270, 300) | 30 | 13.28 | 9.81 | 16.65 | 20.65 | 4 | 13.33 | 28.04 | 74.42 | — |
| [300, 330) | 25 | 11.99 | 5.94 | 15.44 | 17.02 | 0 | 0.00 | 29.97 | 79.96 | N<30，谨慎解读 |
| [330, 360) | 33 | 13.42 | 6.22 | 18.03 | 22.10 | 6 | 18.18 | 32.79 | 78.22 | — |

各区间彩度中位数为11.99–39.63，显示典型彩度随色相方向变化；这是描述性差异，不作显著性结论。
C*≥20共524个，其中[0°,90°)有394个，占这一子集的75.19%。数量最多的三个区间为：[30, 60)：209个（区间内81.01%）；[0, 30)：112个（区间内70.44%）；[60, 90)：73个（区间内67.59%）。
区间样本数量本身不均衡，因此应同时查看数量、区间内比例和L*分位范围，不能只凭绝对数量判断彩度集中程度。
N<30区间：[120, 150)、[300, 330)。该标记不表示其余区间的分位数具有已知置信精度。

### A_2deg 英文LaTeX结果描述

```latex
For the CIELAB data under illuminant~A and the CIE 1931 $2^\circ$ standard observer, median chroma across the 12 $30^\circ$ hue sectors ranged from 11.99 to 39.63. Of the 524 samples with $C_{ab}^*\geq20$, 394 (75.19\%) occurred within $0^\circ\leq h_{ab}<90^\circ$. Broad hue-angle occupancy therefore coexisted with hue-dependent chroma distributions; it did not indicate uniform chroma coverage or establish perceptual color-gamut coverage. Sector quantiles are descriptive, with sectors containing fewer than 30 samples flagged for caution.
```

## D65_2deg

数据：`E:\桌面\python\color-dataset\color-dataset_reproduce_520_currentcode_olddata\data\Lab训练总表.csv`；SHA-256 `004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb`。
有效分析样本=896；零彩度排除=0；12区间N之和=896，校验通过。
独立核验2°占据率：170/180=94.44%。30°分区用于本表，不替代原2°分箱指标。

| 色相区间（°） | N | Median C* | Q1 | Q3 | P90 | N(C*≥20) | 区间内比例（%） | L* P5 | L* P95 | 小样本提示 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [0, 30) | 163 | 32.36 | 21.09 | 40.85 | 46.62 | 123 | 75.46 | 33.02 | 73.79 | — |
| [30, 60) | 193 | 32.13 | 18.27 | 49.13 | 61.90 | 136 | 70.47 | 32.53 | 65.85 | — |
| [60, 90) | 87 | 33.62 | 5.14 | 45.11 | 64.49 | 53 | 60.92 | 46.68 | 92.28 | — |
| [90, 120) | 63 | 30.37 | 11.40 | 38.80 | 44.58 | 44 | 69.84 | 44.99 | 91.02 | — |
| [120, 150) | 40 | 17.67 | 8.87 | 27.30 | 31.86 | 18 | 45.00 | 36.19 | 85.11 | — |
| [150, 180) | 74 | 18.01 | 13.29 | 29.73 | 35.02 | 30 | 40.54 | 42.04 | 80.45 | — |
| [180, 210) | 31 | 10.94 | 5.35 | 15.04 | 19.63 | 3 | 9.68 | 42.02 | 85.27 | — |
| [210, 240) | 38 | 12.16 | 7.85 | 16.23 | 18.22 | 2 | 5.26 | 41.08 | 79.08 | — |
| [240, 270) | 41 | 20.19 | 14.96 | 24.58 | 30.81 | 21 | 51.22 | 34.54 | 70.42 | — |
| [270, 300) | 54 | 18.01 | 12.67 | 24.10 | 31.49 | 22 | 40.74 | 28.04 | 76.34 | — |
| [300, 330) | 38 | 14.98 | 9.23 | 18.71 | 23.38 | 8 | 21.05 | 29.30 | 80.94 | — |
| [330, 360) | 74 | 19.04 | 11.91 | 25.78 | 31.11 | 33 | 44.59 | 33.52 | 78.92 | — |

各区间彩度中位数为10.94–33.62，显示典型彩度随色相方向变化；这是描述性差异，不作显著性结论。
C*≥20共493个，其中[0°,90°)有312个，占这一子集的63.29%。数量最多的三个区间为：[30, 60)：136个（区间内70.47%）；[0, 30)：123个（区间内75.46%）；[60, 90)：53个（区间内60.92%）。
区间样本数量本身不均衡，因此应同时查看数量、区间内比例和L*分位范围，不能只凭绝对数量判断彩度集中程度。
N<30区间：无。该标记不表示其余区间的分位数具有已知置信精度。

### D65_2deg 英文LaTeX结果描述

```latex
For the CIELAB data under illuminant~D65 and the CIE 1931 $2^\circ$ standard observer, median chroma across the 12 $30^\circ$ hue sectors ranged from 10.94 to 33.62. Of the 493 samples with $C_{ab}^*\geq20$, 312 (63.29\%) occurred within $0^\circ\leq h_{ab}<90^\circ$. Broad hue-angle occupancy therefore coexisted with hue-dependent chroma distributions; it did not indicate uniform chroma coverage or establish perceptual color-gamut coverage. Sector quantiles are descriptive, with sectors containing fewer than 30 samples flagged for caution.
```

## 与现有论文图和91.7%表述的关系

原脚本默认读取当前A/2°主表并绘制原图，其91.7%注释与165/180=91.67%对应。A_2deg附表与该图使用同一Lab数据版本，但本表严格限定896组合；原图读取944条有效记录。
D65_2deg附表使用正式归档D65/2°Lab，170/180=94.44%。它是另一个色度口径，不能把其中的扇区彩度值不加标注地接到A版本图上。
本次保留原图及论文当前91.7%的报告，不调整任何阈值维持该值。91.7%也不是94.44%在同一口径下的四舍五入结果；‘保守’措辞不消除数据版本区别。

## 中文解释与Section 3.3表述建议

两个版本的12个30°方向均有样本，但典型彩度、上分位彩度、C*≥20比例及明度分布随方向变化。较广的角度分布并不等于均匀的彩度覆盖。
Hue-angle occupancy只记录角度方向是否出现；本分析增加了该方向上的径向彩度和明度分布描述，但仍没有定义参考色域或计算三维感知色域覆盖百分比。
可据此描述‘色相方向多样，同时彩度在不同方向上受到不同程度限制’或‘色相多样性与较有限、非均匀的彩度分布并存’。应同时保留较高彩度子集的存在，避免把全部样本概括为低彩度。
‘克制’‘典雅’等属于审美或艺术史解释。本分析未引入具体艺术史文献，不能直接证明这些判断，也不能声称已经证实与某文献一致；色度结果只能为后续有明确文献依据的讨论提供描述性证据。

## 文件与运行方式

新增功能位于原data_process/13_sRGB色相与彩度分布总览.py，不另建Python分析脚本。运行：

```powershell
./.venv/Scripts/python.exe -B 'color-dataset/data_process/13_sRGB色相与彩度分布总览.py' --hue-chroma-only
```

## 现有图片SHA-256验证

运行前后104个现有PDF/PNG/SVG逐字节哈希一致；两个输入表及样本ID清单也保持不变。
下表的SHA-256同时为运行前值和运行后值。分析分支未调用任何绘图或图片保存函数。

| 图片路径（工作区相对） | SHA-256（前=后） |
|---|---|
| `color-dataset/data_design/analysis_cielab_trajectory_response_overview.png` | `823520f3d719881e6f0f6360c140fe2783e64384b9aabc756cfe95a7704dfd62` |
| `color-dataset/data_design/analysis_cielab_trajectory_response_overview.svg` | `83e2156a42ceef237a3fc9b91680dacfc359400e5580c5c17d3aba9b7aa82671` |
| `color-dataset/data_design/analysis_compound_plant_formula_trajectory.png` | `71b0e364b55d59551b10a9ba48a99f2d9cc82c2713a96b5933f75b38a7fe4f8e` |
| `color-dataset/data_design/analysis_compound_plant_formula_trajectory.svg` | `de799dcc76e23313ff07ee6af293be3be0483a5f540dce7847b65e24d2426119` |
| `color-dataset/data_design/analysis_plant_dilution_response_normalized.png` | `dcacabc95f92232e0e1a5f8d06e888172c09c4785803516fb20038eb96e8a98b` |
| `color-dataset/data_design/analysis_plant_dilution_response_normalized.svg` | `c9c62babf76848ebedb29e07313b7372f9d2eccc75ea732e48108be6d09e59f7` |
| `color-dataset/data_design/analysis_plant_dilution_response_raw.png` | `1aeb101bcda585affed15e2afedcb38d1fe76d55ff9e452340261abc68278a19` |
| `color-dataset/data_design/analysis_plant_dilution_response_raw.svg` | `1fc8235b9a70f58d35645fc6cb4a2cc98cdc47c5424e36115762490bee734f91` |
| `color-dataset/data_design/analysis_representative_reflectance_evidence.png` | `6f8a0ab1cf140a692a1de4b10941cdddf6848fab4a6de4fb6d551042c165c237` |
| `color-dataset/data_design/analysis_representative_reflectance_evidence.svg` | `d699e1b265877fa26196ea35f10bd1207420e01f3f3203f3d9ce3bbc1a5faa88` |
| `color-dataset/data_design/appendix_representative_formulation_cases.png` | `fb3f7f6622308c161db30c2f64db6fedc9cb9363acd26cc5bcf2898d52c57b69` |
| `color-dataset/data_design/appendix_representative_formulation_cases.svg` | `f7c2de5f9b5a7c85fac2ca4cfbf03ce5a1f07b12af8d19e6c24219e939c474eb` |
| `color-dataset/data_design/cspnet_baseline_test_performance.png` | `b617ed3b4cc2dde6e140ad8c134315642a8f38135abcbb40c5455e709ceea0f4` |
| `color-dataset/data_design/cspnet_baseline_test_performance.svg` | `810d80375b75b8d422e6771de03c469762eb5f52addd446a7f9bc19f33e715f5` |
| `color-dataset/data_design/cspnet_framework.png` | `0d42417a19cf83b20ba07ff80198253fd7390aaaef6436c15b7e202de2a825bd` |
| `color-dataset/data_design/cspnet_framework.svg` | `19ef8e430641d0306f47666782b05b20982be54072c5a21d009ad6a0f7886593` |
| `color-dataset/data_design/cspnet_framework_manuscript_width_preview.png` | `51faf7b84e024c923ec936abf5664bc7ab1e7754cd52a7186fff1fdd5b099358` |
| `color-dataset/data_design/cspnet_grouped_validation_error_analysis.png` | `0da64629a932acc29925fe708ad75effb6ba4e13127400736295e1c7c69020f0` |
| `color-dataset/data_design/cspnet_grouped_validation_error_analysis.svg` | `68db1e1fc16acc1207728e3429fe44742c2f6f132d3136b500d59bc0e4733547` |
| `color-dataset/data_design/dataset_class_spectral_stability_separation_overview.png` | `66feb6fbebe81d433eb10dd45284487f91a3ecb2c6dd858503703612e5aaa14e` |
| `color-dataset/data_design/dataset_class_spectral_stability_separation_overview.svg` | `6313cd951572612a7139cc452c8d65c4c5e600abf5c5690d1938918ee8fdb0f8` |
| `color-dataset/data_design/dataset_lab_coverage_spacing_connectivity.png` | `e5bbe5c9464c156a29e3a1eff05939d676cc250fba3b2f2979ffe989903e9a45` |
| `color-dataset/data_design/dataset_lab_coverage_spacing_connectivity.svg` | `7e5f36f24958296fe4d64285b37725d803116700fddb40de0dc92ddba71da3f9` |
| `color-dataset/data_design/dataset_mixture_atlas_overview.png` | `4b8599a233ca2fcf511526fd15ba8e4998264ba7288ed6cf308171c504ca1df3` |
| `color-dataset/data_design/dataset_mixture_atlas_overview.svg` | `51fae9ed09d9b7c1f9ebe9c870c5292c4d3b511078fbc2668f0f8f743ab821f8` |
| `color-dataset/data_design/findings_generated_pair_delta_e_distribution.png` | `5f509fc9c5bc973a46dea640345d5032cc9218d2cbbe58f65432d5173a714818` |
| `color-dataset/data_design/findings_generated_pair_delta_e_distribution.svg` | `c6ffcdf0e6dc906300fd54ca096f8620a887f4692144c361d0ca8bd92ce48d07` |
| `color-dataset/data_design/findings_srgb_hue_chroma_distribution.png` | `14106135b7fb593be20ea836f9f15beff80acda5b5b9fc2dc678f8ff6763b655` |
| `color-dataset/data_design/findings_srgb_hue_chroma_distribution.svg` | `739b70a0297c0033b01b913bb41758e4760f3b7630ac680b52ac3784b4fc956e` |
| `color-dataset/data_design/method_silk_substrate_consistency.png` | `71d86f8abc9fc30ac02172b037dfb9ac47aafadab909002d78bf5eac8d9af2ff` |
| `color-dataset/data_design/method_silk_substrate_consistency.svg` | `d6d97e2258006bbc6561d47cda80f1eee09ef367d59102fdf3f5148c5322a2fb` |
| `color-dataset/data_image/48_pigments.pdf` | `b34feb9171cd8cff86ae019255776ef83161f15000990ffd61f8fa1ad09bba26` |
| `color-dataset/data_image/analysis_cielab_trajectory_response_overview.pdf` | `c17f42c55678414bb4ade02a6b81dd34244263e62939b11f996ee95f7c94ec17` |
| `color-dataset/data_image/analysis_compound_plant_formula_trajectory.pdf` | `1541b37378dfe31185f8da85829c68242b01a750f82341f8f9d395743be6514d` |
| `color-dataset/data_image/analysis_plant_dilution_response_normalized.pdf` | `0efa51335dbc77733d01ea38bf959e90ec213f6b6b607cc428bf7858ab77d3cd` |
| `color-dataset/data_image/analysis_representative_reflectance_evidence.pdf` | `c6560bfc336f404da9a8fdeb3fe354372d884fca6df39097029f13865df24519` |
| `color-dataset/data_image/appendix_representative_formulation_cases.pdf` | `e99a31c02eb3e53d5843c6c17488f1de55af7ddfa50659a622513444e078007a` |
| `color-dataset/data_image/cspnet_baseline_test_performance.pdf` | `c6952e196fa53f66efdbeaa1dd7befa8282ecf6b743e31ad49ea28fd92447094` |
| `color-dataset/data_image/cspnet_framework.pdf` | `508b18c4a8ce704d6acc1d92d897a2adcdc0fa5ecf8ddc9fa4cc5c5bdae83c90` |
| `color-dataset/data_image/dataset_class_spectral_stability_separation_overview.pdf` | `7a063f93177ca1b13407db1cf2ba595f9682cdbd9e9cc804823f30c3f38bbbb9` |
| `color-dataset/data_image/dataset_lab_coverage_spacing_connectivity.pdf` | `9fa8a1679136c23a58c9f9e8299fd8229ca5db54c5b2e22fc64494cb3e565ed0` |
| `color-dataset/data_image/dataset_mixture_atlas_overview.pdf` | `f271770723f9efd03195f3e328d8e9794ae014a05d1e1611346009dc95b66438` |
| `color-dataset/data_image/findings_srgb_hue_chroma_distribution.pdf` | `73fdab59d539cdd92edf5f832f9dfcef81d1b6b5fd8a1cf5d81fadd39faf2fd1` |
| `color-dataset/data_image/method_silk_substrate_consistency.pdf` | `d13d7cd03df1eaf87cb49da816846363a731b1fcfdb4df50d2ecaec6b65f66e4` |
| `color-dataset/data_image/workflow.pdf` | `d71a94bebced24d8c9474317cc7500fd4491019c546ad7ec5d19b152aec938e5` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/48_pigments.pdf` | `73e2656038c834e1b3ac613d05053c5cc92068cd64abb34c114e91da978c65b5` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/48_pigments.png` | `6e327e160bf0bbd746d5de04aad32c640d9f4479bc8c35d0bc4d055a7e1dfb7f` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/analysis_cielab_trajectory_response_overview.pdf` | `c17f42c55678414bb4ade02a6b81dd34244263e62939b11f996ee95f7c94ec17` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/analysis_compound_plant_formula_trajectory.pdf` | `1541b37378dfe31185f8da85829c68242b01a750f82341f8f9d395743be6514d` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/analysis_plant_dilution_response_normalized.pdf` | `0efa51335dbc77733d01ea38bf959e90ec213f6b6b607cc428bf7858ab77d3cd` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/analysis_plant_dilution_response_raw.pdf` | `bde4c11910750b7b20891ec4eb70465d4727da0a3e004ccfce661c3c76a4d13b` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/analysis_representative_reflectance_evidence.pdf` | `c6560bfc336f404da9a8fdeb3fe354372d884fca6df39097029f13865df24519` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/appendix_representative_formulation_cases.pdf` | `e99a31c02eb3e53d5843c6c17488f1de55af7ddfa50659a622513444e078007a` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/cspnet_framework.pdf` | `12e2fc8d7ed99e81a77ec1eafeceb58a25e2c6c479fbf7c010bf0ff9fcb65a24` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/cspnet_grouped_validation_error_analysis.pdf` | `7964899720204b875ce8f4aab4d6f0ebece3898218178dfe9a14eec438cc6a77` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/dataset_class_spectral_stability_separation_overview.pdf` | `7a063f93177ca1b13407db1cf2ba595f9682cdbd9e9cc804823f30c3f38bbbb9` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/dataset_lab_coverage_spacing_connectivity.pdf` | `9fa8a1679136c23a58c9f9e8299fd8229ca5db54c5b2e22fc64494cb3e565ed0` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/dataset_mixture_atlas_overview.pdf` | `f271770723f9efd03195f3e328d8e9794ae014a05d1e1611346009dc95b66438` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/findings_generated_pair_delta_e_distribution.pdf` | `7b50261e3a24b124baf0f118c8e754b6047ebd8ba706c2e6dfc51f9d0d6b8ff5` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/findings_srgb_hue_chroma_distribution.pdf` | `c672bbf6beda54a3a73945ded9273bb187021e4eb24db2c64ae20cae8e492102` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/method_silk_substrate_consistency.pdf` | `d13d7cd03df1eaf87cb49da816846363a731b1fcfdb4df50d2ecaec6b65f66e4` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/workflow.pdf` | `d71a94bebced24d8c9474317cc7500fd4491019c546ad7ec5d19b152aec938e5` |
| `color-dataset_reproduce_520_currentcode_olddata/data_image/workflow.png` | `70f7fd6c5f5f09e7d296bd562a1a2d7c1022e680d7cfd5d06f661fde616b98ee` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/12绫籆IELAB杞ㄨ抗鎬昏.png` | `af90dc49d35f3ad2c8ab98896e8275db26fce3c5dc43998d1a5b753b5406b116` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/12绫籆IELAB杞ㄨ抗鎬昏.svg` | `99102298decf52a6dfc40c2b2922e5b1f4a0bff27985f85dcde931a1ef552477` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/12绫诲厜璋变唬琛ㄦ洸绾夸笌tSNE鎬昏.png` | `de8897ed6f396f205b8e2c556a906c011c87668d5b10d82a9409811615ae816e` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/12绫诲厜璋变唬琛ㄦ洸绾夸笌tSNE鎬昏.svg` | `97b462be38bc186de4d22b2ff029e945fa1cb783434e3fbf522684277c2eb590` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/3缁勪唬琛ㄦ€у弽灏勭巼璇佹嵁.png` | `8abd1039035d7279742086c83560d5e5c340172a246ac3fd20615ea8e6eca821` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/3缁勪唬琛ㄦ€у弽灏勭巼璇佹嵁.svg` | `89262d4e6cc74d3385bc6fbb13e879226e42597abefcf7cb54003b263d770088` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/Atlas_944_涓夌被鎬昏.png` | `4c97b6c6fdbf6b557d1354ed5d75fd7b656c6c190523f3f15c9056d6fcd9e3a3` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/Atlas_944_涓夌被鎬昏.svg` | `db4145b5222442846f60eb94a451676b4c6bb358df51a7a5949f2c7f98b0cc52` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/Color_Atlas_944.png` | `40a22fe1ddbd07205dbe125190658693a287ed521550668807b3570aee29a564` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/Color_Atlas_944.svg` | `0d867639e95658fa19b019fd78604a662b64ec314b4b463562c4ace94035ab12` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/Lab鎰熺煡绌洪棿_鍗犳嵁涓庨偦鍩熷潎鍖€鎬缁煎悎.png` | `bd989c09b658c8d468f2800a4f28f7386f5ebea0f819dda4a5e1b64e1b3f8ee8` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/Lab鎰熺煡绌洪棿_鍗犳嵁涓庨偦鍩熷潎鍖€鎬缁煎悎.svg` | `51009cb6035b09c80445fc77fbb2ca12495fa50c685b501b983dd20ed4e8f8ad` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/sRGB鑹茬浉涓庡僵搴﹀垎甯冩€昏.png` | `b144b6f8975228ca43af2321acb0936578df9ca3cd791a19e19ba750b610cc4a` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/sRGB鑹茬浉涓庡僵搴﹀垎甯冩€昏.svg` | `d5b0c66c9135d5f9509a0acb6fd48717abbfa20eeaca6b22b919b284d7e5c7e9` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/娴佺▼.png` | `70f7fd6c5f5f09e7d296bd562a1a2d7c1022e680d7cfd5d06f661fde616b98ee` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/绫婚棿鍒嗙_all_membership_璐ㄥ績璺濈鐑浘.png` | `e9be342742b8fe2f9efe8d4641b47618d89a1ea76d6cf6b3c52be0cc4050a0e0` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/绫婚棿鍒嗙_all_membership_璐ㄥ績璺濈鐑浘.svg` | `c96bde028fe6f6affae449e5dde3b82ecacc99319bd993e47f47355c7808dd96` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/绫婚棿鍒嗙_self_only_璐ㄥ績璺濈鐑浘.png` | `f7c9e5ceffa0f4f05d2d7e9108f01a70d70032b8aa2465394bf963ce08169eb4` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/绫婚棿鍒嗙_self_only_璐ㄥ績璺濈鐑浘.svg` | `9065fe453ed626c847ef57baf11bca104d3bdc22dae9b4b7f913ae6d12ceb479` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/鍩哄簳_鏍锋湰闂磋壊宸绾挎暎鐐瑰浘.svg` | `f6b07ccdca1c73c3038e8ae15691d65648fb3fd49c3c2bbc688b32d9b4402d22` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/鎬昏鏁ｅ竷鍥綪CA.png` | `1ec840c9537d4ca03ff576ce7bd55c9f1cdeffb4744ae287caad61c2e795ff98` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/鎬昏鏁ｅ竷鍥綪CA.svg` | `605470908cf832dc82d86d31402bd66a016f176575d6196dd402294dcfb8baa1` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/鎬昏鏁ｅ竷鍥総-SNE.svg` | `04aa49ec80d772b0749bd8df5e7a078ed9db0eb6605e8e790c9e68e715c4ccb5` |
| `color-dataset_reproduce_520_from_dd43bb7/data_image/鑹插僵绌洪棿鑼冨洿.png` | `faf9c021772a98d97f5f6ea8d1dd7a07063d078f6086bbb550293cd268420970` |
| `color-dataset_reproduce_520_gitclone/data_image/48_pigments.pdf` | `73e2656038c834e1b3ac613d05053c5cc92068cd64abb34c114e91da978c65b5` |
| `color-dataset_reproduce_520_gitclone/data_image/48_pigments.png` | `6e327e160bf0bbd746d5de04aad32c640d9f4479bc8c35d0bc4d055a7e1dfb7f` |
| `color-dataset_reproduce_520_gitclone/data_image/analysis_cielab_trajectory_response_overview.pdf` | `dc8138de02d6082cfc892841a783450af8635d7524754e8890a176f1e97baaf4` |
| `color-dataset_reproduce_520_gitclone/data_image/analysis_compound_plant_formula_trajectory.pdf` | `f96409f54f38da32d9fef29a197e7aae57870d5ee08257a2e48fdc9eb953b3fa` |
| `color-dataset_reproduce_520_gitclone/data_image/analysis_plant_dilution_response_normalized.pdf` | `b8c113b2d1f0c07cf1193e6a719d88754a9f0fd471861324e2ed6e5a02b2e8f0` |
| `color-dataset_reproduce_520_gitclone/data_image/analysis_plant_dilution_response_raw.pdf` | `dcc3e459cf6cf4b5ae7aaa69e8984fb9fa102807ce397b32f3428c58e5ccb421` |
| `color-dataset_reproduce_520_gitclone/data_image/analysis_representative_reflectance_evidence.pdf` | `0adfe29170f2c13ea0100ab2ec67443c1352ac2b805cb64685947b532aba16a6` |
| `color-dataset_reproduce_520_gitclone/data_image/appendix_representative_formulation_cases.pdf` | `55015baf630be435c3c6986e743d9c68213a821480cf97c7e441c6e318e2a48a` |
| `color-dataset_reproduce_520_gitclone/data_image/cspnet_grouped_validation_error_analysis.pdf` | `c423f0998e9d6fe00d56812e45b19b1a00e95b2e8436ce2d9f201124a802dd46` |
| `color-dataset_reproduce_520_gitclone/data_image/dataset_class_spectral_stability_separation_overview.pdf` | `e216f7a041bbf8e7bf453f0813aa4423f2a3ae56d27183a6db524c6fd77ca841` |
| `color-dataset_reproduce_520_gitclone/data_image/dataset_lab_coverage_spacing_connectivity.pdf` | `55b43d39781ad3c57b16ff3b78cb95b9e50ec503af89a6401528902ff8e59df7` |
| `color-dataset_reproduce_520_gitclone/data_image/dataset_mixture_atlas_overview.pdf` | `d95054a0ccbfa4e3ad569f3464c6999e3da6162ca5cfea134f8a6bd46ac604b3` |
| `color-dataset_reproduce_520_gitclone/data_image/findings_generated_pair_delta_e_distribution.pdf` | `688b1b04b596a867fc9619f2e7965deaf00a03b4a703cb8909cb933035ea1610` |
| `color-dataset_reproduce_520_gitclone/data_image/findings_srgb_hue_chroma_distribution.pdf` | `117ec42e5169c04bbe5d13cf4320dd754390670e3df9bb23cf17706cde4bfbc3` |
| `color-dataset_reproduce_520_gitclone/data_image/method_silk_substrate_consistency.pdf` | `6435b5ca81078934b3845eabedc75d228472baedbd1920bc10debee2adbfe802` |
| `color-dataset_reproduce_520_gitclone/data_image/workflow.pdf` | `9fd8b72aee49e38fe5d2b62a06c71cd4926c6436b1992584aebd0c58c21fbf12` |
| `color-dataset_reproduce_520_gitclone/data_image/workflow.png` | `70f7fd6c5f5f09e7d296bd562a1a2d7c1022e680d7cfd5d06f661fde616b98ee` |

## 增量代码与独立验证

原有9个函数的完整源码文本逐一比较完全一致（包括main）；原有顶层导入、常量、配色和RNG初始化的AST也完全一致。只新增独立统计函数及入口分支。

入口隔离验证：无参数只调用原main；--hue-chroma-only只调用新分析。默认绘图流程未实际运行。

两个CSV已用Python math.hypot/atan2、整数分箱和statistics inclusive分位数逐字段独立核对通过；各12行、N之和各896，计数、比例及小样本标记一致。

外部前后保护检查：104张既有PDF/PNG/SVG及输入/布局文件共117个文件的SHA-256均未变化。Git diff --check通过；结果目录仅含两个CSV和本Markdown报告。
