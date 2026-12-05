# 第四部分修订版：20项Yeo8常模连接偏离的全样本ANOVA、ANCOVA与临床关联

## 目的与数据

本版在先前 `Ridge_Yeo8_OLD_20features_clinical_ANCOVA_associations.py` 的基础上，仅扩展**三组连接指标比较**，增加全样本一元ANOVA及其同样本敏感性分析。既有ANCOVA、临床关联、Old交互模型及其变量定义、FDR校正均保持不变，已做实际数据逐表数值核对。

从第三部分目录 `03_S2_networks_selected_for_direction.csv` 自动导入5种子点 × 2网络 × 正/负Z偏离，共20项指标；不按本阶段组间或临床结果进一步选择特征。

每项指标为来源种子点与对应Yeo目标网络中的FC-Z正偏离幅度 `mean(max(Z,0))` 或负偏离幅度 `mean(max(-Z,0))`；**不是原始FC正相关/负相关**。

## 一、三种组间比较

| 分析 | 模型/变量 | 样本范围 | 主要P值 | 其他检验 |
|---|---|---|---|---|
| **ANOVA fullsample** | `FC偏离 ~ 诊断组` | 全部432人（CN/SCD/MCI均144） | 经典一元ANOVA F | Welch异方差F、HC3稳健F |
| **ANOVA completecase** | `FC偏离 ~ 诊断组` | 年龄/性别/教育完整的341人（CN100、SCD140、MCI101） | 经典一元ANOVA F | Welch异方差F、HC3稳健F |
| **ANCOVA** | `FC偏离 ~ 诊断组 + 年龄 + 性别 + 教育` | 同样341人 | HC3稳健F | log1p偏离幅度敏感性 |

上述三种模型**分别对20项总体组间检验做BH-FDR**。ANOVA输出未经调整的三组均值；ANCOVA输出协变量调整的三组均值。每种分析均给出每项指标的三组差值（SCD–CN、MCI–CN、MCI–SCD）、HC3稳健95%置信区间，60个配对比较跨指标整体BH-FDR，并额外给出每个指标内3对Holm校正。

- 经典一元ANOVA的主要F检验基于组内等方差；同时提供Welch（不等方差）和HC3（异方差稳健）作为预先固定的敏感性检验。**不要根据哪个P值更小再选择检验方法。**
- 341人同样本ANOVA是关键：432人ANOVA vs 341人同样本ANOVA主要反映纳入样本的差异；341人同样本ANOVA的**HC3** vs 341人ANCOVA的**HC3**更有助于观察协变量调整的影响。
- ANOVA的经典η²和ANCOVA的经典偏η²可作为描述性效应大小，但并非相同参数，也不是HC3稳健效应量，不能直接理解为一个增减量。

## 二、其他模块（未改变）

- **180项临床关联**：20项偏离 × MOCA、CMMS、TASKB、Old、5项血浆对数指标；主模型 `临床结局 ~ FC偏离 + 年龄 + 性别 + 教育 + 诊断组`，标准化β、HC3稳健P和95%CI，全180项统一BH-FDR。S1无诊断调整和log1p偏离敏感性保持。
- **20项Old×诊断交互**：`Old ~ FC偏离 * 组别 + 年龄 + 性别 + 教育`，HC3稳健检验、BH-FDR(20)。
- **特征相关矩阵、原始组均值图和临床关联热图**：保留原有图；新增`05_20features_group_means_ANOVA_FULLSAMPLE.png`展示432人ANOVA原始均值；原有`05_20features_group_means_DESCRIPTIVE.png`仍为341人完整协变量样本的原始均值。

## 三、新增及重点输出文件

| 文件 | 含义 |
|---|---|
| `00_outcome_sample_sizes.csv` | 所有分析样本量与三组计数（含ANOVA两种样本和ANCOVA） |
| `01_ANOVA_fullsample_20_group_FDR.csv` | **432人ANOVA**：经典、Welch、HC3 F/P和各自BH-FDR，经典η² |
| `01_ANOVA_fullsample_group_means.csv` | 432人组均值、HC3 95%CI |
| `01_ANOVA_fullsample_pairwise_HC3_60.csv` | 432人60个未调整组差、HC3区间及FDR |
| `01_ANOVA_completecase_20_group_FDR.csv` | **341人未调整ANOVA**：经典、Welch、HC3 |
| `01_ANOVA_completecase_group_means.csv` | 341人原始组均值 |
| `01_ANOVA_completecase_pairwise_HC3_60.csv` | 341人未调整组差及校正 |
| `01_ANCOVA_20_group_HC3_FDR.csv` | **341人ANCOVA**：协变量调整，HC3稳健组别F和20项FDR |
| `01_ANCOVA_adjusted_group_means.csv` | 协变量调整组均值及HC3 95%CI |
| `01_ANCOVA_pairwise_HC3_60.csv` | ANCOVA调整后的60项组差及校正 |
| `01_ANOVA_vs_ANCOVA_20_comparison.csv` | **同一行比较三种分析**的全部20项结果，含每组纳入人数及未调整均值 |
| `02_clinical_associations_S2_HC3_FDR180.csv` | 原有180项主要临床关联，不变 |
| `03_OLD_diagnosis_interactions_HC3_FDR20.csv` | 原有20项诊断交互，不变 |
| `05_20features_group_means_ANOVA_FULLSAMPLE.png` | 新增全样本三组原始均值概览 |

原有`01_ANCOVA_log1p_HC3_sensitivity.csv`、临床关联的两套敏感性、绘图等均保留。

## 四、如何解释两种分析

- ANOVA：未调整的三组均值差，最大限度使用432名被试；若三组年龄、教育等不平衡，差异可能包含这些因素。
- ANCOVA：在341人中估计控制年龄、性别、教育后的诊断组效应；因纳入样本减少且缺失不等比例，可能有样本选择影响。
- 不应仅因为ANOVA或ANCOVA哪个P值更显著就选其作为论文主分析。根据明确的研究问题、潜在混杂因素、缺失机制和效应稳健性选择更合理。
- 这20个候选指标来自同一批被试针对Old的预测后选择；第四部分的全部P值仍是**探索性/选择后分析**，不能称独立验证。
- 432人全样本ANOVA的组别计数**各144**；341人完整人口学样本为**CN100、SCD140、MCI101**。血液指标调整关联的可用样本仅约103–107人，程序逐项报告。

## 五、Ubuntu运行

所有可复制命令见独立文件：`Ubuntu_run_Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA.txt`。

```bash
cd /path/to/study3
python3 -u Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA_associations.py \
  --stage3-output /path/to/study3/Ridge_Yeo8_OLD_majority_seed_network_ablation_outputs \
  2>&1 | tee Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA.log
```

默认输出文件夹 `Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA_outputs`，不覆盖旧版ANCOVA结果。
