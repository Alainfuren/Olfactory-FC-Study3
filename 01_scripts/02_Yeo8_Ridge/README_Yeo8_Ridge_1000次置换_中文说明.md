# Yeo8 × 全三组 × Ridge（M0/M1）× 1000次置换：使用与统计解释

## 这份脚本做什么

文件：`Ridge_Yeo8_ALL3_M0M1_PERM1000.py`，**不依赖旧的 Ridge/K-means/PLS 脚本**。

- 输入：`Z.csv` 中的临床信息及被试 ID，以及 `FC_seed12_BNA246_Z.csv`（12×246全脑规范偏离 Z）和 `subregion_func_network_Yeo_updated.csv`（BNA→Yeo标签）。原始66边不再用于重新分型。
- 人群：CN + SCD + MCI；按照每一结局可用的临床与协变量数据选取被试，并采用诊断分层的交叉验证。当前输入通常对应每个结局341人，具体见 `00_sample_sizes.csv`。
- 四个结局：`MOCA`、`CMMS`、`TASKB`（嗅觉识别）、`Old`（嗅觉记忆）。
- 三个方案：S0 不调整；S1 年龄+性别+教育；S2 年龄+性别+教育+临床诊断组。这是用户新编号：**旧 S2 = 新 S1；旧 S3 = 新 S2**。
- 模型：**M0** = 临床协变量 OLS 基线（S0 仅截距）；**M1** = 相同临床协变量 + Yeo8 的192个正负网络汇总特征（Ridge，只有影像部分受正则化）。**没有 MK、M2、M3，没有任何分型或交互分析**。
- 192维定义：12个嗅觉种子 × 8个网络（第8类为皮质下）× 正/负偏离幅度；每种网络正、负分别计算 `mean(max(Z,0))` 和 `mean(max(-Z,0))`，分母包含该网络全部ROI。

## Windows运行

把上述 `.py` 与以下3份CSV放在同一目录：

1. `Z.csv`
2. `FC_seed12_BNA246_Z.csv`
3. `subregion_func_network_Yeo_updated.csv`

在Windows终端中运行：

```bat
cd /d F:\mxf\odor_NM\study2\02subtype
D:\anaconda3\python.exe Ridge_Yeo8_ALL3_M0M1_PERM1000.py --self-test
D:\anaconda3\python.exe Ridge_Yeo8_ALL3_M0M1_PERM1000.py
```

默认是20次重复外层五折交叉验证、内层五折调Ridge的alpha，**每个结局与S方案1000次置换，共12组**，每次置换使用**固定的5次外层五折重复**（与对应观测统计量完全匹配）。置换每25次存一次检查点；中断后继续运行：

```bat
D:\anaconda3\python.exe Ridge_Yeo8_ALL3_M0M1_PERM1000.py --resume
```

输出路径：`Ridge_Yeo8_ALL3_M0M1_PERM1000_outputs`。脚本自动校验脚本、输入文件SHA-256和配置。修改脚本或源CSV后，必须换一个输出文件夹，不能直接`--resume`沿用旧结果。

如果想**只对 S2 做1000次置换**（S0/S1仍完整做20次重复CV），可以在首次运行时指定：

```bat
D:\anaconda3\python.exe Ridge_Yeo8_ALL3_M0M1_PERM1000.py --perm-settings S2
```

S2是控制诊断组后的最重要检验。S0/S1的自由残差置换依赖跨诊断组残差可交换性，受临床人群混合影响，**它们的置换p只能作探索性结果**。默认提供所有12组置换，是为了完整比较探索结果，而非把它们视为同等强度的确认性检验。

## 统计检验的精确定义

- **预测主分析**：20次重复的诊断分层五折外层CV，5折内层CV调Ridge alpha；Yeo8标准化完全使用训练数据；所有人每次重复恰好有1个OOF预测。`R²`是折外 pooled R²；主增益 `ΔR²=R²(M1)−R²(M0)`。
- **1000次置换**：低维临床基线 M0（最多5个协变量列加截距）的 **Freedman–Lane残差置换**。先用全体被试的 M0 拟合低维条件均值和残差；S2在CN/SCD/MCI各诊断块内打乱残差，S0/S1自由打乱残差；构造`y* = fitted_M0 + permuted_resid`。**每次重新完成外层CV、内层alpha选择和M0/M1的全部拟合**，并与相同固定5次CV随机划分计算的真实 `mean(ΔR²)` 对比。
- 这是在残差可交换性等假设下的**近似条件置换检验**，不能称为无假设精确检验。单侧p值为 `(1 + #null >= observed)/(1000 + 1)`。计算BH-FDR和Holm多重比较校正，既有所有实际置换的比较族，也有S2四个结局的BH结果。
- **不要把置换的`T_obs_mean_DeltaR2`和主表20次重复的`DeltaR2_median`误认为同一统计量**。前者默认5次固定重复取均值，后者20次重复取中位数，二者本来可以略有不同；这样做是为控制1000次重拟合的运算量，且观测值和零分布在相同设计下比较。
- **稳定性**：20次的`ΔR²`中位数、10–90百分位、正向频率；折级alpha分布及极限触顶比例；192特征标准化系数的重复折间方向/幅度一致性；CN/SCD/MCI各诊断组的折外误差改善；对每人20次OOF预测取均值后的分层个体bootstrap（2000次）**仅为固定预测条件下的描述性区间，不能视作重复整个训练流程的正式置信区间**。
- 原始2952维Z值提供后直接用于构建Yeo8，**没有在Ridge交叉验证内重新拟合上游规范模型**。因此它的标准化和置换结果始终是**以现有上游Z为条件**的分析。

## 最值得查看的结果文件

| 文件 | 含义 |
|---|---|
| `02_Ridge_Yeo8_M0_M1_compact_WITH_PERM.csv` | **12行**，四结局×三S，R²和增益、稳定性方向、置换p/q一览 |
| `06_PERMUTATION_1000_inference.csv` | 单侧p、S2四结局BH-FDR、全置换族BH/Holm、空分布概况和检验说明 |
| `02_Ridge_Yeo8_M0_M1_ALL3_summary.csv` | 20重复CV的完整指标汇总 |
| `03_alpha_stability_summary.csv` | 每组100个外层Ridge模型的alpha是否触底/触顶 |
| `04_feature_coefficient_stability.csv` | 192个汇总特征的系数分布/符号一致性：**不是单条边的显著性** |
| `04_diagnosis_heldout_diagnostics.csv` | 三组在同一总体模型下的OOF误差改善；**不是另行分组建模** |
| `05_fixed_OOF_subject_bootstrap_descriptive.csv` | 固定OOF预测的描述性重抽样区间 |
| `00_normative_OOF_audit.json` | **规范Z值来源未验证警告**；不能用下游脚本自证CN Z是折外计算 |
| `permutations/*__perm_distribution.csv` | 每组1000个置换统计量；每25个保存一次，便于断点续跑 |

## 对上传的 NM_script_main.py 的核查：非常重要

你提供的脚本结构为：

- Step 5 使用 `pcn.normative.estimate(... cvfolds=10, savemodel=True, outputsuffix='_10fold')` 评估参考队列的常模；
- Step 7 使用 `pcn.normative.estimate(covfile='covariate_normsample.txt', respfile='features_normsample.txt', testcov='covariate_nc.txt', testresp='features_nc.txt', outputsuffix='_nc')`，**没有设置折外CN预测的排除规则**。这会基于完整613名参考人群拟合并对匹配后的CN计算Z。如果这些CN同时存在于613人的参考集，则这批`z_nc.txt`不属于严格折外Z。

**已追加实际数值核查：** 本次会话中的 `Z_nc.txt` 为144×2952矩阵，和本次 `FC_seed12_BNA246_Z.csv` 中144名CN的2952个Z逐项一致，最大绝对差异约 `4.66e-8`（属于CSV保存精度）。这证实当前文件中的CN数据对应 `Z_nc.txt`，并非直接从10折参考输出中提取。结合上面的Step 7结构和文稿中“144 CN取自613 CN参考集”的描述，**目前有充分理由认为当前CN的全脑Z并非严格OOF**。仍可进一步用参考组和匹配CN的ID文件核实重叠关系及原始运行版本。

可以额外将规范参考和匹配CN的人口学CSV传给新脚本审计ID交集（如果它们的第一列是参与者ID）：

```bat
D:\anaconda3\python.exe Ridge_Yeo8_ALL3_M0M1_PERM1000.py --norm-reference-ids "F:\mxf\odor_NM\NM\brain3mm\613_144_144_144_nc2\data\nc_demographics.csv" --matched-cn-ids "F:\mxf\odor_NM\NM\brain3mm\613_144_144_144_nc2\data\nc2_demographics.csv"
```

这能产生`00_CN_normative_reference_overlap_ids.csv`，核实身份重叠。**但即使这些ID不重叠，仍需确认你现在的2952个Z是否确实由那次运行生成；即使ID重叠，这本身也只证明Step7有训练污染风险，不能从CSV数值逆推出具体生成流程。**

在重新确认或修正CN的上游规范Z来源之前，**新脚本输出的置换p值只可用于内部探索，不能视为经过完整折外规范建模验证的确证性结果**。此外，Old/Yeo8是在多轮模型比较后选出的探索方向；即便本轮p值小，也不能把它当作最初预注册的独立确认。

## 推荐阅读输出的顺序

先看`00_normative_OOF_audit.json`，再看`02_Ridge_Yeo8_M0_M1_compact_WITH_PERM.csv`、`06_PERMUTATION_1000_inference.csv`和`03_alpha_stability_summary.csv`。若Old/S2仍显示较一致的方向，才考虑后续的网络组合穷举与网络贡献解释。
