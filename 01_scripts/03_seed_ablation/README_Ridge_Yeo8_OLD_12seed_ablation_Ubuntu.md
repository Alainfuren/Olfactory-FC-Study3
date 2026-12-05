# 第二部分：Yeo8 Ridge / Old / CN＋SCD＋MCI / 12种子点消融

主程序：`Ridge_Yeo8_OLD_12seed_ablation.py`

## 1. 本研究回答什么问题

在第一部分完成的 **Yeo8(192维) → Old（嗅觉记忆）** Ridge 预测模型基础上，检验：排除哪个嗅觉种子点所对应的预测信息，会导致折外预测准确率下降？

本研究仅为 **预测依赖性（predictive reliance）/计算性消融（computational ablation）** 的探索性定位，不能证明神经生物学上的因果作用或唯一关键连接。第一部分主模型对 Old 的1000次置换检验应先单独核实。第二部分根据既有 Old 的趋势开展，不构成独立的前瞻确认。

## 2. 与原 Ridge 脚本完全一致的核心设置

- **人群**：CN/SCD/MCI；Old、年龄、性别、教育均有数据者；现有文件中 **n=341**，其中 CN=100、SCD=140、MCI=101。
- **影像**：`FC_seed12_BNA246_Z.csv` 的2952条常模 FC-Z，使用原始 Yeo8 构造规则，得到 **192** 个特征（12个种子×8个目标网络×正、负偏离）。
- **S2（默认主分析）**：年龄、性别、教育、诊断分组；协变量系数**不做岭惩罚**，影像特征单独做岭惩罚。
- **S1（可选）**：年龄、性别、教育；**S0（可选）**：不调整协变量。
- **验证**：诊断分层的20次重复5折外层交叉验证＋5折内层交叉验证独立选择 alpha（默认25个候选值，10^-2 至 10^10）。每折只用训练集完成标准化、调整模型与 alpha 搜索。
- **所有模型使用完全一致的外层训练/测试折**：M0临床基线、FULL（全部192个影像特征）、12个删去一个种子点的模型。
- **与上一版的校验**：使用现有 Old/S2 数据进行20次重复5折后，FULL的 R²、MAE、临床 M0 等指标均与原脚本逐次**完全一致**（最大数值偏差0）。

### 种子点的删除方式

12个种子点：

`AM_l AM_r EC_l EC_r HP_l HP_r IN_l IN_r OFC_l OFC_r Pri_l Pri_r`

每次删除一个种子点对应的 **16个 Yeo8 汇总特征**（8网络×2方向），留下 **176个特征**。例如删除 `HP_l`，即移除 `HP_l|N01|positive` 到 `HP_l|N08|negative` 所有16列。**这表示删去左海马作为源种子点的全部汇总FC特征**，而不是把所有BNA目标端落在海马的边同时删除。两个概念不能混用。

每次删除后，重新在训练折拟合标准化、协变量与 Ridge，并且重新在内层选择 alpha；**不是**将已训练好的 FULL 模型中的16个系数设成0。

## 3. 种子重要性指标及解释

**主指标：**

`importance_DeltaR2 = R2_FULL − R2_without_seed`

正值表示删除相应种子特征后，预测能力变差；负值表示删除后反而变好，可能代表噪声、冗余或不同拟合复杂度的影响。可在 `03_seed_importance_ranked.csv` 里查看12个种子排名。

**交叉核验：**

`importance_DeltaMAE = MAE_without_seed − MAE_FULL`

正值同样表示删除后预测变差。额外还输出 RMSE 比较、每次CV重复中的重要性值、各诊断组的预测误差变化及相应 alpha 分布。

**稳定性：**

- 20次重复的 ΔR² 中位数、均值、第10/90百分位，和正向出现次数/比例；百分位表示**划分敏感性而非置信区间**。
- 同一组被试、同一折划分的成对比较，避免不同测试集造成的人为差异。
- 完整模型及每个消融模型的最优 alpha 分布、最小/最大 alpha 边界频率。
- CN/SCD/MCI 各组分别计算 MSE 和 MAE 的变化（仅作诊断，不作为另一次单独验证）。
- 默认按诊断组分层，抽样2000次进行基于**同一被试20次折外预测平均值**的描述性 Bootstrap；不重新训练模型，**不是正式置信区间和P值**，也没有声称校正过12次假设检验。

重要性差异可能很小，12个种子的排序受特征冗余影响，不能以最高排名直接认定“唯一核心脑区”。若 FULL 模型本身与 M0 相比没有足够的折外证据，消融只能作为假设生成。

## 4. Ubuntu 使用

把三个输入CSV和脚本放到 `/path/to/study3/`（也可使用自定义位置）。

**先做内部数值检查：**

```bash
cd /path/to/study3
python3 Ridge_Yeo8_OLD_12seed_ablation.py --self-test
```

**正式运行默认主分析 S2：**

```bash
cd /path/to/study3
python3 -u Ridge_Yeo8_OLD_12seed_ablation.py 2>&1 | tee Ridge_Yeo8_OLD_seed_ablation.log
```

**增加 S0、S1 的敏感性分析（同一个新输出文件夹）：**

```bash
python3 -u Ridge_Yeo8_OLD_12seed_ablation.py \
  --settings S0 S1 S2 \
  --output /path/to/study3/Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs \
  2>&1 | tee Ridge_Yeo8_OLD_seed_ablation_ALLsettings.log
```

**中断后续跑**（参数及输入完全一致时）：

```bash
python3 -u Ridge_Yeo8_OLD_12seed_ablation.py --resume 2>&1 | tee -a Ridge_Yeo8_OLD_seed_ablation.log
```

注意：断点续跑的单位是**整个设置（例如S2）**。如果运行中断在某个设置尚未写完，需重新跑该设置；已完成的设置会跳过。

**如果输入CSV不在脚本目录**，可通过 `--input66`、`--input2952` 和 `--network-map` 指定绝对路径：

```bash
python3 Ridge_Yeo8_OLD_12seed_ablation.py \
  --input66 /path/to/study3/Z.csv \
  --input2952 /path/to/study3/FC_seed12_BNA246_Z.csv \
  --network-map /path/to/study3/subregion_func_network_Yeo_updated.csv
```

依赖：Python 3.9+、`numpy`、`pandas`、`scipy`（由 sklearn依赖）、`scikit-learn`、`matplotlib`。Ubuntu里可安装（若已安装则无须重复）：

```bash
python3 -m pip install numpy pandas scipy scikit-learn matplotlib
```

## 5. 输出文件说明

自动输出目录：`Ridge_Yeo8_OLD_12seed_ablation_outputs/`

| 文件 | 内容 |
| --- | --- |
| `00_run_metadata.json` | 配置、输入哈希、运行科学说明 |
| `00_Yeo8_feature_seed_mapping.csv` | 192列特征和12个种子/8网络对应关系 |
| `00_sample_sizes.csv` | Old可分析样本量 |
| `01_full_model_vs_clinical_baseline_per_repeat.csv` | 每次重复中 M0 与 FULL 的预测表现，用于和第一部分对照 |
| `02_seed_ablation_per_repeat.csv` | 每次重复×12个种子的配对ΔR²、ΔMAE、ΔRMSE |
| **`03_seed_importance_ranked.csv`** | **最重要：12个种子消融重要性排名及重复稳定性** |
| `03_full_model_baseline_summary.csv` | 20次重复的主模型表现摘要 |
| `04_alpha_stability_summary.csv` | 完整与消融模型的 alpha 调参稳定性 |
| `05_diagnosis_subgroup_diagnostics.csv` | CN/SCD/MCI 三个组的预测误差诊断 |
| `06_fixed_OOF_bootstrap_descriptive.csv` | 2000次描述性个体Bootstrap，不能做正式显著性结论 |
| `06_participant_mean_OOF_predictions.csv` | 各被试20次折外预测平均值 |
| `07_seed_importance_S2.png` | S2的12种子重要性图（中位数+10/90百分位） |
| `tasks/` | 用于审计、断点续跑的各设置完整原始结果 |

## 6. 重要参考文献

- Kwak et al. (2021), *Distributed functional connectivity predicts neuropsychological test performance among older adults*, Human Brain Mapping. DOI: [10.1002/hbm.25436](https://doi.org/10.1002/hbm.25436)。作者在Ridge预测后用 leave-one-network-out 评估各网络的相对贡献。
- *Connectome-Based Predictive Models of General and Specific Executive Functions* (2025), Human Brain Mapping. DOI: [10.1002/hbm.70358](https://doi.org/10.1002/hbm.70358)。以 CPM 为主、逐网络计算性消融，作为方法思想的补充，不应将其误述为 Ridge 验证。
- Rosenblatt et al. (2024), *Data leakage inflates prediction performance in connectome-based machine learning models*, Nature Communications. DOI: [10.1038/s41467-024-46150-w](https://doi.org/10.1038/s41467-024-46150-w)。训练/测试隔离与特征选择泄漏的重要方法依据。
