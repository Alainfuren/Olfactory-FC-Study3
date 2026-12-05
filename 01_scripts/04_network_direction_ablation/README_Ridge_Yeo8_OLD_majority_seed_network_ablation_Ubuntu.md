# 第三部分：OLD · 主要 S2 下“正向重要性＋超过半数重复”种子点筛选 → 网络消融 → 正负偏离消融

## 一、相对于旧脚本的唯一选择规则变化

原脚本曾只取前三个，随后改为 S2 消融重要性中位数为正的全部种子点；本版以第二部分 `03_seed_importance_ranked.csv` 为唯一种子点筛选依据，同时要求：

1. `setting == S2`，`importance_DeltaR2_median > 0`；
2. `importance_DeltaR2_positive_count > n_repeats / 2`，正式 20 次重复时必须 **至少 11/20** 次删除后 R² 下降；
3. 不额外要求 MAE 为正，不限定 top-k；按 S2 中位数重要性排序。

在你当前的第二部分真实结果中，自动入选 **Pri_r (19/20)、IN_l (18/20)、HP_l (20/20)、AM_r (16/20)、AM_l (15/20)**。`Pri_l` 虽有正向中位数，但仅 10/20 次改善，不入选。所有 12 种子点均保存审计表，既有分数也有被排除理由。

**科学解释：**“超过一半重复”是便于解释的**探索性一致性规则**，并不是文献认可的显著性阈值，不构成二项检验 P 值。相同受试者在不同重复 CV 中高度相关；本次分层数据驱动选择也不是独立验证。

## 二、其他分析保持不变

- 数据：CN＋SCD＋MCI，Old 完整病例 n=341；Yeo8 12来源种子 × 8网络 × 正/负常模偏离 =192维；M0/完整模型及每个消融模型仍为训练折内标准化 + 协变量不惩罚、影像 Ridge 惩罚。
- 一级网络消融：5 个种子 × 8 个网络 = 40种消融，每次删除该种子→某 Yeo 网络的正/负两列（192→190维）。比较同折外样本的完整模型 R² 与消融模型 R²。S2 是主要分析；S0/S1 可作敏感性分析。
- 二级方向消融：**保留此前的网络筛选规则不变**：每个种子在 S2 下按一级 ΔR² 中位数排序，要求网络 ΔR² 中位数>0、20次中正向比例至少 0.60、MAE中位数正向；最多取前2网络，分别删除正偏离或负偏离1列（192→191维）。没有合格网络则不强行选。
- 20次重复、五折外层诊断分层交叉验证、五折内层调 Ridge alpha，默认25个候选 alpha。每个消融模型独立调参；相同外层划分和被试，配对比较 R²、MAE。
- 对于 S0/S1，使用 S2 固定的入选种子点与入选网络，不重新筛选。
- 2000次固定 OOF 受试者 bootstrap 和重复 CV 分位数**仅作描述性敏感性分析**，不作为正式种子点/网络/方向 P 值。
- **必须提供第二部分完整结果文件夹**：脚本会核对输入文件 SHA256、第二部分的交叉验证参数，并在正式运行时逐名被试逐次核对完整模型的 OOF 预测是否与第二部分一致。

## 三、所需文件

默认全部放在 `/path/to/study3/`：

```text
/path/to/study3/
  Ridge_Yeo8_OLD_majority_seed_network_ablation.py
  Z.csv
  FC_seed12_BNA246_Z.csv
  subregion_func_network_Yeo_updated.csv
  Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs/
    00_run_metadata.json
    03_seed_importance_ranked.csv
    tasks/S2__OOF_wide.csv
    tasks/S1__OOF_wide.csv   # 运行 S1 时需要
    tasks/S0__OOF_wide.csv   # 运行 S0 时需要
```

如果原始文件或第二部分输出目录在别处，使用 `--input66`、`--input2952`、`--network-map`、`--stage2-output` 传入绝对路径。**请勿把 `.rar` 文件直接作为 `--stage2-output`，而应先解压。**

## 四、Ubuntu 命令

自检（不分析数据）：

```bash
cd /path/to/study3
python3 Ridge_Yeo8_OLD_majority_seed_network_ablation.py --self-test
```

**建议运行全部三套协变量**（S2为主要分析，S0/S1为敏感性分析）：

```bash
cd /path/to/study3
python3 -u Ridge_Yeo8_OLD_majority_seed_network_ablation.py \
  --stage2-output /path/to/study3/Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs \
  --settings S0 S1 S2 \
  2>&1 | tee Ridge_Yeo8_OLD_majority_network.log
```

只运行 S2：

```bash
python3 -u Ridge_Yeo8_OLD_majority_seed_network_ablation.py \
  --stage2-output /path/to/study3/Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs
```

中断后续跑（需保留**首次运行时完全相同**的 `--settings` 和其他参数）：

```bash
python3 -u Ridge_Yeo8_OLD_majority_seed_network_ablation.py \
  --stage2-output /path/to/study3/Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs \
  --settings S0 S1 S2 --resume \
  2>&1 | tee -a Ridge_Yeo8_OLD_majority_network.log
```

长时间后台运行：

```bash
nohup python3 -u Ridge_Yeo8_OLD_majority_seed_network_ablation.py \
  --stage2-output /path/to/study3/Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs \
  --settings S0 S1 S2 \
  > Ridge_Yeo8_OLD_majority_network.log 2>&1 &
tail -f Ridge_Yeo8_OLD_majority_network.log
```

输出目录默认：`/path/to/study3/Ridge_Yeo8_OLD_majority_seed_network_ablation_outputs`。如果之前尝试运行过不同版本，保留独立输出目录，避免数据混用。

## 五、主要结果文件

| 文件 | 用途 |
| --- | --- |
| `00_stage2_S2_all12_selection_audit.csv` | 12种子点完整入选审计；本次重点核查 |
| `00_stage2_FULL_reproduction_audit.csv` | 与第二部分完整模型 OOF 的严格一致性 |
| `02_level1_network_importance_ranked.csv` | 入选5种子点 × 8网络的整体消融排名 |
| `03_S2_all_seed_networks_selection_audit.csv` | 各种子点全部网络进入正/负方向分析的资格信息 |
| `03_S2_networks_selected_for_direction.csv` | 真正进入第二层分析的种子点—网络 |
| `04_level2_direction_importance_ranked.csv` | 正偏离与负偏离的重要性 |
| `03_network_rank_consistency.csv` | 重复 CV 的网络排名稳定性 |
| `05_alpha_stability_summary.csv` | Ridge alpha 调参稳定性 |
| `06_L1_fixed_OOF_bootstrap_DESCRIPTIVE.csv` | 描述性受试者 bootstrap，不是正式推断 |
| `07_L1_S2_*_networks.png` | 每个入选种子点的8网络图 |
| `07_L2_S2_*_direction.png` | 每个种子点的已选网络正/负方向图 |

## 六、测试范围与注意

- 已通过 Python 语法检查和 `--self-test`（40个网络2列掩码、方向1列掩码、FWL Ridge精确性）。
- 已基于真实第二部分排序文件确认只入选 Pri_r、IN_l、HP_l、AM_r、AM_l。
- 已用真实输入执行**1次重复、2折、缩减 alpha 网格**的小规模端到端测试及 `--resume`，只验证流程是否可执行，**该测试的预测结果不能作为正式研究结果**。
- 本版尚未执行完整的20次×5折主分析；正式结果请在 Ubuntu 运行后查看上述文件。
- 以 S2 结果选入 5 种子点，再以当前 Old 数据选网络和方向，是逐层数据驱动的探索性分析；不应报告为独立验证或单网络显著效应。
