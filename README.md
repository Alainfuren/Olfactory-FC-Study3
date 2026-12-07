# 研究三：嗅觉功能连接常模偏离与嗅觉记忆预测

**Research 3 — Olfactory functional-connectivity normative deviations and memory prediction**

本仓库是研究三的正式科研代码与聚合结果档案。当前归档范围为五个分析阶段（Stage 01–05），包含实际运行脚本、聚合统计结果、运行元数据、版本记录和跨对话交接信息。

## 研究设计概览

- 初始影像队列：CN、SCD、MCI 各144人，共432人。
- 完整临床分析样本：341人（CN=100、SCD=140、MCI=101）。
- 影像特征：12个嗅觉种子 × 246个Brainnetome靶ROI；Yeo8表示为12 × 8 × 2 = 192维。
- 正/负特征表示相对于常模的正向/负向Z偏离幅度，不代表原始Pearson FC相关的正负号。第8组为皮层下ROI分组。
- 预测分析采用嵌套交叉验证；主要比较在相同外层留出划分下进行。具体参数以每阶段 `00_run_metadata.json` 为准。

## 五阶段归档

| 阶段 | 分析 | 主要内容 |
|---|---|---|
| 01 | Original66 vs 6D | 局部66条连接与6维汇总表示比较 |
| 02 | Yeo8 Ridge | 192维全脑网络特征、临床基线比较及1000次置换 |
| 03 | Seed ablation | 12个嗅觉来源种子的逐一消融 |
| 04 | Network/direction ablation | 种子—靶网络及正负偏离方向的层级消融 |
| 05 | Clinical associations | 基于24个已选定方向特征的疾病阶段趋势、组间ANCOVA、临床偏相关及血浆标志物关联 |

## Stage 05 的解释边界

Stage 05使用12组种子—网络组合的正、负偏离特征，共24项。特征筛选使用了同一队列中的Old结局，因此后续临床关联属于探索性/选择后分析；Old相关结果不能解释为独立验证。血浆标志物的 `ln_` 变量按输入列原样使用。

## 数据保护

仓库仅保存聚合统计、特征定义、脚本和必要运行元数据。受试者ID、逐人OOF预测、临床行级数据、原始Z矩阵、逐人FC矩阵和影像文件不上传，继续保存在受控研究环境。

## 复现与版本控制

- 每阶段脚本SHA-256与运行元数据中的脚本哈希对应；输入文件仅记录SHA-256，不上传原始矩阵。
- 每次代码修改记录版本号、日期和修改内容；确认通过后再提交GitHub。
- 当前归档清单见 `03_research_logs/ARCHIVE_MANIFEST_20261207.json`；项目状态见 `03_research_logs/PROJECT_STATUS.md`；跨对话入口见 `03_research_logs/handover/LATEST.md`。
