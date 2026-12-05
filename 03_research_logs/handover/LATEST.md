# 研究三跨对话交接入口

下次从本文件和 PROJECT_STATUS.md 开始，随后阅读 checkpoints/2026-12-06_archive_checkpoint.md、research_decisions/2026-12-06_analysis_and_reporting.md 和 ARCHIVE_MANIFEST_20261206.json。README和CHANGELOG记录全局背景、版本。

当前历史结果：V1局部6/66，V2 Yeo192，V3种子，V4网络/方向，V5临床，V6 Global24/TASKB。文件位置按01_scripts和02_results同编号对应。V2运行的精确源码在 historical_source_exact/；原路径仍留存。V0、V6是安全脱敏源码副本，见manifest；原版只在本地。使用V6须在安全本地提供单个受试者哈希，不要提交哈希或个人数据。

论文：04_manuscript/drafts/2026-11-23_Methods_Results_historical.md 为英文初稿文字表格提取，非Word原文件。旧结果尚不能定稿。V6探索性结果尚需正确评分复算；不假定Yeo优于Global24。

待办：
- 完整归档尚未保存的非敏感重复级结果和图表，以及原稿可安全保存版本；如不可获得则记录缺口。
- 核对常模fit/train/scored ID（本地）与实际FC-Z生成记录；确认临床教育值、Old计分及评分纠正。
- V7：冻结纠正数据、保留历史版本，统一重新训练Local6/66、Global24、Yeo192及S2±TASKB。先明确检验家族，报告配对结果和局限，再决定是否更新消融及临床分析。
- 保存新代码、聚合结果、参数、哈希、软件版本、运行指令和研究决策。未经执行不得写成已完成。

**禁止把历史Old=15的分析与纠正后Old=5的结果混淆。** 不要自动提交原始Z.csv、FC矩阵、Excel、逐人OOF、ID或原始影像。
