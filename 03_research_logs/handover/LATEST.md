# 研究三跨对话交接入口

下次从本文件和 PROJECT_STATUS.md 开始，随后阅读 checkpoints/2026-12-06_archive_checkpoint.md、research_decisions/2026-12-06_analysis_and_reporting.md、research_decisions/2026-12-06_followup_interpretation_provisional.md 和 ARCHIVE_MANIFEST_20261206.json。README和CHANGELOG记录全局背景、版本。

当前历史结果：V1局部6/66，V2 Yeo192，V3种子，V4网络/方向，V5临床，V6 Global24/TASKB。文件位置按01_scripts和02_results同编号对应。V2运行的精确源码在 historical_source_exact/；原路径仍留存。V0、V6是安全脱敏源码副本，见manifest；原版只在本地。使用V6须在安全本地提供单个受试者哈希，不要提交哈希或个人数据。

论文：04_manuscript/drafts/2026-11-23_Methods_Results_historical.md 为英文初稿文字表格提取，非Word原文件。旧结果尚不能定稿。V6探索性结果使用Old=15；已确认正确值为5，V6不得作为最终证据。

V6当前暂定解释：Global24与Yeo192表现接近，未显示Yeo网络细分带来稳定额外收益；TASKB条件下仍有小幅影像增量线索，但TASKB/Old评分可能存在项目重叠，需先核对行为评分规则。详见followup_interpretation_provisional.md。此为解释备忘录，不代表研究者已批准修改论文主线。

待办：
- 核对Old/TASKB/New逐题评分；若TASKB总分包含Old项目，不把它当独立识别协变量。
- Old由15纠正为5后，重新拟合Old的S2、Yeo192、Global24及行为调整模型和置换；不得复用旧Old OOF。
- 决定是否进行Global24+网络对比项的分解模型；在正确评分后再决定是否更新Stage2–4。
- 核对常模fit/train/scored ID与实际FC-Z生成记录、seed/target ROI overlap、alpha边界和缺失批次。
- 保留全部历史版本和汇总结果；不得上传原始Z.csv、FC矩阵、Excel、逐人OOF、ID或原始影像。

**禁止把历史Old=15的分析与纠正后Old=5的结果混淆。**
