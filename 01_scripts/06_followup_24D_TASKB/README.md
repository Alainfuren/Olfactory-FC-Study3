# V6 — Historical-score follow-up (not corrected)
原始脚本源自 Ridge_Old_followup.py，原SHA256 b1790dc5ae8e838c365d243424c6a5584d1e420155b7bcdc0781afad8d4e829a。为避免暴露单个受试者标识，仓库版将 SPECIAL_ID_HASH 由硬编码改为读取安全本地环境变量 STUDY3_HISTORICAL_SCORE_ID_HASH；其余逻辑保留。原始脚本留在本地。
Old使用历史15（正确为5）；该脚本重用历史预测，不适用于正确得分重跑。对应结果位于02_results/06_followup_24D_TASKB/。详见run_info.json和READ_ME.txt。
