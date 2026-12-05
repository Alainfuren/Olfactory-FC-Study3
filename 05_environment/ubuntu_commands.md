# 运行与环境
在受控本地数据目录运行，绝对路径按实际环境替换。以下是命令示例，并非本次已执行。
```bash
cd /path/to/study3
python3 -u /path/to/repo/01_scripts/02_Yeo8_Ridge/historical_source_exact/Ridge_Yeo8_ALL3_M0M1_PERM1000.py
python3 -u /path/to/repo/01_scripts/03_seed_ablation/Ridge_Yeo8_OLD_12seed_ablation.py
python3 -u /path/to/repo/01_scripts/04_network_direction_ablation/Ridge_Yeo8_OLD_majority_seed_network_ablation.py
python3 -u /path/to/repo/01_scripts/05_clinical_association/Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA_associations.py
```
V6历史运行需原始OOF及原始历史输入匹配，参见脚本 --help 和随附 READ_ME.txt。脱敏副本需在安全本地提供 STUDY3_HISTORICAL_SCORE_ID_HASH 环境变量；不要写入仓库。V0同理需要设置 STUDY3_NORMATIVE_WORK_DIR。不要用V6代替纠正数据后的V7。每次运行记录 Python/BLAS/pip freeze、参数和输入SHA。
