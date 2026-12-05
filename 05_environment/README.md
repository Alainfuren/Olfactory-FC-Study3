# Ubuntu environment and reproducibility

## 安全的受控数据位置
脚本默认在包含 `Z.csv`、`FC_seed12_BNA246_Z.csv` 和 `subregion_func_network_Yeo_updated.csv` 的研究服务器目录下运行。**数据文件仅在该服务器存在，不应推送到GitHub。**

## 常见运行示例

```bash
cd /data/mxf
python3 -u Ridge_Yeo8_ALL3_M0M1_PERM1000.py 2>&1 | tee Ridge_Yeo8_PERM1000.log
```

```bash
cd /data/mxf
python3 -u Ridge_Old_followup.py --data-dir /data/mxf 2>&1 | tee Ridge_Old_followup.log
```

注意：第二个脚本存有历史评分15（正确值5），**仅用于了解历史运行，不应用作修正后正式分析**。执行前请阅读脚本头部和研究日志，避免在已有输出目录混用不同版本。历史输出的可重复性依赖匹配的输入文件哈希和先前的受试者折外预测文件。

## 基础依赖
Python >=3.9、numpy、pandas、scikit-learn；根据分析阶段可有不同依赖。安装时锁定`pip freeze`及OS/BLAS版本。不要将绝对路径、用户名、密钥或私有数据提交。
