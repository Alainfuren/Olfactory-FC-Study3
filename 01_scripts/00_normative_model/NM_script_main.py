# ============================================================
# Imports
# ============================================================

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.impute import KNNImputer
from scipy.interpolate import make_interp_spline

import pcntoolkit as pcn
import traceback


# ============================================================
# 工具函数（全部保留）
# ============================================================

def calculate_percentage_change(x1, x2):
    if abs(x2) < 1e-10:
        return 0.0
    return ((x1 - x2) / abs(x2)) * 100


def confidence_interval(s2, x, z):
    if len(s2) == 0:
        return np.zeros((len(x), 1))

    CI = np.zeros((len(x), s2.shape[1]))
    for i, xdot in enumerate(x):
        idx = np.where(x == xdot)[0]
        if len(idx) > 0:
            S2 = s2[idx]
            S_hat = np.mean(S2, axis=0)
            n = S2.shape[0]
            CI[i, :] = z * np.sqrt(S_hat / n)
    return CI


def screen_and_align_features(norm, scd, mci, roi_list, missing_threshold=0.2):
    all_features = pd.concat([norm, scd, mci], axis=0)
    missing_ratios = all_features[roi_list].isnull().mean()

    selected_rois = missing_ratios[missing_ratios <= missing_threshold].index.tolist()

    print(f"ROI: {len(roi_list)} → {len(selected_rois)} (missing ≤ {missing_threshold})")

    return (
        norm[selected_rois].copy(),
        scd[selected_rois].copy(),
        mci[selected_rois].copy(),
        selected_rois
    )


def stratified_imputation(features, demographics, roi_list, n_neighbors=5):
    idx = features.index.intersection(demographics.index)
    features = features.loc[idx]
    demographics = demographics.loc[idx]

    demographics = demographics.copy()
    demographics['age_group'] = pd.cut(
        demographics['age'],
        bins=np.arange(20, 90, 10)
    )

    features_imp = features.copy()

    for (sex, age_group), gidx in demographics.groupby(['sex', 'age_group']).groups.items():
        if len(gidx) > n_neighbors:
            block = features.loc[gidx]
            if block.isnull().any().any():
                imputer = KNNImputer(n_neighbors=min(n_neighbors, len(gidx)-1))
                features_imp.loc[gidx] = imputer.fit_transform(block)

    if features_imp.isnull().any().any():
        imputer = KNNImputer(n_neighbors=min(n_neighbors, len(features_imp)-1))
        features_imp[:] = imputer.fit_transform(features_imp)

    return features_imp


def merge_features_demographics(features, demographics):
    idx = features.index.intersection(demographics.index)
    if len(idx) == 0:
        return None
    return pd.concat([demographics.loc[idx], features.loc[idx]], axis=1)


def prepare_patient_data(demo, feat, group, rois):
    idx = demo.index.intersection(feat.index)
    feat = feat.loc[idx, rois]
    demo = demo.loc[idx, ['sex', 'age']]

    if feat.isnull().any().any():
        imputer = KNNImputer(n_neighbors=min(5, len(feat)-1))
        feat[:] = imputer.fit_transform(feat)

    demo.to_csv(f'covariate_{group}.txt', sep=' ', index=False, header=False)
    feat.to_csv(f'features_{group}.txt', sep=' ', index=False, header=False)

    return True


def summarize_results(group, rois):
    zfile = f'z_{group}.txt'
    if not os.path.exists(zfile):
        print(f"{zfile} not found")
        return

    z = pd.read_csv(zfile, sep=' ', header=None)
    print(f"{group.upper()} |Z|>2: {(np.abs(z)>2).mean().mean()*100:.2f}%")


# ============================================================
# step0 工作路径
# ============================================================

work_dir = os.environ["STUDY3_NORMATIVE_WORK_DIR"]
os.chdir(work_dir)


# ============================================================
# step1 读取数据
# ============================================================

norm_demo = pd.read_csv('data/nc_demographics.csv', index_col=0)
norm_feat = pd.read_csv('data/nc_features.csv', index_col=0)

nc_demo = pd.read_csv('data/nc2_demographics.csv', index_col=0)
nc_feat = pd.read_csv('data/nc2_features.csv', index_col=0)

scd_demo = pd.read_csv('data/scd_demographics.csv', index_col=0)
scd_feat = pd.read_csv('data/scd_features.csv', index_col=0)

mci_demo = pd.read_csv('data/mci_demographics.csv', index_col=0)
mci_feat = pd.read_csv('data/mci_features.csv', index_col=0)

with open('roi_list.txt') as f:
    roi_list = [l.strip().split()[-1] for l in f if l.strip()]


# ============================================================
# step2 ROI 筛选 + 对齐
# ============================================================

norm_feat, scd_feat, mci_feat, selected_rois = screen_and_align_features(
    norm_feat, scd_feat, mci_feat, roi_list
)

nc_feat, scd_feat, mci_feat, selected_rois = screen_and_align_features(
    nc_feat, scd_feat, mci_feat, roi_list
)

with open('roi_list_filtered.txt', 'w') as f:
    for r in selected_rois:
        f.write(r + '\n')


# ============================================================
# step3 分层插补
# ============================================================

norm_feat = stratified_imputation(norm_feat, norm_demo, selected_rois)
nc_feat = stratified_imputation(nc_feat, nc_demo, selected_rois)
scd_feat = stratified_imputation(scd_feat, scd_demo, selected_rois)
mci_feat = stratified_imputation(mci_feat, mci_demo, selected_rois)

norm_feat.to_csv('nc_features_imputed.csv')
nc_feat.to_csv('nc2_features_imputed.csv')
scd_feat.to_csv('scd_features_imputed.csv')
mci_feat.to_csv('mci_features_imputed.csv')

print('插补后的特征已保存：')
print('  nc_features_imputed.csv')
print('  nc2_features_imputed.csv')
print('  scd_features_imputed.csv')
print('  mci_features_imputed.csv')
# ============================================================
# step4 NC 训练集准备
# ============================================================

norm_all = merge_features_demographics(norm_feat, norm_demo)

norm_all[['sex', 'age']].to_csv(
    'covariate_normsample.txt', sep=' ', index=False, header=False
)
norm_all[selected_rois].to_csv(
    'features_normsample.txt', sep=' ', index=False, header=False
)


# ============================================================
# step5 估计规范模型
# ============================================================

pcn.normative.estimate(
    covfile='covariate_normsample.txt',
    respfile='features_normsample.txt',
    alg='blr',
    cvfolds=10,
    savemodel=True,
    outputsuffix='_10fold'
)


# ============================================================
# step6 前向模型
# ============================================================

forward_cov = pd.DataFrame({
    'sex': [0]*7 + [1]*7,
    'age': [20,30,40,50,60,70,80]*2
})

forward_cov.to_csv(
    'covariate_forwardmodel.txt', sep=' ', index=False, header=False
)

pcn.normative.estimate(
    covfile='covariate_normsample.txt',
    respfile='features_normsample.txt',
    testcov='covariate_forwardmodel.txt',
    alg='blr',
    outputsuffix='_forward'
)


# ============================================================
# step7 应用到患者
# ============================================================
prepare_patient_data(nc_demo, nc_feat, 'nc', selected_rois)
prepare_patient_data(scd_demo, scd_feat, 'scd', selected_rois)
prepare_patient_data(mci_demo, mci_feat, 'mci', selected_rois)

pcn.normative.estimate(
    covfile='covariate_normsample.txt',
    respfile='features_normsample.txt',
    testcov='covariate_nc.txt',
    testresp='features_nc.txt',
    alg='blr',
    outputsuffix='_nc'
)

pcn.normative.estimate(
    covfile='covariate_normsample.txt',
    respfile='features_normsample.txt',
    testcov='covariate_scd.txt',
    testresp='features_scd.txt',
    alg='blr',
    outputsuffix='_scd'
)

pcn.normative.estimate(
    covfile='covariate_normsample.txt',
    respfile='features_normsample.txt',
    testcov='covariate_mci.txt',
    testresp='features_mci.txt',
    alg='blr',
    outputsuffix='_mci'
)


# ============================================================
# step8 结果快速检查
# ============================================================
summarize_results('nc', selected_rois)
summarize_results('scd', selected_rois)
summarize_results('mci', selected_rois)




# 遍历文件夹中的所有txt文件
for filename in os.listdir(work_dir):
    if filename.endswith(".txt"):
        # 读取txt文件
        with open(os.path.join(work_dir, filename), 'r') as file:
            data = file.read().replace(' ', ',')
        # 保存为csv文件
        with open(os.path.join(work_dir, os.path.splitext(filename)[0] + ".csv"), 'w') as file:
            file.write(data)
