#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study part 4: all 20 stage-3 direction-ablation FC-Z features.

Inputs: Z.csv, FC_seed12_BNA246_Z.csv, subregion_func_network_Yeo_updated.csv,
        and stage 3 output/03_S2_networks_selected_for_direction.csv.

Main analyses:
  A0. 20 one-way ANOVAs on ALL FC-Z/group available participants (no covariates),
      conventional F, Welch heteroskedastic F and HC3 robust F; separate
      BH-FDR(20); 60 HC3 pairwise comparisons and group mean descriptions.
  A1. Identical one-way ANOVAs in ANCOVA complete-case subjects only, to
      distinguish sample-selection differences from covariate adjustment.
  A2. 20 group ANCOVAs (CN/SCD/MCI + age/sex/education), HC3 robust joint F,
      BH-FDR(20), partial eta-squared (classical, descriptive), contrasts with
      BH-FDR(60). Side-by-side 20-feature comparison of A0/A1/A2.
  B. 20 x 9 = 180 clinical associations adjusted age/sex/education/diagnosis,
     HC3 robust standardised betas, CIs, global BH-FDR(180). Outcomes:
     MOCA, CMMS, TASKB, Old and five existing log plasma biomarkers.
  C. Exploratory Old x diagnosis interactions, HC3, BH-FDR(20).
  D. Sensitivity: without diagnosis and log1p feature transform.

ALL results are exploratory/post-selection: selection used Old in the same
participants, so clinical P values are not independent validation of screening.
Positive/negative denotes magnitude of positive/negative *normative Z deviation*,
NOT positive/negative Pearson functional connectivity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as ss
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

SEEDS = tuple(f'{reg}_{s}' for reg in ('AM','EC','HP','IN','OFC','Pri') for s in ('l','r'))
PAT = re.compile(r'^(AM|EC|HP|IN|OFC|Pir|Pri)_([lr])-(\d+)$', re.I)
OUTCOMES = [
    ('MOCA', 'cognition'), ('CMMS', 'cognition'),
    ('TASKB', 'olfaction'), ('Old', 'olfaction'),
    ('ln_pTau181V2', 'plasma'), ('ln_pTau217', 'plasma'),
    ('ln_GFAP', 'plasma'), ('ln_NfL', 'plasma'),
    ('ln_Abeta42_40', 'plasma'),
]
NETWORK_NAMES = {1:'Visual',2:'Somatomotor',3:'Dorsal Attention',
                 4:'Ventral Attention',5:'Limbic',6:'Frontoparietal',
                 7:'Default',8:'Subcortical'}


def save_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        df.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def get_ids(path):
    t = pd.read_csv(path, encoding='utf-8-sig', low_memory=False).dropna(how='all')
    t.columns = t.columns.str.strip()
    if 'participant_id' not in t:
        raise ValueError(f'{path} needs participant_id')
    t['participant_id'] = t['participant_id'].astype('string').str.strip()
    if t.participant_id.isna().any() or t.participant_id.eq('').any() or t.participant_id.duplicated().any():
        raise ValueError(f'Invalid/duplicate participant ID in {path}')
    return t


def canonical_seed(r, s):
    r = r.lower().replace('pir','pri')
    return {'am':'AM','ec':'EC','hp':'HP','in':'IN','ofc':'OFC','pri':'Pri'}[r]+'_'+s.lower()


def load_all_features(args):
    z = get_ids(args.input66)
    needed = ['group','age','gender','edu'] + [n for n,_ in OUTCOMES]
    missing = sorted(set(needed)-set(z.columns))
    if missing:
        raise ValueError('Missing clinical fields in Z.csv: '+', '.join(missing))
    for c in needed:
        z[c] = pd.to_numeric(z[c], errors='coerce')
    if not z.group.isin([1,2,3]).all():
        raise ValueError('Group must be 1=CN, 2=SCD, 3=MCI')
    if not z.gender.dropna().isin([1,2]).all():
        raise ValueError('Gender must be coded 1/2')
    b = get_ids(args.input2952)
    ids = z.participant_id.astype(str).tolist()
    if len(b)!=len(z) or set(b.participant_id.astype(str))!=set(ids):
        raise ValueError('Subject IDs in Z.csv and fullbrain FC-Z input do not match')
    b = b.set_index('participant_id').loc[ids]
    if 'group' in b and not np.array_equal(pd.to_numeric(b.group).to_numpy(float), z.group.to_numpy(float)):
        raise ValueError('Group mismatch across inputs')
    edges = {}
    for col in b.columns:
        m = PAT.fullmatch(str(col))
        if m:
            k = (canonical_seed(m.group(1),m.group(2)),int(m.group(3)))
            if k in edges or not 1<=k[1]<=246:
                raise ValueError('Invalid/duplicate FC edge: '+str(col))
            edges[k] = col
    if len(edges)!=2952:
        raise ValueError(f'Expected 2952 edges; found {len(edges)}')
    ordered = [edges[s,i] for s in SEEDS for i in range(1,247)]
    raw = b[ordered].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    if not np.isfinite(raw).all():
        raise ValueError('Fullbrain input contains missing or nonfinite FC-Z')
    a = pd.read_csv(args.network_map, encoding='utf-8-sig')
    a.columns = a.columns.str.strip()
    if not {'Label','Yeo_7network'}.issubset(a):
        raise ValueError('Yeo map must have Label and Yeo_7network')
    a = a[['Label','Yeo_7network']].copy()
    for col in a:
        a[col] = pd.to_numeric(a[col],errors='raise')
        if a[col].isna().any() or not np.array_equal(a[col], a[col].astype(int)):
            raise ValueError('Noninteger/missing atlas mapping '+col)
        a[col] = a[col].astype(int)
    if len(a)!=246 or a.Label.duplicated().any() or set(a.Label)!=set(range(1,247)):
        raise ValueError('Atlas ROI labels must be unique 1..246')
    net = a.set_index('Label').loc[list(range(1,247)),'Yeo_7network'].to_numpy(int)
    if set(net)!=set(range(1,9)):
        raise ValueError('Expected 8 network identifiers (1..8)')
    arr = raw.reshape((len(z),12,246))
    dat = {}
    fmap = []
    for si, seed in enumerate(SEEDS):
        for ni in range(1,9):
            v = arr[:,si,net==ni]
            for direction, f in [('positive',np.maximum(v,0).mean(axis=1)),
                                 ('negative',np.maximum(-v,0).mean(axis=1))]:
                key = f'{seed}|N{ni:02d}|{direction}'
                dat[key] = f
                fmap.append({'feature':key,'seed':seed,'network':ni,
                             'network_name':NETWORK_NAMES[ni],'direction':direction,
                             'n_target_ROI':v.shape[1], 'zero_fraction':float(np.mean(f==0))})
    x = pd.DataFrame(dat)
    return z,x,pd.DataFrame(fmap)


def load_selection(args, feature_map, inputs):
    stage3 = args.stage3_output
    selection_path = stage3/'03_S2_networks_selected_for_direction.csv'
    meta_path = stage3/'00_run_metadata.json'
    prior_feature_path = stage3/'00_Yeo8_192_feature_mapping.csv'
    for path in (selection_path,meta_path,prior_feature_path):
        if not path.is_file():
            raise FileNotFoundError(f'Stage 3 full output missing: {path}')
    old = json.loads(meta_path.read_text(encoding='utf-8'))
    for inp in inputs:
        prior = old.get('hashes',{}).get(inp.name)
        if prior is None:
            raise ValueError(f'Stage 3 metadata has no SHA256 for {inp.name}')
        if sha256(inp)!=prior:
            raise ValueError(f'Stage 3 input hash differs for {inp.name}; use exactly the same original CSV inputs')
    prev = pd.read_csv(prior_feature_path,encoding='utf-8-sig')
    if len(prev)!=192 or set(prev.feature)!=set(feature_map.feature):
        raise ValueError('Stage 3 Yeo8 definitions do not match derived 192 features')
    for _,row in prev.iterrows():
        curr = feature_map.loc[feature_map.feature==row['feature']].iloc[0]
        if int(row['Yeo8_network'])!=int(curr.network) or str(row.direction)!=curr.direction:
            raise ValueError('Stage 3 Yeo8 mapping mismatch')
    selected = pd.read_csv(selection_path, encoding='utf-8-sig')
    needed={'setting','seed','network','selected_for_direction'}
    if not needed.issubset(selected):
        raise ValueError(f'Stage 3 network selection CSV missing {needed-set(selected)}')
    selected=selected.loc[(selected.setting=='S2') & selected.selected_for_direction.eq(True)].copy()
    selected['network']=pd.to_numeric(selected.network,errors='raise').astype(int)
    if selected.duplicated(['seed','network']).any():
        raise ValueError('Duplicate selected seed-network pairs')
    if len(selected)*2!=20:
        raise ValueError(f'Expected 10 stage-3 selected seed-network pairs -> 20 signed features, got {len(selected)} pairs')
    if len(set(selected.seed))!=5:
        raise ValueError('Expected exactly five stage-3 selected source seeds')
    if not set(selected.network).issubset(set(range(1,9))):
        raise ValueError('Invalid Yeo network number')
    selections=[]
    for _,row in selected.iterrows():
        for sign in ('positive','negative'):
            name=f'{row.seed}|N{int(row.network):02d}|{sign}'
            if name not in set(feature_map.feature):
                raise ValueError('Selected direction feature missing from reconstructed Yeo8: '+name)
            selections.append({'feature':name, 'seed':row.seed,
                               'network':int(row.network),
                               'network_name':NETWORK_NAMES[int(row.network)],
                               'direction':sign,
                               'stage3_S2_network_ablation_DeltaR2_median':float(row.importance_DeltaR2_median),
                               'stage3_S2_network_ablation_positive_repeats':int(row.importance_DeltaR2_positive_count)})
    selection=pd.DataFrame(selections)
    if len(selection)!=20 or selection.feature.duplicated().any():
        raise AssertionError('Selected feature count not exactly 20')
    return selection, {'stage3_selection_hash':sha256(selection_path), 'stage3_metadata_hash':sha256(meta_path)}


def design(df, include_group=True):
    # Covariates centered to make adjusted means interpretable at sample averages.
    age=df.age.to_numpy(float); edu=df.edu.to_numpy(float)
    g=df.group.to_numpy(int); gen=df.gender.to_numpy(int)
    mat=pd.DataFrame({'const':np.ones(len(df)),'age_c':age-age.mean(),
                      'gender_2':(gen==2).astype(float), 'edu_c':edu-edu.mean()})
    if include_group:
        mat['G_SCD']=(g==2).astype(float)
        mat['G_MCI']=(g==3).astype(float)
    return mat


def valid_cases(df, outcome=None, feature=None):
    cols=['group','age','gender','edu']
    if outcome is not None:cols.append(outcome)
    if feature is not None:cols.append(feature)
    sub=df.dropna(subset=cols).copy()
    return sub


def sufficient(df, min_total=35, min_group=5):
    if len(df)<min_total:
        return False, f'n={len(df)}<{min_total}'
    counts=df.group.value_counts()
    if any(int(counts.get(g,0))<min_group for g in (1,2,3)):
        return False, 'too few complete cases in one diagnosis group'
    return True,''


def scalar(x):
    return float(np.asarray(x).reshape(-1)[0])


def robust_fit(y, d):
    return sm.OLS(np.asarray(y,float),d).fit(cov_type='HC3',use_t=True)


def bh(pvals):
    p=np.asarray(pvals,float)
    q=np.full(len(p),np.nan)
    ok=np.isfinite(p)
    if np.any(ok):q[ok]=multipletests(p[ok],method='fdr_bh')[1]
    return q


def group_only_design(df):
    """One-way ANOVA design with intercept and two diagnosis-group dummies."""
    g=df.group.to_numpy(int)
    return pd.DataFrame({'const':np.ones(len(df)),
                         'G_SCD':(g==2).astype(float),
                         'G_MCI':(g==3).astype(float)})


def one_way_anova(df, feature, sample_label='full432'):
    """Conventional one-way ANOVA plus heteroskedasticity-robust checks.

    No demographic controls whatsoever. 'matched_ancova' uses the same 341
    individuals as the adjusted ANCOVA, but still no demographic controls.
    The conventional F test is the primary unadjusted-ANOVA P value; HC3 and
    Welch are sensitivity checks, not alternatives selected by P-value size.
    """
    ok,why=sufficient(df,min_total=35,min_group=5)
    if not ok:raise ValueError(f'ANOVA {feature}/{sample_label}: {why}')
    counts={}
    groups=[]
    values=df[feature].to_numpy(float)
    for g,lab in ((1,'CN'),(2,'SCD'),(3,'MCI')):
        v=df.loc[df.group==g,feature].to_numpy(float)
        if len(v)<2 or not np.isfinite(v).all():raise ValueError(f'ANOVA {feature}: invalid {lab}')
        counts[f'n_{lab}']=len(v)
        counts[f'mean_{lab}']=float(v.mean())
        counts[f'SD_{lab}']=float(v.std(ddof=1))
        counts[f'median_{lab}']=float(np.median(v))
        groups.append(v)
    x=group_only_design(df)
    fit_ols=sm.OLS(values,x).fit()
    fit_hc3=robust_fit(values,x)
    f_classical=fit_ols.f_test('G_SCD=0, G_MCI=0')
    f_robust=fit_hc3.f_test('G_SCD=0, G_MCI=0')
    # Unweighted usual one-way ANOVA and Welch ANOVA (unequal variances).
    # Welch is more appropriate for sensitivity when variances differ.
    welch=anova_oneway(groups,use_var='unequal',welch_correction=True)
    ordinary=anova_oneway(groups,use_var='equal')
    if not np.isclose(scalar(f_classical.fvalue),float(ordinary.statistic),atol=1e-9,rtol=1e-8):
        raise AssertionError('One-way ANOVA OLS-vs-direct F discrepancy')
    within=float(np.sum(np.square(fit_ols.resid)))
    between=float(np.sum(np.square(values-values.mean()))-within)
    eta2=max(0,between)/(between+within) if between+within>0 else np.nan
    row={'feature':feature,'sample':sample_label,'n':len(df),**counts,
         'F_classical':scalar(f_classical.fvalue),'df_num_classical':2,
         'df_denom_classical':float(f_classical.df_denom),
         'p_group_classical':scalar(f_classical.pvalue),
         'F_HC3':scalar(f_robust.fvalue),'df_num_HC3':2,
         'df_denom_HC3':float(f_robust.df_denom),
         'p_group_HC3':scalar(f_robust.pvalue),
         'F_Welch':float(welch.statistic),'df_num_Welch':float(welch.df_num),
         'df_denom_Welch':float(welch.df_denom),'p_group_Welch':float(welch.pvalue),
         'eta2_classical':float(eta2),
         'feature_zero_fraction':float(np.mean(values==0)),
         'feature_skewness':float(ss.skew(values)),
         'residual_SD':float(np.std(fit_ols.resid,ddof=1))}
    group_means=[]
    for g,lab in ((1,'CN'),(2,'SCD'),(3,'MCI')):
        vec=np.array([1.,float(g==2),float(g==3)])
        t=fit_hc3.t_test(vec)
        ci=np.asarray(t.conf_int()).reshape(1,2)[0]
        group_means.append({'feature':feature,'sample':sample_label,'group':lab,
                            'mean':scalar(t.effect),'CI95_low_HC3':float(ci[0]),
                            'CI95_high_HC3':float(ci[1]),'n':counts[f'n_{lab}']})
    pair=[]
    for label,vec in [('SCD-CN',np.array([0.,1.,0.])),
                      ('MCI-CN',np.array([0.,0.,1.])),
                      ('MCI-SCD',np.array([0.,-1.,1.]))]:
        t=fit_hc3.t_test(vec)
        ci=np.asarray(t.conf_int()).reshape(1,2)[0]
        pair.append({'feature':feature,'sample':sample_label,'pair':label,
                     'n':len(df),'mean_difference_unadjusted':scalar(t.effect),
                     'CI95_low_HC3':float(ci[0]),'CI95_high_HC3':float(ci[1]),
                     't_HC3':scalar(t.tvalue),'p_HC3':scalar(t.pvalue)})
    return row,group_means,pair


def add_anova_q(omnibus, pairs):
    a=pd.DataFrame(omnibus)
    a['q_BH_20_classical']=bh(a.p_group_classical)
    a['q_BH_20_Welch']=bh(a.p_group_Welch)
    a['q_BH_20_HC3']=bh(a.p_group_HC3)
    p=pd.DataFrame(pairs)
    p['q_BH_all_60_pairs']=bh(p.p_HC3)
    p['q_Holm_within_feature_3pairs']=np.nan
    for f,inds in p.groupby('feature').groups.items():
        ix=list(inds)
        p.loc[ix,'q_Holm_within_feature_3pairs']=multipletests(p.loc[ix,'p_HC3'],method='holm')[1]
    p['omnibus_q_BH_20_classical']=p.feature.map(a.set_index('feature').q_BH_20_classical)
    return a,p


def compare_group_analyses(all_a,match_a,adjusted_a):
    """The three tests address differing estimands; do not select by P values."""
    a=all_a.set_index('feature')
    m=match_a.set_index('feature')
    c=adjusted_a.set_index('feature')
    if not a.index.equals(m.index) or not a.index.equals(c.index):
        raise ValueError('Feature order differs across ANOVA and ANCOVA')
    records=[]
    for feat in a.index:
        ra,rm,rc=a.loc[feat],m.loc[feat],c.loc[feat]
        row={'feature':feat,'n_ANOVA_all':int(ra.n),
             'n_ANOVA_matched':int(rm.n),'n_ANCOVA':int(rc.n),
             'delta_n_due_to_covariate_missing':int(ra.n-rm.n)}
        for prefix,r in [('ANOVA_all',ra),('ANOVA_matched',rm)]:
            for col in ('F_classical','p_group_classical','q_BH_20_classical',
                        'F_Welch','p_group_Welch','q_BH_20_Welch',
                        'F_HC3','p_group_HC3','q_BH_20_HC3','eta2_classical'):
                row[f'{prefix}__{col}']=float(r[col])
        for col in ('F_HC3','p_group_HC3','q_BH_20_groups',
                    'partial_eta2_classical_descriptive'):
            row[f'ANCOVA__{col}']=float(rc[col])
        for lab in ('CN','SCD','MCI'):
            row[f'n_all_{lab}']=int(ra[f'n_{lab}'])
            row[f'n_matched_{lab}']=int(rm[f'n_{lab}'])
            row[f'raw_mean_all_{lab}']=float(ra[f'mean_{lab}'])
            row[f'raw_mean_matched_{lab}']=float(rm[f'mean_{lab}'])
        records.append(row)
    return pd.DataFrame(records)


def ancova(df, feature, transform='raw'):
    rows={'feature':feature,'transform':transform,'n':len(df)}
    for g,label in ((1,'CN'),(2,'SCD'),(3,'MCI')):
        vals=df.loc[df.group==g,feature].to_numpy(float)
        rows[f'n_{label}']=len(vals)
        rows[f'mean_{label}']=float(np.mean(vals))
        rows[f'SD_{label}']=float(np.std(vals,ddof=1))
        rows[f'median_{label}']=float(np.median(vals))
    x=df[feature].to_numpy(float)
    if transform=='log1p':
        if np.any(x<0):raise ValueError('Log1p requires nonnegative deviations')
        y=np.log1p(x)
    else:y=x
    c=design(df,True)
    fit=robust_fit(y,c)
    joint=fit.f_test('G_SCD=0, G_MCI=0')
    reduced=sm.OLS(y,c.drop(columns=['G_SCD','G_MCI'])).fit()
    ss_effect=max(0.,float(np.sum(reduced.resid**2)-np.sum(fit.resid**2)))
    ss_error=float(np.sum(fit.resid**2))
    rows.update({'F_HC3':scalar(joint.fvalue),'df_num':2,'df_denom':float(joint.df_denom),
                 'p_group_HC3':scalar(joint.pvalue),
                 'partial_eta2_classical_descriptive':ss_effect/(ss_effect+ss_error) if (ss_effect+ss_error)>0 else np.nan,
                 'residual_SD':float(np.std(fit.resid,ddof=1)),
                 'feature_zero_fraction':float(np.mean(x==0)),
                 'feature_skewness':float(ss.skew(x)),
                 'outcome_variance':float(np.var(x))})
    # Estimated group means at mean age and education, with gender distribution
    # standardized to the pooled sample's proportion of code 2.
    sex2=(df.gender==2).mean()
    adjusted=[]
    for g,name in ((1,'CN'),(2,'SCD'),(3,'MCI')):
        row={'const':1,'age_c':0,'gender_2':sex2,'edu_c':0,
             'G_SCD':int(g==2),'G_MCI':int(g==3)}
        vec=np.asarray([row[col] for col in c.columns])
        tested=fit.t_test(vec)
        ci=np.asarray(tested.conf_int()).reshape(1,2)[0]
        adjusted.append({'feature':feature,'transform':transform,'group':name,
                         'adjusted_mean':scalar(tested.effect),
                         'CI95_low':float(ci[0]),'CI95_high':float(ci[1]),'n':len(df)})
    pairs=[]
    for label,signs in [('SCD-CN',{'G_SCD':1}),('MCI-CN',{'G_MCI':1}),
                        ('MCI-SCD',{'G_MCI':1,'G_SCD':-1})]:
        contrast=np.array([signs.get(col,0) for col in c.columns],float)
        t=fit.t_test(contrast)
        ci=np.asarray(t.conf_int()).reshape(1,2)[0]
        pairs.append({'feature':feature,'transform':transform,'pair':label,'n':len(df),
                      'adjusted_mean_difference':scalar(t.effect),
                      'CI95_low_HC3':float(ci[0]),'CI95_high_HC3':float(ci[1]),
                      't_HC3':scalar(t.tvalue),'p_HC3':scalar(t.pvalue)})
    return rows,adjusted,pairs


def regression(df,feature,outcome,domain,include_group=True,log1p_x=False):
    setting='S2' if include_group else 'S1'
    suffix='log1p' if log1p_x else 'raw'
    row={'feature':feature,'outcome':outcome,'domain':domain,'setting':setting,
         'feature_transform':suffix,'n':len(df),
         **{f'n_{name}':int((df.group==g).sum()) for g,name in ((1,'CN'),(2,'SCD'),(3,'MCI'))}}
    if len(df)<35 or df[outcome].std(ddof=1)<=0 or df[feature].std(ddof=1)<=0:
        row['skip_reason']='insufficient sample or zero variance'
        row['p_HC3']=np.nan
        return row
    y=df[outcome].to_numpy(float)
    x=df[feature].to_numpy(float)
    if log1p_x:
        if np.any(x<0):raise ValueError('Feature has negative values; cannot log1p')
        x=np.log1p(x)
    d=design(df,include_group)
    d['X_standardized']=(x-x.mean())/x.std(ddof=1)
    y_sd=y.std(ddof=1)
    yz=(y-y.mean())/y_sd
    fitted=robust_fit(yz,d)
    t=fitted.t_test(np.array([int(c=='X_standardized') for c in d.columns],float))
    ci=np.asarray(t.conf_int()).reshape(1,2)[0]
    # HC3 inference is on standardized beta. Convert to raw outcome units per
    # original FC-Z metric as well for practical interpretation (raw X only).
    beta=scalar(t.effect)
    rawbeta=beta*y_sd/x.std(ddof=1)
    without=sm.OLS(yz,d.drop(columns='X_standardized')).fit()
    ssred=float(np.sum(without.resid**2));ssfull=float(np.sum(fitted.resid**2))
    rpartial=max(0.,ssred-ssfull)/ssred if ssred>0 else np.nan
    # Residualized rank association is a descriptive, monotonic sensitivity check.
    rr_x=ss.rankdata(x,method='average'); rr_y=ss.rankdata(y,method='average')
    cov=d.drop(columns='X_standardized').to_numpy(float)
    rx=rr_x-cov@np.linalg.lstsq(cov,rr_x,rcond=None)[0]
    ry=rr_y-cov@np.linalg.lstsq(cov,rr_y,rcond=None)[0]
    rank_partial=float(np.corrcoef(rx,ry)[0,1]) if np.std(rx)>0 and np.std(ry)>0 else np.nan
    row.update({'beta_standardized':beta,'CI95_low_standardized_HC3':float(ci[0]),
                'CI95_high_standardized_HC3':float(ci[1]),
                'beta_raw_units_per_X_unit':float(rawbeta),
                't_HC3':scalar(t.tvalue),'p_HC3':scalar(t.pvalue),
                'partial_R2_descriptive':float(rpartial),
                'adjusted_R2_full':float(fitted.rsquared_adj),
                'residualized_rank_correlation_descriptive':rank_partial,
                'skip_reason':''})
    return row


def interaction_old(df,feature):
    y=df.Old.to_numpy(float)
    x=df[feature].to_numpy(float)
    xx=(x-x.mean())/x.std(ddof=1)
    c=design(df,True)
    c['X_standardized']=xx
    c['X_G_SCD']=xx*c.G_SCD.to_numpy(float)
    c['X_G_MCI']=xx*c.G_MCI.to_numpy(float)
    fit=robust_fit(y,c)
    joint=fit.f_test('X_G_SCD=0, X_G_MCI=0')
    row={'feature':feature,'n':len(df),'n_CN':int((df.group==1).sum()),
         'n_SCD':int((df.group==2).sum()),'n_MCI':int((df.group==3).sum()),
         'F_interaction_HC3':scalar(joint.fvalue), 'df_num':2,
         'df_denom':float(joint.df_denom),'p_interaction_HC3':scalar(joint.pvalue)}
    # Per-group slopes are exploratory standardized-X (raw Old units).
    for g,lab in [(1,'CN'),(2,'SCD'),(3,'MCI')]:
        ctr={ 'X_standardized':1 }
        if g==2:ctr['X_G_SCD']=1
        if g==3:ctr['X_G_MCI']=1
        vec=np.array([ctr.get(k,0) for k in c.columns],float)
        t=fit.t_test(vec)
        ci=np.asarray(t.conf_int()).reshape(1,2)[0]
        row[f'beta_{lab}']=scalar(t.effect)
        row[f'CI95_low_{lab}']=float(ci[0])
        row[f'CI95_high_{lab}']=float(ci[1])
    return row


def make_plots(anc, assoc, sel, out, anova_full=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Overview: all 20 features, group-mean descriptive estimates (raw units).
    a=anc.set_index('feature')
    fig,axes=plt.subplots(4,5,figsize=(17,11))
    for ax,(_,meta) in zip(axes.flat,sel.iterrows()):
        row=a.loc[meta.feature]
        vals=[row[f'mean_{g}'] for g in ('CN','SCD','MCI')]
        ax.bar(['CN','SCD','MCI'],vals)
        ax.set_title(f'{meta.seed} / N{meta.network:02d} / {meta.direction}',fontsize=10)
        ax.tick_params(labelsize=8)
        ax.set_ylim(bottom=0)
    fig.suptitle('Selected FC-Z deviation magnitudes: unadjusted group means (not inferential)',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(out/'05_20features_group_means_DESCRIPTIVE.png',dpi=175)
    plt.close(fig)
    # Additional raw group means from the unadjusted FULL-SAMPLE one-way ANOVA.
    if anova_full is not None:
        aa=anova_full.set_index('feature')
        fig,axes=plt.subplots(4,5,figsize=(17,11))
        for ax,(_,meta) in zip(axes.flat,sel.iterrows()):
            row=aa.loc[meta.feature]
            vals=[row[f'mean_{g}'] for g in ('CN','SCD','MCI')]
            ax.bar(['CN','SCD','MCI'],vals)
            ax.set_title(f'{meta.seed} / N{meta.network:02d} / {meta.direction}',fontsize=10)
            ax.tick_params(labelsize=8)
            ax.set_ylim(bottom=0)
        fig.suptitle('Full sample ANOVA: raw group means, n=432 (not inferential)',fontsize=13)
        fig.tight_layout(rect=(0,0,1,.96))
        fig.savefig(out/'05_20features_group_means_ANOVA_FULLSAMPLE.png',dpi=175)
        plt.close(fig)
    # Standardized beta and global FDR across 180 analyses (main S2 only).
    names=[o for o,_ in OUTCOMES]
    table=assoc.pivot(index='feature',columns='outcome',values='beta_standardized').reindex(
        index=sel.feature.tolist(),columns=names)
    q=assoc.pivot(index='feature',columns='outcome',values='q_BH_global_180').reindex(
        index=sel.feature.tolist(),columns=names)
    x=table.to_numpy(float)
    vmax=max(.1,float(np.nanmax(np.abs(x))))
    fig,ax=plt.subplots(figsize=(14,10))
    im=ax.imshow(x,aspect='auto',interpolation='nearest',cmap='coolwarm',vmin=-vmax,vmax=vmax)
    ax.set_yticks(np.arange(len(table)),table.index.tolist(),fontsize=8)
    ax.set_xticks(np.arange(len(table.columns)),table.columns.tolist(),rotation=35,ha='right',fontsize=10)
    for i in range(len(table)):
        for j in range(len(table.columns)):
            if np.isfinite(q.iat[i,j]) and q.iat[i,j]<.05:
                ax.text(j,i,'*',ha='center',va='center',color='black',fontsize=13,fontweight='bold')
    ax.set_title('HC3-adjusted standardized associations (S2); * global BH-FDR q<0.05')
    fig.colorbar(im,ax=ax,label='Standardized beta',shrink=.8)
    fig.tight_layout()
    fig.savefig(out/'05_20x9_S2_standardized_beta_heatmap.png',dpi=175)
    plt.close(fig)


def verify_and_write(args, z, x, sel, fmap, audit):
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise ValueError('Output directory already contains files. Use --overwrite or new --output path.')
    output.mkdir(parents=True,exist_ok=True)
    inputs=[args.input66,args.input2952,args.network_map]
    hashes={p.name:sha256(p) for p in inputs}
    hashes.update(audit)
    hashes['script']=sha256(Path(__file__).resolve())
    n_by_group={name:int((z.group==k).sum()) for k,name in [(1,'CN'),(2,'SCD'),(3,'MCI')]}
    metadata={'inputs_hashes':hashes,'selection_rule':
        'ALL 20 signed features (=positive+negative for all 10 S2 network pairs selected in stage 3)',
        'selected_features':sel.feature.tolist(),'n_all_subjects':len(z),'n_all_by_group':n_by_group,
        'n_ancova_complete':len(valid_cases(z)),
        'n_full_sample_ANOVA':int(z.group.isin([1,2,3]).sum()),
        'primary_group_ANOVA':'One-way FC metric ~ diagnosis (CN/SCD/MCI), ALL available FC-Z participants, NO covariates; classical F and BH-FDR(20); Welch and HC3 sensitivity',
        'same_sample_ANOVA_sensitivity':'One-way FC metric ~ diagnosis on ANCOVA age/sex/education complete-case subjects, NO covariates; separates sample-size changes from adjustment',
        'outcomes':[n for n,_ in OUTCOMES],
        'main_group_ANCOVA':'FC metric ~ diagnosis + age + sex + education; HC3 robust F and pairwise contrasts; FDR(20 group tests), FDR(60 pairwise)',
        'main_association':'outcome ~ FC metric + age + sex + education + diagnosis; robust HC3 standardized beta; FDR(180)',
        'secondary_interactions':'Old ~ FC metric * diagnosis + age + sex + education; HC3; FDR(20)',
        'sensitivity':'S1 no diagnosis for association; log1p transformed deviation',
        'important_cautions':[
            'Same-sample outcome-informed discovery: statistical P values are exploratory/post-selection, not independent validation.',
            'One-way ANOVA uses all 432 FC-Z subjects; ANCOVA uses complete age/sex/education subjects (341 in current data). An additional ANOVA on those same 341 people enables a sample-matched comparison.',
            'ANOVA classical F is sensitive to unequal variances; Welch and HC3 are reported as sensitivity checks.',
            'Do not decide which analysis is primary based on which produces smaller P values.',
            'Blood biomarkers have far fewer complete cases; always inspect subgroup N.',
            'Positive and negative FC-Z features are nonnegative magnitudes; not FC correlation signs.',
            'Ablation importance is different from adjusted association beta direction.',
            'Conventional partial eta-squared does not inherit HC3 heteroskedastic robustness.',
        ]}
    (output/'00_run_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(sel,output/'00_selected_20_direction_features.csv')
    save_csv(fmap,output/'00_all_192_feature_definitions.csv')
    return output


def execute(args):
    inputs=[args.input66,args.input2952,args.network_map]
    for p in inputs:
        if not p.is_file():raise FileNotFoundError(p)
    z,x,fmap=load_all_features(args)
    sel,audit=load_selection(args,fmap,inputs)
    data=pd.concat([z[['participant_id','group','age','gender','edu',*[n for n,_ in OUTCOMES]]].reset_index(drop=True),
                    x[sel.feature.tolist()].reset_index(drop=True)],axis=1)
    out=verify_and_write(args,z,x,sel,fmap,audit)
    save_csv(data,out/'00_20features_and_clinical_input_aligned.csv')
    # ANOVA includes all FC-Z participants; matched ANOVA and ANCOVA require demographics.
    sizes=[]
    for outcome,domain in [('ANOVA_all','imaging'),('ANOVA_matched','imaging'),('ANCOVA','imaging')]+OUTCOMES:
        d=(data.dropna(subset=['group']) if outcome=='ANOVA_all'
           else valid_cases(data,None if outcome in ('ANCOVA','ANOVA_matched') else outcome))
        sizes.append({'analysis':outcome,'domain':domain,'n':len(d),
                      **{f'n_{lab}':int((d.group==g).sum()) for g,lab in ((1,'CN'),(2,'SCD'),(3,'MCI'))}})
    save_csv(pd.DataFrame(sizes),out/'00_outcome_sample_sizes.csv')
    print('[INPUT] 20 features, 10 stage-3 seed-network pairs; all group FC-Z n=',len(z),flush=True)
    print('[SAMPLES]',pd.DataFrame(sizes)[['analysis','n','n_CN','n_SCD','n_MCI']].to_string(index=False),flush=True)
    # Group comparisons: full-sample one-way ANOVA, then the same ANOVA
    # restricted to ANCOVA complete cases. Both are unadjusted and independent
    # of cognition or plasma availability.
    all_group=data.dropna(subset=['group']).copy()
    cc=valid_cases(data)
    group_specs=[('fullsample',all_group),('completecase',cc)]
    ano_results={}
    for label,sub in group_specs:
        ok,why=sufficient(sub)
        if not ok:raise ValueError(f'Insufficient {label} group cases: {why}')
        am=[];gm=[];ap=[]
        for feat in sel.feature:
            row,means,contrasts=one_way_anova(sub,feat,label)
            am.append(row);gm.extend(means);ap.extend(contrasts)
        tab,pairs_anova=add_anova_q(am,ap)
        tag='fullsample' if label=='fullsample' else 'completecase'
        save_csv(tab,out/f'01_ANOVA_{tag}_20_group_FDR.csv')
        save_csv(pd.DataFrame(gm),out/f'01_ANOVA_{tag}_group_means.csv')
        save_csv(pairs_anova,out/f'01_ANOVA_{tag}_pairwise_HC3_60.csv')
        ano_results[tag]=tab
        print(f'[ANOVA {label}] {len(sub)} subjects; 20 omnibus, 60 HC3 pairwise; '              f'classical q<0.05 = {int((tab.q_BH_20_classical<.05).sum())}',flush=True)
    ok,reason=sufficient(cc)
    if not ok:raise ValueError('Insufficient complete demographic cases for ANCOVA: '+reason)
    omnibus=[];adjusted=[];pairs=[];omni_log=[]
    for feat in sel.feature:
        main,means,contrasts=ancova(cc,feat,'raw')
        omnibus.append(main);adjusted.extend(means);pairs.extend(contrasts)
        sens,_,_=ancova(cc,feat,'log1p')
        omni_log.append(sens)
    a=pd.DataFrame(omnibus)
    a['q_BH_20_groups']=bh(a.p_group_HC3)
    save_csv(a,out/'01_ANCOVA_20_group_HC3_FDR.csv')
    adj=pd.DataFrame(adjusted)
    save_csv(adj,out/'01_ANCOVA_adjusted_group_means.csv')
    pair=pd.DataFrame(pairs)
    pair['q_BH_all_60_pairs']=bh(pair.p_HC3)
    pair['q_Holm_within_feature_3pairs']=np.nan
    for f,ind in pair.groupby('feature').groups.items():
        idx=np.asarray(list(ind),dtype=int)
        pair.loc[idx,'q_Holm_within_feature_3pairs']=multipletests(pair.loc[idx,'p_HC3'],method='holm')[1]
    pair['omnibus_q_BH_20']=pair.feature.map(a.set_index('feature').q_BH_20_groups)
    save_csv(pair,out/'01_ANCOVA_pairwise_HC3_60.csv')
    al=pd.DataFrame(omni_log)
    al['q_BH_20_groups_log1p']=bh(al.p_group_HC3)
    save_csv(al,out/'01_ANCOVA_log1p_HC3_sensitivity.csv')
    comp=compare_group_analyses(ano_results['fullsample'],ano_results['completecase'],a)
    save_csv(comp,out/'01_ANOVA_vs_ANCOVA_20_comparison.csv')
    print('[ANCOVA] 20 omnibus + 60 HC3 pairwise; comparison file saved',flush=True)
    primary=[];sens_s1=[];sens_log=[]
    for outcome,domain in OUTCOMES:
        d=valid_cases(data,outcome=outcome)
        allowed,why=sufficient(d)
        if not allowed:
            raise ValueError('Not enough group samples for '+outcome+': '+why)
        for feat in sel.feature:
            primary.append(regression(d,feat,outcome,domain,include_group=True,log1p_x=False))
            sens_s1.append(regression(d,feat,outcome,domain,include_group=False,log1p_x=False))
            sens_log.append(regression(d,feat,outcome,domain,include_group=True,log1p_x=True))
        print(f'[ASSOCIATION] {outcome:15s} n={len(d)} done',flush=True)
    main=pd.DataFrame(primary)
    main['q_BH_global_180']=bh(main.p_HC3)
    main['q_BH_within_domain']=np.nan
    main['q_BH_within_outcome']=np.nan
    for domain,inds in main.groupby('domain').groups.items():
        main.loc[list(inds),'q_BH_within_domain']=bh(main.loc[list(inds),'p_HC3'])
    for outcome,inds in main.groupby('outcome').groups.items():
        main.loc[list(inds),'q_BH_within_outcome']=bh(main.loc[list(inds),'p_HC3'])
    save_csv(main,out/'02_clinical_associations_S2_HC3_FDR180.csv')
    for name,rows in [('02_clinical_associations_S1_sensitivity.csv',sens_s1),
                      ('02_clinical_associations_S2_log1p_feature_sensitivity.csv',sens_log)]:
        df=pd.DataFrame(rows)
        df['q_BH_global_180']=bh(df.p_HC3)
        save_csv(df,out/name)
    # Sign sensitivity is *descriptive*, not multiple testing adjustment.
    s1=pd.DataFrame(sens_s1).set_index(['feature','outcome'])
    slog=pd.DataFrame(sens_log).set_index(['feature','outcome'])
    consistency=main[['feature','outcome','domain','beta_standardized','p_HC3','q_BH_global_180']].copy()
    consistency['beta_S1']= [s1.loc[(r.feature,r.outcome),'beta_standardized'] for r in consistency.itertuples()]
    consistency['beta_log1p_S2']= [slog.loc[(r.feature,r.outcome),'beta_standardized'] for r in consistency.itertuples()]
    consistency['sign_consistent_S1']=(np.sign(consistency.beta_standardized)==np.sign(consistency.beta_S1))
    consistency['sign_consistent_log1p']=(np.sign(consistency.beta_standardized)==np.sign(consistency.beta_log1p_S2))
    save_csv(consistency,out/'02_association_sensitivity_consistency.csv')
    old=valid_cases(data,'Old')
    inter=[]
    for feat in sel.feature:
        inter.append(interaction_old(old,feat))
    inter=pd.DataFrame(inter)
    inter['q_BH_20_interactions']=bh(inter.p_interaction_HC3)
    save_csv(inter,out/'03_OLD_diagnosis_interactions_HC3_FDR20.csv')
    # Exploratory Pearson correlation of signed FC-Z magnitudes, descriptive only.
    correlation=data[sel.feature.tolist()].corr(method='pearson')
    save_csv(correlation.reset_index(names='feature'),out/'04_selected_feature_Pearson_correlation_matrix.csv')
    make_plots(a,main,sel,out,anova_full=ano_results['fullsample'])
    # Summary of primary discoveries with family-wise status and selection warning.
    summary={'n_selected':len(sel),'n_network_pairs':len(sel)//2,'n_ANOVA_all':len(ano_results['fullsample']),'n_ANOVA_matched':len(ano_results['completecase']),
             'n_ancova':len(a),'n_ANOVA_fullsample_subjects':len(all_group),
             'n_ANOVA_completecase_subjects':len(cc),'n_ANCOVA_subjects':len(cc),
             'n_ANOVA_classical_BH_q_lt_05':int((ano_results['fullsample'].q_BH_20_classical<.05).sum()),
             'n_ANOVA_matched_classical_BH_q_lt_05':int((ano_results['completecase'].q_BH_20_classical<.05).sum()),
             'n_clinical_associations':len(main),'n_interactions':len(inter),
             'n_ancova_BH_q_lt_05':int((a.q_BH_20_groups<.05).sum()),
             'n_association_global_BH_q_lt_05':int((main.q_BH_global_180<.05).sum()),
             'n_interaction_BH_q_lt_05':int((inter.q_BH_20_interactions<.05).sum()),
             'note':'Even if q<0.05, this is exploratory/post-selection on the same discovery dataset.'}
    (out/'00_run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n[COMPLETE]',out,flush=True)
    print('[SUMMARY]',json.dumps(summary,ensure_ascii=False),flush=True)
    print('Main files: 01_ANOVA_fullsample_20_group_FDR.csv, 01_ANCOVA_20_group_HC3_FDR.csv, 01_ANOVA_vs_ANCOVA_20_comparison.csv',flush=True)


def parse_args():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input66',type=Path,default=root/'Z.csv')
    p.add_argument('--input2952',type=Path,default=root/'FC_seed12_BNA246_Z.csv')
    p.add_argument('--network-map',type=Path,default=root/'subregion_func_network_Yeo_updated.csv')
    p.add_argument('--stage3-output',type=Path,
                   default=root/'Ridge_Yeo8_OLD_majority_seed_network_ablation_outputs')
    p.add_argument('--output',type=Path,
                   default=root/'Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA_outputs')
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--self-test',action='store_true')
    return p.parse_args()


def self_test():
    rng=np.random.default_rng(12)
    n=105
    d=pd.DataFrame({'age':rng.normal(66,7,n),'edu':rng.normal(12,3,n),
                    'gender':rng.choice([1,2],n),'group':np.tile([1,2,3],35),
                    'Old':rng.normal(7,2,n),'X':np.abs(rng.normal(0,1,n))})
    anova_results,gm,ap=one_way_anova(d,'X','test')
    assert anova_results['df_num_classical']==2 and len(gm)==3 and len(ap)==3
    assert np.isclose(anova_results['F_classical'],
                      float(ss.f_oneway(*(d.loc[d.group==g,'X'] for g in (1,2,3))).statistic))
    dmiss=d.copy();dmiss.loc[0:10,'age']=np.nan
    a2,_,_=one_way_anova(dmiss.dropna(subset=['age','edu','gender']),'X','testmatched')
    assert a2['n']==94 and anova_results['n']==105
    fit,adjusted,pairs=ancova(d,'X')
    assert fit['df_num']==2 and len(adjusted)==3 and len(pairs)==3
    x=regression(d,'X','Old','olfaction')
    assert np.isfinite(x['beta_standardized'])
    y=interaction_old(d,'X')
    assert np.isfinite(y['p_interaction_HC3'])
    p=bh([0.003,0.05,0.2])
    assert np.allclose(p,[.009,.075,.2])
    print('PASS: full/matched one-way ANOVA (OLS, Welch, HC3), robust ANCOVA, associations and BH')


if __name__=='__main__':
    args=parse_args()
    if args.self_test:self_test()
    else:execute(args)
