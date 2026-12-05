#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Yeo8(192) × CN/SCD/MCI × Ridge only × M0/M1 × 1000 permutations.

Input next to this script: Z.csv, FC_seed12_BNA246_Z.csv,
subregion_func_network_Yeo_updated.csv.

S0 = intercept; S1 = age+gender+education; S2 = S1+diagnosis (CN/SCD/MCI).
OLD script S2 => this S1; OLD script S3 => this S2.
M0 = unpenalized covariate OLS; M1 = same covariates (unpenalized) +
      192-dimensional Yeo8 positive/negative normative FC-Z network features
      (ridge-penalized, alpha nested-CV selected).

Main analysis: 20 × diagnosis-stratified fivefold outer CV; inner 5fold alpha
selection; every feature transform is refit on training data only.

Permutation: default 1000 Freedman–Lane low-dimensional reduced-model
residual permutations, with a *fresh nested alpha selection and model refit*
for every permuted response, using identical CV splits. S2 permutes within
clinical diagnosis blocks; S0/S1 permute residuals without stage blocks.
The latter require exchangeable residuals across diagnostic groups, a
potentially fragile assumption in this clinical cohort; S2 is primary.
The statistic is the mean OOF ΔR² across --perm-repeats (default=5, first five
pre-specified splits), not the mean/median from 20 main CV repeats.
The Freedman–Lane procedure is approximate with observational nuisance
covariates and cannot repair upstream CN normative-reference leakage.

NO K-means and NO profile interactions anywhere in this script.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import hashlib
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

TARGETS=('MOCA','CMMS','TASKB','Old')
SETTINGS=('S0','S1','S2')
SEEDS=tuple(f'{r}_{side}' for r in ('AM','EC','HP','IN','OFC','Pri') for side in ('l','r'))
PATBIG=re.compile(r'^(AM|EC|HP|IN|OFC|Pir|Pri)_([lr])-(\d+)$',re.I)


def save_csv(df, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def read_csv_ids(path):
    df=pd.read_csv(path,encoding='utf-8-sig',low_memory=False).dropna(how='all')
    df.columns=df.columns.str.strip()
    if 'participant_id' not in df:
        raise ValueError(f'{path}: missing participant_id')
    df['participant_id']=df.participant_id.astype('string').str.strip()
    if df.participant_id.isna().any() or df.participant_id.eq('').any() or df.participant_id.duplicated().any():
        raise ValueError(f'{path}: missing/duplicate subject IDs')
    return df


def norm_seed(region,side):
    reg=region.lower().replace('pir','pri')
    return {'am':'AM','ec':'EC','hp':'HP','in':'IN','ofc':'OFC','pri':'Pri'}[reg]+'_'+side.lower()


def load_inputs(args):
    z=read_csv_ids(args.input66)
    required=('group','age','gender','edu',*TARGETS)
    missing=set(required)-set(z.columns)
    if missing:raise ValueError(f'Z.csv missing {sorted(missing)}')
    for c in required:z[c]=pd.to_numeric(z[c],errors='coerce')
    if z.group.isna().any() or not z.group.isin((1,2,3)).all():
        raise ValueError('group must be 1=CN, 2=SCD, 3=MCI')
    if not z.gender.dropna().isin((1,2)).all():
        raise ValueError('gender must be 1 or 2')
    brain=read_csv_ids(args.input2952)
    ids=z.participant_id.astype(str).tolist()
    if len(brain)!=len(z) or set(brain.participant_id.astype(str))!=set(ids):
        raise ValueError('Z.csv and fullbrain input subject IDs do not match')
    brain=brain.set_index('participant_id').loc[ids]
    if 'group' in brain and not np.array_equal(pd.to_numeric(brain.group).to_numpy(float),z.group.to_numpy(float)):
        raise ValueError('Diagnosis labels mismatch between CSVs')
    edges={}
    for c in brain.columns:
        m=PATBIG.fullmatch(str(c))
        if m is None:continue
        key=(norm_seed(m.group(1),m.group(2)),int(m.group(3)))
        if key[1]<1 or key[1]>246 or key in edges:
            raise ValueError(f'Duplicate or invalid FC column {c}')
        edges[key]=c
    if len(edges)!=2952:raise ValueError(f'Expected 2952 fullbrain edges, found {len(edges)}')
    ordered=[edges[(seed,roi)] for seed in SEEDS for roi in range(1,247)]
    a=brain[ordered].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    if not np.isfinite(a).all():raise ValueError('Fullbrain FC-Z contains NA/inf')
    atlas=pd.read_csv(args.map_file,encoding='utf-8-sig')
    atlas.columns=atlas.columns.str.strip()
    if not {'Label','Yeo_7network'}.issubset(atlas.columns):
        raise ValueError('Network map needs Label and Yeo_7network')
    atlas=atlas[['Label','Yeo_7network']].copy()
    if atlas.isna().any().any():raise ValueError('Yeo map contains missing values')
    for col in atlas:
        v=pd.to_numeric(atlas[col],errors='raise').to_numpy(float)
        if not np.array_equal(v,v.astype(int)):
            raise ValueError(f'Noninteger network labels in {col}')
        atlas[col]=v.astype(int)
    if len(atlas)!=246 or atlas.Label.duplicated().any() or set(atlas.Label)!=set(range(1,247)):
        raise ValueError('BNA map must cover each ROI 1..246 exactly once')
    net=atlas.set_index('Label').loc[list(range(1,247)),'Yeo_7network'].to_numpy(int)
    if set(net)!=set(range(1,9)):
        raise ValueError('Expected network 1..7 cortical, 8 subcortical')
    arr=a.reshape(len(z),12,246)
    feats=[];names=[];rows=[]
    for sidx,seed in enumerate(SEEDS):
        for n in range(1,9):
            sub=arr[:,sidx,net==n]
            if not sub.shape[1]:raise ValueError(f'Empty Yeo network {n}')
            for sign,v in (('positive',np.maximum(sub,0).mean(axis=1)),
                           ('negative',np.maximum(-sub,0).mean(axis=1))):
                name=f'{seed}|N{n:02d}|{sign}'
                names.append(name);feats.append(v)
                rows.append({'feature':name,'seed':seed,'network_id':n,
                             'network_type':'subcortical' if n==8 else 'Yeo7 cortical',
                             'direction':sign,'n_BNA_ROIs':sub.shape[1],
                             'zero_fraction':float(np.mean(v==0))})
    x=np.column_stack(feats)
    if x.shape!=(len(z),192):raise AssertionError(f'Invalid Yeo8 matrix {x.shape}')
    qc={'n_fullbrain_rows':len(z),'n_fullbrain_edges':2952,'fullbrain_mean_Z':float(a.mean()),
        'fullbrain_sd_Z':float(a.std()),'fullbrain_fraction_absZ_gt_1_96':float(np.mean(abs(a)>1.96)),
        'n_Yeo8_features':192,'n_constant_Yeo8_features':int(np.sum(np.std(x,axis=0)<1e-12))}
    return z,x,pd.DataFrame(rows),pd.DataFrame({'BNA_ROI':np.arange(1,247),'Yeo8':net}),qc


def get_cases(z,target):
    keep=(z[target].notna() & z[['age','gender','edu']].notna().all(axis=1)).to_numpy(bool)
    idx=np.flatnonzero(keep)
    work=z.iloc[idx].reset_index(drop=True)
    if set(work.group)!={1,2,3} or (work.group.value_counts()<10).any():
        raise ValueError(f'{target}: insufficient CN/SCD/MCI cases')
    return work,idx


def get_cov(work,setting):
    if setting=='S0':return np.empty((len(work),0),float)
    cols=[work.age.to_numpy(float),(work.gender.to_numpy(float)==2).astype(float),work.edu.to_numpy(float)]
    if setting=='S2':
        group=work.group.to_numpy(int)
        cols.extend(((group==2).astype(float),(group==3).astype(float)))
    return np.column_stack(cols)


def designs(c_tr,c_va):
    if c_tr.shape[1]==0:
        return np.ones((len(c_tr),1)),np.ones((len(c_va),1))
    sc=StandardScaler().fit(c_tr)
    return np.column_stack((np.ones(len(c_tr)),sc.transform(c_tr))),\
           np.column_stack((np.ones(len(c_va)),sc.transform(c_va)))


def oof_splits(group,repeats,seed,folds):
    return [list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed+r)
                 .split(np.zeros(len(group)),group)) for r in range(repeats)]


def ridge_path(A,B,ct,cv,y,alphas,return_coeff=False):
    """Unpenalized covariates (FWL); training-only feature scaling."""
    C,V=designs(ct,cv)
    pinv=np.linalg.pinv(C)
    nuisance=pinv@y
    sc=StandardScaler().fit(A)
    At=sc.transform(A);Bv=sc.transform(B)
    R=At-C@(pinv@At)
    Rv=Bv-V@(pinv@At)
    rY=y-C@nuisance
    gram=R.T@R
    vals,U=np.linalg.eigh(gram)
    vals=np.maximum(vals,0)
    coeff_eig=(U.T@R.T)@rY
    Q=Rv@U
    preds=V@nuisance[:,None]+Q@(coeff_eig[:,None]/(vals[:,None]+np.asarray(alphas)[None,:]))
    if return_coeff:
        if len(alphas)!=1:raise ValueError('Coefficient output requires 1 alpha')
        coeff=U@(coeff_eig/(vals+float(alphas[0])))
        return preds,coeff
    return preds


def metrics(y,p):
    return {'R2':float(r2_score(y,p)),
            'MAE':float(mean_absolute_error(y,p)),
            'RMSE':float(np.sqrt(np.mean((y-p)**2)))}


def main_cv_task(work,X,setting,target,args):
    y=work[target].to_numpy(float);diag=work.group.to_numpy(int)
    cov=get_cov(work,setting)
    rows=[];tunings=[];oof=[];weights=[];group_diagnostics=[]
    split_sets=oof_splits(diag,args.repeats,args.seed,args.folds)
    for ri,outer in enumerate(split_sets,1):
        preds={'M0':np.full(len(y),np.nan),'M1':np.full(len(y),np.nan)}
        for fi,(tr,va) in enumerate(outer,1):
            C,V=designs(cov[tr],cov[va])
            preds['M0'][va]=V@np.linalg.lstsq(C,y[tr],rcond=None)[0]
            inner=list(StratifiedKFold(n_splits=args.inner_folds,shuffle=True,
                                       random_state=args.seed+ri*100+fi)
                       .split(np.zeros(len(tr)),diag[tr]))
            sse=np.zeros(len(args.alphas),float)
            for itr,iva in inner:
                path=ridge_path(X[tr[itr]],X[tr[iva]],cov[tr[itr]],cov[tr[iva]],
                                y[tr[itr]],args.alphas)
                sse+=((y[tr[iva],None]-path)**2).sum(axis=0)
            best_idx=int(np.argmin(sse));alpha=float(args.alphas[best_idx])
            p,beta=ridge_path(X[tr],X[va],cov[tr],cov[va],y[tr],[alpha],return_coeff=True)
            preds['M1'][va]=p[:,0]
            tunings.append({'target':target,'setting':setting,'repeat':ri,'fold':fi,
                            'alpha':alpha,'alpha_grid_index':best_idx,
                            'alpha_at_min':int(best_idx==0),
                            'alpha_at_max':int(best_idx==len(args.alphas)-1),
                            'n_train':len(tr),'n_test':len(va)})
            for name,b in zip(args.feature_names,beta):
                weights.append({'target':target,'setting':setting,'repeat':ri,
                                'fold':fi,'feature':name,'ridge_beta_standardized':float(b)})
        if not all(np.isfinite(p).all() for p in preds.values()):
            raise AssertionError('Incomplete/nonfinite OOF predictions')
        sm={k:metrics(y,v) for k,v in preds.items()}
        row={'target':target,'setting':setting,'repeat':ri,'n':len(y),
             'CN':int(np.sum(diag==1)),'SCD':int(np.sum(diag==2)),'MCI':int(np.sum(diag==3))}
        for k in ('M0','M1'):
            row.update({f'{s}_{k}':val for s,val in sm[k].items()})
        for s in ('R2','MAE','RMSE'):
            row[f'Delta{s}_M1_vs_M0']=sm['M1'][s]-sm['M0'][s]
        rows.append(row)
        for k in (1,2,3):
            ind=diag==k;true=y[ind]
            e0=(true-preds['M0'][ind])**2;e1=(true-preds['M1'][ind])**2
            group_diagnostics.append({'target':target,'setting':setting,'repeat':ri,
                                      'group':k,'n':int(ind.sum()),
                                      'R2_M0':metrics(true,preds['M0'][ind])['R2'],
                                      'R2_M1':metrics(true,preds['M1'][ind])['R2'],
                                      'MSE_gain_M0_minus_M1':float(e0.mean()-e1.mean()),
                                      'MAE_gain_M0_minus_M1':float(np.abs(true-preds['M0'][ind]).mean()-
                                                                   np.abs(true-preds['M1'][ind]).mean())})
        for j in range(len(y)):
            oof.append({'target':target,'setting':setting,'repeat':ri,
                        'participant_id':str(work.participant_id.iloc[j]),
                        'group':int(diag[j]),'y_true':float(y[j]),
                        'pred_M0':float(preds['M0'][j]),'pred_M1':float(preds['M1'][j])})
        if ri==1 or ri==args.repeats or ri%max(1,args.repeats//5)==0:
            print(f'  [{target}/{setting}] CV {ri}/{args.repeats}: '
                  f'R2_M0={sm["M0"]["R2"]:.4f}, R2_M1={sm["M1"]["R2"]:.4f}, '
                  f'DeltaR2={row["DeltaR2_M1_vs_M0"]:+.5f}',flush=True)
    return (pd.DataFrame(rows),pd.DataFrame(tunings),pd.DataFrame(oof),
            pd.DataFrame(weights),pd.DataFrame(group_diagnostics))


def summarize_repeats(repeats):
    results=[]
    for (target,setting),part in repeats.groupby(['target','setting'],sort=False):
        row={'target':target,'setting':setting,'n_participants':int(part.n.iloc[0]),
             'n_repeats':len(part)}
        cols=[c for c in part if c.startswith(('R2_','MAE_','RMSE_','Delta'))]
        for c in cols:
            v=part[c].to_numpy(float)
            for label,val in (('median',np.median(v)),('mean',np.mean(v)),
                              ('q10',np.quantile(v,.1)),('q90',np.quantile(v,.9))):
                row[c+'_'+label]=float(val)
            if c.startswith('Delta'):
                row[c+'_positive_count']=int(np.sum(v>0))
                row[c+'_positive_fraction']=float(np.mean(v>0))
        results.append(row)
    return pd.DataFrame(results)


def summarize_tunings(tunings):
    rows=[]
    for (target,setting),p in tunings.groupby(['target','setting'],sort=False):
        rows.append({'target':target,'setting':setting,'n_outer_fits':len(p),
                     'alpha_median':float(p.alpha.median()),
                     'alpha_q10':float(p.alpha.quantile(.1)),
                     'alpha_q90':float(p.alpha.quantile(.9)),
                     'fraction_alpha_min':float(p.alpha_at_min.mean()),
                     'fraction_alpha_max':float(p.alpha_at_max.mean())})
    return pd.DataFrame(rows)


def summarize_weights(weights,metadata):
    groups=weights.groupby(['target','setting','feature'],sort=False).ridge_beta_standardized
    a=groups.agg(n_fits='size',beta_mean='mean',beta_median='median',
                 beta_std='std',median_abs_beta=lambda x:float(np.median(abs(x))),
                 positive_fraction=lambda x:float(np.mean(x>0))).reset_index()
    a['dominant_sign_fraction']=np.maximum(a.positive_fraction,1-a.positive_fraction)
    a=a.merge(metadata,on='feature',how='left',validate='many_to_one')
    return a


def group_stability(group_diag):
    rows=[]
    for (tar,setting,grp),d in group_diag.groupby(['target','setting','group'],sort=False):
        vals=d.MSE_gain_M0_minus_M1.to_numpy(float)
        rows.append({'target':tar,'setting':setting,'group':int(grp),
                     'n_subjects':int(d.n.iloc[0]),'n_repeats':len(vals),
                     'MSE_gain_median':float(np.median(vals)),
                     'MSE_gain_positive_fraction':float(np.mean(vals>0)),
                     'MAE_gain_median':float(d.MAE_gain_M0_minus_M1.median()),
                     'R2_M0_median':float(d.R2_M0.median()),
                     'R2_M1_median':float(d.R2_M1.median())})
    return pd.DataFrame(rows)


def fixed_oof_bootstrap(oof,nboot,seed):
    """Descriptive conditional intervals; not full-refit bootstrap CIs."""
    outputs=[];avg=[]
    for i,(target,setting) in enumerate(oof[['target','setting']].drop_duplicates().itertuples(index=False,name=None)):
        sub=oof[(oof.target==target)&(oof.setting==setting)]
        a=sub.groupby(['participant_id','group'],sort=False,as_index=False).agg(
            y_true=('y_true','first'),pred_M0=('pred_M0','mean'),pred_M1=('pred_M1','mean'))
        a.insert(0,'target',target);a.insert(1,'setting',setting);avg.append(a)
        true=a.y_true.to_numpy(float);m0=a.pred_M0.to_numpy(float);m1=a.pred_M1.to_numpy(float)
        strata=[np.flatnonzero(a.group.to_numpy(int)==k) for k in (1,2,3)]
        rng=np.random.default_rng(seed+i*101)
        vals=[]
        for _ in range(nboot):
            take=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in strata])
            yy=true[take];variance=np.square(yy-yy.mean()).sum()
            if variance<1e-12:continue
            vals.append((np.square(yy-m0[take]).sum()-np.square(yy-m1[take]).sum())/variance)
        vals=np.asarray(vals)
        outputs.append({'target':target,'setting':setting,'n_subjects':len(a),'n_bootstrap':nboot,
                        'OOF_mean_DeltaR2':metrics(true,m1)['R2']-metrics(true,m0)['R2'],
                        'DeltaR2_q025':float(np.quantile(vals,.025)),
                        'DeltaR2_q975':float(np.quantile(vals,.975)),
                        'fraction_positive':float(np.mean(vals>0)),
                        'interpretation':'fixed cross-fitted predictions; descriptive only, NOT nested-refit CI'})
    return pd.DataFrame(outputs),pd.concat(avg,ignore_index=True)


# --- Fast exact linear-operator cache for permutation refitting ---
def linear_operators(A,B,ct,cv,alphas):
    """W[a] @ y_train equals Ridge prediction at alpha a, with OLS nuisance.

    Predictor-only matrices are trained on each training fold. Caching these
    operators changes computation speed, NOT the nested CV training process:
    for EACH permuted outcome, alpha is again tuned by inner CV.
    """
    C,V=designs(ct,cv)
    pinv=np.linalg.pinv(C)
    Hbase=V@pinv
    sc=StandardScaler().fit(A)
    At=sc.transform(A);Bt=sc.transform(B)
    R=At-C@(pinv@At)
    Rv=Bt-V@(pinv@At)
    eig,U=np.linalg.eigh(R.T@R)
    eig=np.maximum(eig,0)
    Q=Rv@U
    T=U.T@R.T
    W=np.stack([Hbase+(Q/(eig[None,:]+float(alpha)))@T for alpha in alphas])
    return Hbase,W


def build_perm_cache(X,cov,groups,args,rep):
    outer=oof_splits(groups,rep,args.seed,args.folds)[-1]
    n=len(groups);cache=[]
    for fi,(tr,va) in enumerate(outer,1):
        w0,wtest=linear_operators(X[tr],X[va],cov[tr],cov[va],args.alphas)
        inner=list(StratifiedKFold(n_splits=args.inner_folds,shuffle=True,
                                   random_state=args.seed+rep*100+fi)
                   .split(np.zeros(len(tr)),groups[tr]))
        in_cache=[]
        for itr,iva in inner:
            _,W=linear_operators(X[tr[itr]],X[tr[iva]],
                                 cov[tr[itr]],cov[tr[iva]],args.alphas)
            in_cache.append((itr,iva,W))
        cache.append((tr,va,w0,wtest,in_cache))
    return cache


def perm_cv_stat(y,cache_list):
    vals=[]
    for cache in cache_list:
        p0=np.full(len(y),np.nan);p1=np.full(len(y),np.nan)
        for tr,va,w0,wtest,inn in cache:
            ytr=y[tr];err=np.zeros(wtest.shape[0])
            for itr,iva,W in inn:
                ps=np.matmul(W,ytr[itr])
                err+=np.square(ps-ytr[iva][None,:]).sum(axis=1)
            ai=int(np.argmin(err))
            p0[va]=w0@ytr
            p1[va]=wtest[ai]@ytr
        if not np.isfinite(p0).all() or not np.isfinite(p1).all():
            raise AssertionError('Incomplete cached CV predictions')
        den=float(np.square(y-y.mean()).sum())
        vals.append(float((np.square(y-p0).sum()-np.square(y-p1).sum())/den))
    return float(np.mean(vals))


def reduced_model_null(y,cov,group,setting):
    C,_=designs(cov,cov)
    fit=C@np.linalg.lstsq(C,y,rcond=None)[0]
    residual=y-fit
    strata=[np.arange(len(y))] if setting!='S2' else [np.flatnonzero(group==k) for k in (1,2,3)]
    return fit,residual,strata


def permuted_response(fit,resid,strata,seed):
    rng=np.random.default_rng(seed)
    r=resid.copy()
    for idx in strata:r[idx]=resid[rng.permutation(idx)]
    return fit+r


def run_one_permutation_task(work,X,setting,target,args,out,observed_repeats):
    name=f'{target}__{setting}';dest=out/'permutations'/f'{name}__perm_distribution.csv'
    if dest.is_file():
        pdist=pd.read_csv(dest)
        if (pdist.permutation.duplicated().any() or
            not set(pdist.permutation).issubset(set(range(1,args.permutations+1)))):
            raise ValueError(f'{dest} permutation IDs malformed')
        if not args.resume:raise ValueError(f'{dest} exists; add --resume')
        finished=set(pdist.permutation.astype(int))
        if len(finished)==args.permutations:
            print(f'  [SKIP permutation] {name}: {len(finished)} already complete',flush=True)
            return float(pdist.T_obs.iloc[0]),pdist
    else:
        pdist=pd.DataFrame();finished=set()
    y=work[target].to_numpy(float);group=work.group.to_numpy(int);cov=get_cov(work,setting)
    print(f'  [Permutation cache] {name}, n={len(y)}, B={args.permutations}, '
          f'CV repeats per perm={args.perm_repeats}',flush=True)
    # Operators only depend on training X/cov and fixed split, not on the outcomes.
    cache=[build_perm_cache(X,cov,group,args,r) for r in range(1,args.perm_repeats+1)]
    observed=perm_cv_stat(y,cache)
    main_obs=float(observed_repeats.sort_values('repeat').head(args.perm_repeats)
                   .DeltaR2_M1_vs_M0.mean())
    if not np.isclose(observed,main_obs,atol=2e-7,rtol=5e-5):
        raise AssertionError(f'Cached-vs-direct observed CV statistic mismatch: {observed} vs {main_obs}')
    if not pdist.empty and not np.allclose(pdist.T_obs.to_numpy(float),observed,atol=1e-9):
        raise ValueError('Existing permutation file has inconsistent observed statistic')
    fit,resid,strata=reduced_model_null(y,cov,group,setting)
    entries=[]
    t=time.monotonic()
    task_num=TARGETS.index(target)*10+SETTINGS.index(setting)
    for b in range(1,args.permutations+1):
        if b in finished:continue
        perm_seed=int(args.perm_seed+task_num*2000003+b*1009)
        ystar=permuted_response(fit,resid,strata,perm_seed)
        v=perm_cv_stat(ystar,cache)
        entries.append({'target':target,'setting':setting,'permutation':b,
                        'T_obs':observed,'T_perm':v,'permutation_seed':perm_seed})
        if len(entries)>=args.checkpoint_every or b==args.permutations:
            chunk=pd.DataFrame(entries)
            pdist=pd.concat([pdist,chunk],ignore_index=True)
            pdist=pdist.sort_values('permutation').reset_index(drop=True)
            save_csv(pdist,dest)
            finished.update(chunk.permutation.astype(int))
            print(f'    {name}: {len(finished)}/{args.permutations} perms '
                  f'({time.monotonic()-t:.1f}s since start/resume)',flush=True)
            entries=[]
    return observed,pdist


def correct_bh(p):
    a=np.asarray(p,float);r=np.argsort(a);out=np.empty(len(a))
    ordered=a[r]*len(a)/np.arange(1,len(a)+1)
    out[r]=np.minimum(1,np.minimum.accumulate(ordered[::-1])[::-1])
    return out


def correct_holm(p):
    a=np.asarray(p,float);r=np.argsort(a);out=np.empty(len(a))
    ordered=a[r]*(len(a)-np.arange(len(a)))
    out[r]=np.minimum(1,np.maximum.accumulate(ordered))
    return out


def permutation_summary(out,args,summary):
    rows=[]
    for target in args.targets:
        for setting in args.perm_settings:
            f=out/'permutations'/f'{target}__{setting}__perm_distribution.csv'
            if not f.is_file():raise ValueError(f'Missing permutation file {f}')
            part=pd.read_csv(f)
            if len(part)!=args.permutations or set(part.permutation)!=set(range(1,args.permutations+1)):
                raise ValueError(f'{f}: incomplete permutations')
            obs=float(part.T_obs.iloc[0]);null=part.T_perm.to_numpy(float)
            count=int(np.sum(null>=obs-1e-12))
            p=(count+1)/(len(null)+1)
            rows.append({'target':target,'setting':setting,'n_permutations':len(null),
                         'n_cv_repeats_per_permutation':args.perm_repeats,
                         'T_obs_mean_DeltaR2':obs,'null_mean':float(null.mean()),
                         'null_q025':float(np.quantile(null,.025)),
                         'null_q95':float(np.quantile(null,.95)),
                         'null_q975':float(np.quantile(null,.975)),
                         'n_null_ge_observed':count,'p_one_sided_plus_one':float(p),
                         'perm_scheme':'within_diagnosis_Freedman_Lane' if setting=='S2' else 'free_Freedman_Lane',
                         'scientific_warning':'upstream_CN_OOF_UNVERIFIED; approximate conditional residual permutation; selection after seeing results is exploratory'})
    res=pd.DataFrame(rows)
    res['q_BH_across_all_permuted_tests']=correct_bh(res.p_one_sided_plus_one)
    res['p_Holm_across_all_permuted_tests']=correct_holm(res.p_one_sided_plus_one)
    if set(args.perm_settings).issuperset({'S2'}):
        mask=res.setting.eq('S2')
        res['q_BH_S2_4_outcomes']=np.nan
        res.loc[mask,'q_BH_S2_4_outcomes']=correct_bh(res.loc[mask,'p_one_sided_plus_one'])
    res=res.merge(summary[['target','setting','DeltaR2_M1_vs_M0_median',
                           'DeltaR2_M1_vs_M0_positive_fraction']],on=['target','setting'],validate='one_to_one')
    save_csv(res,out/'06_PERMUTATION_1000_inference.csv')
    return res


def optional_reference_id_audit(args,out,z):
    """Overlap is a *necessary risk check*, not proof of CN out-of-fold Z."""
    result={'cn_full_normative_oof_verified':False,
            'risk':'CN subjects may have been fitted within upstream normative reference; supplied Z alone cannot establish OOF provenance',
            'NM_script_main_py_observation':
              'Step5 cvfolds=10 validates reference; Step7 full-reference fit/testcov=nc does not ensure matched CN out-of-fold Z',
            'paired_id_files_provided':bool(args.norm_reference_ids and args.matched_cn_ids)}
    if args.norm_reference_ids and args.matched_cn_ids:
        def ids(path):
            dat=pd.read_csv(path,encoding='utf-8-sig',index_col=0)
            return set(dat.index.astype(str).str.strip())
        ref=ids(args.norm_reference_ids);cn=ids(args.matched_cn_ids)
        overlap=ref&cn
        result.update({'n_reference_ids':len(ref),'n_matched_cn_ids':len(cn),
                       'n_overlap':len(overlap),'overlap_fraction':len(overlap)/len(cn) if cn else np.nan,
                       'n_cn_in_current_Z':int((z.group==1).sum()),
                       'comment':'If overlapped subjects used Step7 full-reference fit, their z_nc is NOT out-of-fold'})
        save_csv(pd.DataFrame({'overlap_participant_id':sorted(overlap)}),
                 out/'00_CN_normative_reference_overlap_ids.csv')
    (out/'00_normative_OOF_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    warnings.warn('CN normative Z OOF provenance NOT verified by this script. Step5 10fold '
                  'does NOT guarantee Step7 matched-CN z_nc is out-of-fold. '
                  'Interpret permutation p-values as conditional exploratory results until provenance corrected.',
                  RuntimeWarning)


def args_parser():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input66',type=Path,default=here/'Z.csv')
    p.add_argument('--input2952',type=Path,default=here/'FC_seed12_BNA246_Z.csv')
    p.add_argument('--map',dest='map_file',type=Path,default=here/'subregion_func_network_Yeo_updated.csv')
    p.add_argument('--output',type=Path,default=here/'Ridge_Yeo8_ALL3_M0M1_PERM1000_outputs')
    p.add_argument('--targets',nargs='+',choices=TARGETS,default=list(TARGETS))
    p.add_argument('--settings',nargs='+',choices=SETTINGS,default=list(SETTINGS))
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=20261121)
    p.add_argument('--alphas',nargs='+',type=float,default=np.logspace(-2,10,25).tolist())
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--permutations',type=int,default=1000)
    p.add_argument('--perm-repeats',type=int,default=5,
                   help='Number of fixed CV split repetitions per permutation. Default 5 (same 5 CV split seeds in observed and permuted data; separate from 20 main repeats)')
    p.add_argument('--perm-settings',nargs='+',choices=SETTINGS,default=list(SETTINGS),
                   help='Default 12 tests (4 outcomes x 3 specs); S2 is primary. Can use --perm-settings S2')
    p.add_argument('--perm-seed',type=int,default=404401)
    p.add_argument('--checkpoint-every',type=int,default=25)
    p.add_argument('--norm-reference-ids',type=Path,default=None,
                   help='Optional upstream data/nc_demographics.csv: row IDs must be in first column')
    p.add_argument('--matched-cn-ids',type=Path,default=None,
                   help='Optional upstream data/nc2_demographics.csv: row IDs must be in first column')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--self-test',action='store_true')
    return p.parse_args()


def self_test():
    rng=np.random.default_rng(101)
    X=rng.normal(size=(90,14));y=rng.normal(size=90)
    c=rng.normal(size=(90,4));groups=np.repeat([1,2,3],30)
    alphas=np.asarray([.1,1.,10.,100.])
    tr=np.r_[0:23,30:53,60:83];va=np.r_[23:30,53:60,83:90]
    direct=ridge_path(X[tr],X[va],c[tr],c[va],y[tr],alphas)
    w0,W=linear_operators(X[tr],X[va],c[tr],c[va],alphas)
    delta=np.max(abs(direct-(W@y[tr]).T))
    if delta>1e-9:raise AssertionError(f'linear operators do not match ridge_path: {delta}')
    C,V=designs(c[tr],c[va]);expected=V@np.linalg.lstsq(C,y[tr],rcond=None)[0]
    if np.max(abs(w0@y[tr]-expected))>1e-9:raise AssertionError('OLS nuisance baseline mismatch')
    # Explicit unpenalized C and penalized X equivalent to FWL.
    sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(X[va]);alpha=10.
    D=np.column_stack((C,A));pen=np.diag(np.r_[np.zeros(C.shape[1]),np.full(A.shape[1],alpha)])
    coef=np.linalg.solve(D.T@D+pen,D.T@y[tr]);p=np.column_stack((V,B))@coef
    if np.max(abs(p-direct[:,2]))>1e-8:raise AssertionError('FWL ridge mismatch')
    if not np.allclose(correct_bh([.01,.02,.1]),[.03,.03,.1]):raise AssertionError('BH failed')
    # Null shuffling within clinical stage never exchanges subjects across groups.
    f,r,strata=reduced_model_null(y,c,groups,'S2')
    yp=permuted_response(f,r,strata,123)
    for q in strata:
        if not np.allclose(np.sort((yp-f)[q]),np.sort(r[q])):raise AssertionError('Stratified perm error')
    print('PASS: exact cached Ridge/OLS equivalence, FWL, correction, stage-restricted permutations')


def run():
    args=args_parser()
    if args.self_test:return self_test()
    if (args.repeats<1 or args.perm_repeats<1 or args.perm_repeats>args.repeats or
        args.permutations<1 or args.checkpoint_every<1 or min(args.folds,args.inner_folds)<2 or args.bootstrap<0):
        raise ValueError('Invalid repeats/permutation/bootstrap/fold counts')
    if not set(args.perm_settings).issubset(args.settings):
        raise ValueError('Permutation setting must also appear in --settings')
    alphas=np.asarray(args.alphas,float)
    if len(alphas)<2 or not np.isfinite(alphas).all() or np.min(alphas)<=0 or np.any(np.diff(alphas)<=0):
        raise ValueError('alphas must be strictly increasing positive finite values')
    args.alphas=alphas
    for f in [args.input66,args.input2952,args.map_file]:
        if not f.is_file():raise FileNotFoundError(f)
    z,x,feature_meta,roi_map,qc=load_inputs(args)
    args.feature_names=feature_meta.feature.tolist()
    if qc['fullbrain_sd_Z']<.6 and qc['fullbrain_fraction_absZ_gt_1_96']<.001:
        warnings.warn('Fullbrain FC-Z unusually small; verify upstream data',RuntimeWarning)
    out=args.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    hashes={'Z.csv':sha256(args.input66),'FC_seed12_BNA246_Z.csv':sha256(args.input2952),
            'BNA_Yeo8_map':sha256(args.map_file),'script':sha256(Path(__file__).resolve())}
    options={k:v for k,v in vars(args).items() if k not in
             ('input66','input2952','map_file','output','resume','self_test','feature_names')}
    meta={'hashes':hashes,'options':options,'data_QC':qc,
          'cohort':'CN+SCD+MCI, outcome-specific complete cases',
          'settings':{'S0':'none','S1':'age, gender, edu','S2':'age, gender, edu, CN/SCD/MCI'},
          'models':{'M0':'only intercept/covariates OLS',
                    'M1':'same unpenalized covariates + Yeo8(192) Ridge'},
          'permutation':'1000x low-dimensional Freedman-Lane residual shuffle; S2 within-stage; one-sided ΔR2; retune alpha each time; S0/S1 free and exploratory',
          'warnings':['Upstream normative CN OOF NOT established',
                      'Changing outcome/model after exploring results does not yield prospectively confirmatory significance',
                      'q10/q90 of repeats are split-sensitivity not confidence intervals',
                      'Bootstrap based on fixed OOF predictions is only descriptive']}
    mp=out/'00_run_metadata.json'
    if mp.exists():
        old=json.loads(mp.read_text(encoding='utf-8'))
        if old['hashes']!=hashes or old['options']!=json.loads(json.dumps(options,default=str)):
            raise ValueError('Output directory has mismatched script/data/options; choose new --output')
        if not args.resume:raise ValueError('Output folder already exists: use --resume')
    else:
        meta['options']=json.loads(json.dumps(options,default=str))
        mp.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(feature_meta,out/'00_Yeo8_192_feature_definitions.csv')
    save_csv(roi_map,out/'00_BNA246_Yeo8_mapping.csv')
    optional_reference_id_audit(args,out,z)
    samples=[];files=[];start=time.monotonic()
    for target in args.targets:
        work,idx=get_cases(z,target)
        samples.append({'target':target,'n':len(idx),'CN':int((work.group==1).sum()),
                        'SCD':int((work.group==2).sum()),'MCI':int((work.group==3).sum())})
        if min(work.group.value_counts())<max(args.folds,args.inner_folds):
            raise ValueError(f'{target}: not enough cases per stage for CV')
        for setting in args.settings:
            name=f'{target}__{setting}'
            root=out/'tasks'
            needed=[root/f'{name}__{suffix}.csv' for suffix in
                    ('repeats','tuning','OOF_all_repeats','weights_all_folds','diagnosis_diagnostics')]
            if needed[0].is_file():
                if not args.resume:raise ValueError(f'{needed[0]} exists; add --resume')
                if not all(q.is_file() for q in needed):
                    raise ValueError(f'{name} partial output; delete its task files and resume')
                v=pd.read_csv(needed[0],usecols=['repeat'])
                if len(v)!=args.repeats or set(v.repeat)!=set(range(1,args.repeats+1)):
                    raise ValueError(f'{name}: incomplete main CV task, delete and resume')
                print(f'[SKIP CV] {name}',flush=True)
            else:
                print(f'\n[RUN CV] {name}: n={len(idx)}',flush=True)
                res=main_cv_task(work,x[idx],setting,target,args)
                for d,f in zip(res,needed):save_csv(d,f)
                print(f'[DONE CV] {name}: {time.monotonic()-start:.1f}s',flush=True)
            files.append((target,setting,work,idx,needed))
    save_csv(pd.DataFrame(samples),out/'00_sample_sizes.csv')
    repeats=pd.concat([pd.read_csv(v[0]) for *_,v in files],ignore_index=True)
    tuning=pd.concat([pd.read_csv(v[1]) for *_,v in files],ignore_index=True)
    oof=pd.concat([pd.read_csv(v[2],dtype={'participant_id':'string'}) for *_,v in files],ignore_index=True)
    weights=pd.concat([pd.read_csv(v[3]) for *_,v in files],ignore_index=True)
    gdiag=pd.concat([pd.read_csv(v[4]) for *_,v in files],ignore_index=True)
    summary=summarize_repeats(repeats)
    save_csv(repeats,out/'01_all_repeats_paired_metrics.csv')
    save_csv(summary,out/'02_Ridge_Yeo8_M0_M1_ALL3_summary.csv')
    compact=summary[['target','setting','n_participants','R2_M0_median','R2_M1_median',
                     'DeltaR2_M1_vs_M0_median','DeltaR2_M1_vs_M0_q10',
                     'DeltaR2_M1_vs_M0_q90','DeltaR2_M1_vs_M0_positive_fraction',
                     'MAE_M0_median','MAE_M1_median']].copy()
    save_csv(compact,out/'02_Ridge_Yeo8_M0_M1_compact.csv')
    save_csv(tuning,out/'03_alpha_all_folds.csv')
    save_csv(summarize_tunings(tuning),out/'03_alpha_stability_summary.csv')
    save_csv(summarize_weights(weights,feature_meta),out/'04_feature_coefficient_stability.csv')
    save_csv(group_stability(gdiag),out/'04_diagnosis_heldout_diagnostics.csv')
    if args.bootstrap:
        boot,avg=fixed_oof_bootstrap(oof,args.bootstrap,args.seed+500)
        save_csv(boot,out/'05_fixed_OOF_subject_bootstrap_descriptive.csv')
        save_csv(avg,out/'05_subject_mean_OOF_predictions.csv')
    if args.permutations:
        for target,setting,work,idx,task_files in files:
            if setting not in args.perm_settings:continue
            rep=pd.read_csv(task_files[0]);run_one_permutation_task(
                work,x[idx],setting,target,args,out,rep)
        results=permutation_summary(out,args,summary)
        compact=compact.merge(results[['target','setting','T_obs_mean_DeltaR2',
                                       'p_one_sided_plus_one','q_BH_across_all_permuted_tests',
                                       'q_BH_S2_4_outcomes'] if 'q_BH_S2_4_outcomes' in results else
                                      ['target','setting','T_obs_mean_DeltaR2',
                                       'p_one_sided_plus_one','q_BH_across_all_permuted_tests']],
                              on=['target','setting'],how='left')
        save_csv(compact,out/'02_Ridge_Yeo8_M0_M1_compact_WITH_PERM.csv')
    print('\nDONE. Main: 02_Ridge_Yeo8_M0_M1_compact_WITH_PERM.csv; '
          'permutation: 06_PERMUTATION_1000_inference.csv; '
          'upstream norm OOF audit: 00_normative_OOF_audit.json',flush=True)


if __name__=='__main__':run()
