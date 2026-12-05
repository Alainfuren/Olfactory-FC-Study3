#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Original 66 FC-Z edges versus 6 signed network summaries: standalone Ridge comparison.

Input: Z.csv in this script's directory (or --input /path/to/Z.csv).
Population: pooled CN (1), SCD (2), MCI (3); four outcomes MOCA, CMMS,
TASKB (odor identification), Old (olfactory memory score: old-odor hits).
S0 = intercept, S1 = age+gender+education, S2 = S1+diagnostic-group dummies.
M0 = unpenalized-covariate OLS baseline; M1 = M0 + ridge-penalized imaging X.
Representations: Original66 (66 seed-to-seed signed normative FC Z values),
Original6 (PON/HON/BETWEEN x positive/negative mean deviation magnitude).

Matches Ridge_Yeo8_ALL3_M0M1_PERM1000.py core CV: 20 repeats x diagnosis-
stratified 5 outer folds; 5 inner folds; same split seeds and alpha grid.
No permutations, K-means, interactions, bootstrap, feature importance, or
inferential stability tests. Repeated-CV quantiles are descriptive only.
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
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

TARGETS = ('MOCA','CMMS','TASKB','Old')
SETTINGS = ('S0','S1','S2')
REPRESENTATIONS = ('Original66','Original6')
PAT66 = re.compile(r'^(AM|EC|HP|IN|OFC|Pir|Pri)_([lr])-(AM|EC|HP|IN|OFC|Pir|Pri)_([lr])$', re.I)
SIX_NAMES = ('PON_positive','PON_negative','HON_positive','HON_negative',
             'BETWEEN_positive','BETWEEN_negative')


def save_csv(frame, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')


def hash_file(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda: f.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def canonical_seed(region, side):
    reg = region.lower().replace('pir','pri')
    name = {'am':'AM','ec':'EC','hp':'HP','in':'IN','ofc':'OFC','pri':'Pri'}[reg]
    return name+'_'+side.lower()


def read_inputs(path):
    z = pd.read_csv(path, encoding='utf-8-sig', low_memory=False).dropna(how='all')
    z.columns = z.columns.str.strip()
    required = {'participant_id','group','age','gender','edu',*TARGETS}
    if required - set(z.columns):
        raise ValueError(f'Z.csv missing columns: {sorted(required-set(z.columns))}')
    z['participant_id'] = z.participant_id.astype('string').str.strip()
    if z.participant_id.isna().any() or z.participant_id.eq('').any() or z.participant_id.duplicated().any():
        raise ValueError('Missing or duplicated participant_id')
    for col in ('group','age','gender','edu',*TARGETS):
        z[col] = pd.to_numeric(z[col],errors='coerce')
    if z.group.isna().any() or not z.group.isin((1,2,3)).all():
        raise ValueError('group must be 1=CN, 2=SCD, 3=MCI')
    if not z.gender.dropna().isin((1,2)).all():
        raise ValueError('gender must be coded 1 or 2')
    names = [c for c in z.columns if PAT66.fullmatch(c)]
    if len(names) != 66:
        raise ValueError(f'Expected 66 FC-Z edge columns; found {len(names)}')
    groups = {'PON':[], 'HON':[], 'BETWEEN':[]}
    seen = set()
    meta = []
    primary = {'AM','EC','Pri'}
    for i,name in enumerate(names):
        m = PAT66.fullmatch(name)
        a = canonical_seed(m[1],m[2]); b = canonical_seed(m[3],m[4])
        pair = tuple(sorted((a,b)))
        if a == b or pair in seen:
            raise ValueError(f'Duplicate/self FC edge: {name}')
        seen.add(pair)
        group_a = a.split('_')[0] in primary
        group_b = b.split('_')[0] in primary
        group = 'BETWEEN' if group_a != group_b else ('PON' if group_a else 'HON')
        groups[group].append(i)
        meta.append({'representation':'Original66','feature':name,'group':group,
                     'direction':'signed FC-Z','n_edges_aggregated':1})
    expected = {'PON':15,'HON':15,'BETWEEN':36}
    if {k:len(v) for k,v in groups.items()} != expected:
        raise ValueError('Incorrect 66-edge partition; expected PON=15 HON=15 BETWEEN=36')
    x66 = z[names].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(x66).all():
        raise ValueError('Missing/nonfinite original FC-Z: do not silently impute')
    six_cols = []
    for group in ('PON','HON','BETWEEN'):
        a = x66[:,groups[group]]
        pos = np.maximum(a,0).mean(axis=1)
        neg = np.maximum(-a,0).mean(axis=1)
        six_cols.extend((pos,neg))
        if not np.allclose(pos-neg,a.mean(axis=1)):
            raise AssertionError('Six-feature signed decomposition mismatch')
        for direction in ('positive','negative'):
            meta.append({'representation':'Original6','feature':f'{group}_{direction}',
                         'group':group,'direction':direction+' FC-Z magnitude',
                         'n_edges_aggregated':len(groups[group])})
    x6 = np.column_stack(six_cols)
    if x6.shape != (len(z),6):
        raise AssertionError('Six-feature matrix has wrong shape')
    return z, {'Original66':x66,'Original6':x6}, pd.DataFrame(meta)


def complete_cases(z,target):
    keep = z[target].notna() & z[['age','gender','edu']].notna().all(axis=1)
    idx = np.flatnonzero(keep.to_numpy())
    work = z.iloc[idx].reset_index(drop=True)
    if set(work.group.astype(int)) != {1,2,3} or min(work.group.value_counts()) < 10:
        raise ValueError(f'{target}: insufficient diagnosis group coverage')
    return work, idx


def covariates(work,setting):
    if setting == 'S0':
        return np.empty((len(work),0),dtype=float)
    columns = [work.age.to_numpy(float), (work.gender.to_numpy(float)==2).astype(float),
               work.edu.to_numpy(float)]
    if setting == 'S2':
        g = work.group.to_numpy(int)
        columns += [(g==2).astype(float),(g==3).astype(float)]
    return np.column_stack(columns)


def cov_design(train,test):
    if train.shape[1] == 0:
        return np.ones((len(train),1)),np.ones((len(test),1))
    sc = StandardScaler().fit(train)
    return np.column_stack((np.ones(len(train)),sc.transform(train))),\
           np.column_stack((np.ones(len(test)),sc.transform(test)))


def ridge_predictions(xtr,xte,ctr,cte,ytr,alphas):
    """Same unpenalized nuisance/FWL ridge as the Yeo8 script; fit scaler on train."""
    C,V = cov_design(ctr,cte)
    pinv = np.linalg.pinv(C)
    base_coef = pinv@ytr
    scaler = StandardScaler().fit(xtr)
    A = scaler.transform(xtr); B = scaler.transform(xte)
    R = A-C@(pinv@A)
    Rt = B-V@(pinv@A)
    ry = ytr-C@base_coef
    eig,U = np.linalg.eigh(R.T@R)
    eig = np.maximum(eig,0)
    e = U.T@R.T@ry
    return V@base_coef[:,None] + (Rt@U)@(e[:,None]/(eig[:,None]+np.asarray(alphas)[None,:]))


def score(y, pred):
    return {'R2':float(r2_score(y,pred)),
            'MAE':float(mean_absolute_error(y,pred)),
            'RMSE':float(np.sqrt(np.mean((y-pred)**2)))}


def evaluate(x,work,representation,target,setting,args):
    y = work[target].to_numpy(float)
    groups = work.group.to_numpy(int)
    cov = covariates(work,setting)
    repeat_rows=[]
    alpha_rows=[]
    for rep in range(1,args.repeats+1):
        outer = list(StratifiedKFold(n_splits=args.folds,shuffle=True,
                     random_state=args.seed+rep-1).split(np.zeros(len(y)),groups))
        p0=np.full(len(y),np.nan);p1=np.full(len(y),np.nan)
        for fold,(tr,va) in enumerate(outer,1):
            C,V=cov_design(cov[tr],cov[va])
            p0[va]=V@np.linalg.lstsq(C,y[tr],rcond=None)[0]
            inner=list(StratifiedKFold(n_splits=args.inner_folds,shuffle=True,
                        random_state=args.seed+rep*100+fold)
                        .split(np.zeros(len(tr)),groups[tr]))
            sse=np.zeros(len(args.alphas),dtype=float)
            for itr,iva in inner:
                p=ridge_predictions(x[tr[itr]],x[tr[iva]],
                                    cov[tr[itr]],cov[tr[iva]],y[tr[itr]],args.alphas)
                sse+=np.square(y[tr[iva],None]-p).sum(axis=0)
            selected=int(np.argmin(sse))
            alpha=float(args.alphas[selected])
            p1[va]=ridge_predictions(x[tr],x[va],cov[tr],cov[va],y[tr],[alpha])[:,0]
            alpha_rows.append({'representation':representation,'target':target,'setting':setting,
                               'repeat':rep,'fold':fold,'alpha':alpha})
        if not np.isfinite(p0).all() or not np.isfinite(p1).all():
            raise AssertionError('Missing held-out prediction')
        a=score(y,p0);b=score(y,p1)
        row={'representation':representation,'target':target,'setting':setting,
             'repeat':rep,'n':len(y),'CN':int(sum(groups==1)),
             'SCD':int(sum(groups==2)),'MCI':int(sum(groups==3))}
        row.update({f'{m}_M0':v for m,v in a.items()})
        row.update({f'{m}_M1':v for m,v in b.items()})
        row['DeltaR2_M1_vs_M0']=b['R2']-a['R2']
        row['DeltaMAE_M1_vs_M0']=b['MAE']-a['MAE']
        row['DeltaRMSE_M1_vs_M0']=b['RMSE']-a['RMSE']
        repeat_rows.append(row)
    return repeat_rows,alpha_rows


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',type=Path,default=here/'Z.csv')
    parser.add_argument('--output',type=Path,default=here/'Ridge_Original66_vs_6D_ALL3_outputs')
    parser.add_argument('--targets',nargs='+',choices=TARGETS,default=list(TARGETS))
    parser.add_argument('--settings',nargs='+',choices=SETTINGS,default=list(SETTINGS))
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--inner-folds',type=int,default=5)
    parser.add_argument('--seed',type=int,default=20261121)
    parser.add_argument('--alphas',type=float,nargs='+',default=np.logspace(-2,10,25).tolist())
    args=parser.parse_args()
    args.alphas=np.asarray(args.alphas,dtype=float)
    if args.repeats<1 or args.folds<2 or args.inner_folds<2:
        raise ValueError('Invalid cross-validation settings')
    if (len(args.alphas)<2 or not np.isfinite(args.alphas).all() or
        np.any(args.alphas<=0) or np.any(np.diff(args.alphas)<=0)):
        raise ValueError('alphas must be increasing and positive')
    z,matrices,meta=read_inputs(args.input)
    out=args.output.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    save_csv(meta,out/'00_feature_definitions.csv')
    opts={k:(v.tolist() if isinstance(v,np.ndarray) else str(v) if isinstance(v,Path) else v)
          for k,v in vars(args).items()}
    (out/'00_run_metadata.json').write_text(json.dumps({'input_sha256':hash_file(args.input),
       'script_sha256':hash_file(Path(__file__).resolve()),'options':opts,
       'note':'Exploratory comparison without formal inference; no permutation or stability testing'},
       indent=2,ensure_ascii=False),encoding='utf-8')
    all_rows=[];tuning=[];samples=[]
    for tar in args.targets:
        work,indices=complete_cases(z,tar)
        samples.append({'target':tar,'n':len(indices),'CN':int(sum(work.group==1)),
                        'SCD':int(sum(work.group==2)),'MCI':int(sum(work.group==3))})
        for setting in args.settings:
            for rep in REPRESENTATIONS:
                print(f'[RUN] {rep} / {tar} / {setting}; n={len(indices)}',flush=True)
                rr,tt=evaluate(matrices[rep][indices],work,rep,tar,setting,args)
                all_rows.extend(rr);tuning.extend(tt)
                print(f'      median R2 M0={np.median([r["R2_M0"] for r in rr]):.4f}, '
                      f'M1={np.median([r["R2_M1"] for r in rr]):.4f}, '
                      f'median paired DeltaR2={np.median([r["DeltaR2_M1_vs_M0"] for r in rr]):+.5f}',
                      flush=True)
    save_csv(pd.DataFrame(samples),out/'00_sample_sizes.csv')
    results=pd.DataFrame(all_rows)
    save_csv(results,out/'01_all_repeats_paired_metrics.csv')
    save_csv(pd.DataFrame(tuning),out/'03_alpha_tuning_log.csv')
    summary=[]
    cols=('R2_M0','R2_M1','DeltaR2_M1_vs_M0','MAE_M0','MAE_M1',
          'DeltaMAE_M1_vs_M0','RMSE_M0','RMSE_M1')
    for (rep,tar,setting),p in results.groupby(['representation','target','setting'],sort=False):
        item={'representation':rep,'target':tar,'setting':setting,
              'n':int(p.n.iloc[0]),'n_repeats':len(p)}
        for c in cols:
            item[c+'_median']=float(p[c].median())
            item[c+'_q10']=float(p[c].quantile(.1))
            item[c+'_q90']=float(p[c].quantile(.9))
        summary.append(item)
    summary=pd.DataFrame(summary)
    save_csv(summary,out/'02_Original66_vs_6D_full_summary.csv')
    concise=summary[['representation','target','setting','n',
      'R2_M0_median','R2_M1_median','DeltaR2_M1_vs_M0_median',
      'DeltaR2_M1_vs_M0_q10','DeltaR2_M1_vs_M0_q90',
      'MAE_M0_median','MAE_M1_median','DeltaMAE_M1_vs_M0_median']]
    save_csv(concise,out/'02_Original66_vs_6D_compact.csv')
    print(f'\nDONE. Main table: {out / "02_Original66_vs_6D_compact.csv"}',flush=True)


if __name__=='__main__':
    main()
