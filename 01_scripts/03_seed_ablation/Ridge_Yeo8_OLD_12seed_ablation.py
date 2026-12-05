#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study part 2: OLD only, CN/SCD/MCI, 12 olfactory seed leave-one-out ablation.

Input (default: same directory as script):
  Z.csv ; FC_seed12_BNA246_Z.csv ; subregion_func_network_Yeo_updated.csv

Yeo8 = 12 anatomical seeds x 8 destination functional groups x 2 (positive and
negative) normative FC-Z summaries = 192 features.  Exclude the 16 features
whose SOURCE seed equals the ablated seed (not the same as excluding individual
BNA target ROIs).  FULL=192; -SEED=176. Identical participants and outer splits
for FULL, every -SEED model, and M0 clinical-only baseline.

Nested repeated stratified CV: 20x5 outer, 5-fold inner selects Ridge alpha
for each variant independently. Demographic covariates unpenalized; imaging
features standardized using training folds only. The existing full Yeo8 Ridge
model is reproduced without changing preprocessing or lambda selection.

Primary seed information loss:  R2_FULL - R2_NO_SEED (positive => removal hurts).
Complementary: MAE_NO_SEED - MAE_FULL (positive => removal hurts).
Repeated-CV split fractions and fixed OOF subject-bootstrap intervals are
DESCRIPTIVE, not independent replication, causal proof, or corrected p-values.
No seed-level inferential p-value / FDR is asserted. This is follow-up
exploration after outcome inspection; generalization requires new data.

Use --self-test for internal arithmetic and feature-group checks.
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

SEEDS = tuple(f'{r}_{side}' for r in ('AM','EC','HP','IN','OFC','Pri') for side in ('l','r'))
PATBIG = re.compile(r'^(AM|EC|HP|IN|OFC|Pir|Pri)_([lr])-(\d+)$', re.I)
SETTINGS = ('S0','S1','S2')
MODEL_FULL = 'FULL'
MODEL_BASE = 'M0'


def save_csv(df, path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read_ids(path):
    df=pd.read_csv(path,encoding='utf-8-sig',low_memory=False).dropna(how='all')
    df.columns=df.columns.str.strip()
    if 'participant_id' not in df:
        raise ValueError(f'{path}: missing participant_id')
    df['participant_id']=df.participant_id.astype('string').str.strip()
    if df.participant_id.isna().any() or df.participant_id.eq('').any() or df.participant_id.duplicated().any():
        raise ValueError(f'{path}: invalid participant_id')
    return df


def seed_name(region, side):
    reg=region.lower().replace('pir','pri')
    return {'am':'AM','ec':'EC','hp':'HP','in':'IN','ofc':'OFC','pri':'Pri'}[reg]+'_'+side.lower()


def load_data(args):
    z=read_ids(args.input66)
    required=('group','age','gender','edu','Old')
    if not set(required).issubset(z):
        raise ValueError(f'Z.csv missing {set(required)-set(z.columns)}')
    for c in required:
        z[c]=pd.to_numeric(z[c],errors='coerce')
    if z.group.isna().any() or not z.group.isin((1,2,3)).all():
        raise ValueError('group must be coded 1 CN, 2 SCD, 3 MCI')
    if not z.gender.dropna().isin((1,2)).all():
        raise ValueError('gender must be coded 1/2')
    brain=read_ids(args.input2952)
    ids=z.participant_id.astype(str).tolist()
    if len(brain)!=len(z) or set(brain.participant_id.astype(str))!=set(ids):
        raise ValueError('Fullbrain and Z.csv participant IDs differ')
    brain=brain.set_index('participant_id').loc[ids]
    if 'group' in brain and not np.array_equal(pd.to_numeric(brain.group).to_numpy(float),
                                                z.group.to_numpy(float)):
        raise ValueError('Group mismatch between CSVs')
    edges={}
    for c in brain.columns:
        m=PATBIG.fullmatch(str(c))
        if m is None: continue
        key=(seed_name(m.group(1),m.group(2)),int(m.group(3)))
        if key[1]<1 or key[1]>246 or key in edges:
            raise ValueError(f'Duplicate / invalid edge {c}')
        edges[key]=c
    if len(edges)!=2952:
        raise ValueError(f'Expected 2952 FC-Z columns, got {len(edges)}')
    ordered=[edges[(s,roi)] for s in SEEDS for roi in range(1,247)]
    raw=brain[ordered].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    if not np.isfinite(raw).all():raise ValueError('Missing / infinite fullbrain FC-Z values')
    atlas=pd.read_csv(args.network_map,encoding='utf-8-sig')
    atlas.columns=atlas.columns.str.strip()
    if not {'Label','Yeo_7network'}.issubset(atlas):
        raise ValueError('Network mapping requires Label and Yeo_7network')
    atlas=atlas[['Label','Yeo_7network']].copy()
    if atlas.isna().any().any():raise ValueError('Missing atlas network or ROI label')
    for c in atlas:
        x=pd.to_numeric(atlas[c],errors='raise').to_numpy(float)
        if not np.array_equal(x,x.astype(int)):raise ValueError(f'Noninteger atlas {c}')
        atlas[c]=x.astype(int)
    if len(atlas)!=246 or set(atlas.Label)!=set(range(1,247)) or atlas.Label.duplicated().any():
        raise ValueError('Atlas ROIs must be one-to-one 1..246')
    net=atlas.set_index('Label').loc[list(range(1,247)),'Yeo_7network'].to_numpy(int)
    if set(net)!=set(range(1,9)):
        raise ValueError('Yeo8 labels must be 1..7 and 8=subcortical')
    arr=raw.reshape((len(z),12,246))
    features=[];rows=[]
    for si,source in enumerate(SEEDS):
        for group in range(1,9):
            v=arr[:,si,net==group]
            if v.shape[1]<1:raise ValueError(f'Empty Yeo8 network {group}')
            for direction,summary in (('positive',np.maximum(v,0).mean(axis=1)),
                                      ('negative',np.maximum(-v,0).mean(axis=1))):
                name=f'{source}|N{group:02d}|{direction}'
                features.append(summary)
                rows.append({'feature':name,'seed':source,'Yeo8_network':group,
                             'direction':direction,'n_target_BNA_ROI':v.shape[1],
                             'zero_fraction':float(np.mean(summary==0))})
    X=np.column_stack(features)
    fmeta=pd.DataFrame(rows)
    validate_feature_groups(X,fmeta)
    keep=z.Old.notna() & z[['age','gender','edu']].notna().all(axis=1)
    work=z.loc[keep].reset_index(drop=True)
    indices=np.flatnonzero(keep)
    if set(work.group)!={1,2,3} or (work.group.value_counts()<10).any():
        raise ValueError('Insufficient Old complete cases in one diagnostic group')
    sample={'n_all_FCZ':len(z),'n_old_complete_cases':len(work),
            'CN':int((work.group==1).sum()),'SCD':int((work.group==2).sum()),
            'MCI':int((work.group==3).sum()),
            'fullbrain_Z_sd':float(raw.std()),
            'fraction_absZ_gt_1_96':float(np.mean(np.abs(raw)>1.96))}
    return work,X[indices],fmeta,pd.DataFrame({'BNA_ROI':np.arange(1,247),'Yeo8':net}),sample


def validate_feature_groups(X,meta):
    if X.shape[1]!=192 or len(meta)!=192 or not np.isfinite(X).all():
        raise ValueError('Yeo8 must be finite and exactly 192-dimensional')
    if set(meta.seed)!=set(SEEDS):raise ValueError('Unexpected seed IDs in Yeo8 feature names')
    for seed in SEEDS:
        block=meta.loc[meta.seed==seed]
        if len(block)!=16 or set(block.Yeo8_network)!=set(range(1,9)):
            raise ValueError(f'{seed} must have 16 channels (8 networks x 2 signs)')
        for n,part in block.groupby('Yeo8_network'):
            if set(part.direction)!=set(['positive','negative']):
                raise ValueError(f'{seed}, {n}: invalid directions')
    # Groups are disjoint and cover all 192, so each ablation has 176 columns.
    if meta.feature.duplicated().any():raise ValueError('Duplicated feature names')


def variants(meta):
    result={'FULL':np.arange(len(meta))}
    for seed in SEEDS:
        idx=np.flatnonzero(meta.seed.to_numpy()!=seed)
        if len(idx)!=176:raise AssertionError(f'{seed} ablation not 176 features')
        result[f'without_{seed}']=idx
    return result


def covariates(work,setting):
    if setting=='S0':return np.empty((len(work),0),float)
    cols=[work.age.to_numpy(float),(work.gender.to_numpy(float)==2).astype(float),
          work.edu.to_numpy(float)]
    if setting=='S2':
        d=work.group.to_numpy(int)
        cols.extend(((d==2).astype(float),(d==3).astype(float)))
    return np.column_stack(cols)


def designs(ct,cv):
    if ct.shape[1]==0:
        return np.ones((len(ct),1)),np.ones((len(cv),1))
    sc=StandardScaler().fit(ct)
    return np.column_stack((np.ones(len(ct)),sc.transform(ct))),\
           np.column_stack((np.ones(len(cv)),sc.transform(cv)))


def ridge_curve(A,B,ct,cv,y,alphas):
    """Exactly the Yeo8 first-stage pipeline: nuisance unpenalized, imaging L2."""
    C,V=designs(ct,cv)
    pinv=np.linalg.pinv(C)
    nuisance=pinv@y
    sc=StandardScaler().fit(A)
    At=sc.transform(A); Bv=sc.transform(B)
    R=At-C@(pinv@At)
    Rv=Bv-V@(pinv@At)
    yr=y-C@nuisance
    eig,U=np.linalg.eigh(R.T@R)
    eig=np.maximum(eig,0)
    coeff=(U.T@R.T)@yr
    Q=Rv@U
    return V@nuisance[:,None]+Q@(coeff[:,None]/(eig[:,None]+np.asarray(alphas)[None,:]))


def score(y,p):
    return {'R2':float(r2_score(y,p)),
            'MAE':float(mean_absolute_error(y,p)),
            'RMSE':float(np.sqrt(np.mean(np.square(y-p))))}


def main_cv(work,X,meta,setting,args):
    y=work.Old.to_numpy(float)
    diagnosis=work.group.to_numpy(int)
    cov=covariates(work,setting)
    subset=variants(meta)
    choices=['FULL',*[f'without_{s}' for s in SEEDS]]
    n=len(y)
    repeats=[];ablation_repeats=[];tuning=[];oof=[];diagnostic=[]
    t0=time.monotonic()
    for rep in range(1,args.repeats+1):
        pred={'M0':np.full(n,np.nan), **{name:np.full(n,np.nan) for name in choices}}
        outer=StratifiedKFold(n_splits=args.folds,shuffle=True,
                             random_state=args.seed+rep-1)
        for fold,(tr,va) in enumerate(outer.split(np.zeros(n),diagnosis),1):
            C,V=designs(cov[tr],cov[va])
            pred['M0'][va]=V@np.linalg.lstsq(C,y[tr],rcond=None)[0]
            inner=list(StratifiedKFold(n_splits=args.inner_folds,shuffle=True,
                                       random_state=args.seed+rep*100+fold)
                       .split(np.zeros(len(tr)),diagnosis[tr]))
            for vname in choices:
                cols=subset[vname]
                A=X[:,cols]
                sse=np.zeros(len(args.alphas),float)
                for itr,iva in inner:
                    predictions=ridge_curve(A[tr[itr]],A[tr[iva]],cov[tr[itr]],
                                            cov[tr[iva]],y[tr[itr]],args.alphas)
                    sse+=np.square(y[tr[iva],None]-predictions).sum(axis=0)
                aidx=int(np.argmin(sse))
                alpha=float(args.alphas[aidx])
                pred[vname][va]=ridge_curve(A[tr],A[va],cov[tr],cov[va],y[tr],
                                           [alpha])[:,0]
                tuning.append({'setting':setting,'repeat':rep,'fold':fold,
                               'model':vname,'n_features':len(cols),
                               'alpha':alpha,'alpha_index':aidx,
                               'alpha_min':int(aidx==0),
                               'alpha_max':int(aidx==len(args.alphas)-1),
                               'n_train':len(tr),'n_test':len(va)})
        if not all(np.isfinite(x).all() for x in pred.values()):
            raise AssertionError('Some subjects missing OOF predictions')
        scores={v:score(y,p) for v,p in pred.items()}
        s0=scores['M0'];sf=scores['FULL']
        repeats.append({'setting':setting,'repeat':rep,'n':n,
                        **{f'{k}_M0':v for k,v in s0.items()},
                        **{f'{k}_FULL':v for k,v in sf.items()},
                        'DeltaR2_FULL_minus_M0':sf['R2']-s0['R2'],
                        'DeltaMAE_M0_minus_FULL':s0['MAE']-sf['MAE']})
        for source in SEEDS:
            name=f'without_{source}'
            ss=scores[name]
            ablation_repeats.append({'setting':setting,'repeat':rep,
                 'seed':source,'n_removed_features':16,'n_retained_features':176,
                 'R2_FULL':sf['R2'],'R2_without':ss['R2'],
                 'importance_DeltaR2':sf['R2']-ss['R2'],
                 'MAE_FULL':sf['MAE'],'MAE_without':ss['MAE'],
                 'importance_DeltaMAE':ss['MAE']-sf['MAE'],
                 'RMSE_FULL':sf['RMSE'],'RMSE_without':ss['RMSE'],
                 'importance_DeltaRMSE':ss['RMSE']-sf['RMSE']})
            for group in (1,2,3):
                t=diagnosis==group
                yf=y[t]
                d_full=np.square(yf-pred['FULL'][t])
                d_no=np.square(yf-pred[name][t])
                diagnostic.append({'setting':setting,'repeat':rep,'seed':source,
                     'group':group,'n':int(t.sum()),
                     'MSE_gain_FULL_vs_without':float(d_no.mean()-d_full.mean()),
                     'MAE_gain_FULL_vs_without':float(np.abs(yf-pred[name][t]).mean()-
                                                      np.abs(yf-pred['FULL'][t]).mean())})
        if args.save_oof:
            for i in range(n):
                oof.append({'setting':setting,'repeat':rep,
                            'participant_id':str(work.participant_id.iloc[i]),
                            'group':int(diagnosis[i]),'y_true':float(y[i]),
                            'pred_M0':float(pred['M0'][i]),
                            'pred_FULL':float(pred['FULL'][i]),
                            **{f'pred_without_{s}':float(pred[f'without_{s}'][i]) for s in SEEDS}})
        if rep==1 or rep==args.repeats or rep%max(1,args.repeats//5)==0:
            largest=sorted((row for row in ablation_repeats if row['repeat']==rep),
                           key=lambda v:v['importance_DeltaR2'],reverse=True)[:3]
            print(f' [{setting}] {rep}/{args.repeats} repeats | '
                  f'R2_FULL={sf["R2"]:+.5f}, ΔR2_FULL-M0={sf["R2"]-s0["R2"]:+.5f}; '
                  f'largest drop: '+', '.join(f'{a["seed"]}={a["importance_DeltaR2"]:+.4f}' for a in largest)
                  +f' | {time.monotonic()-t0:.1f}s',flush=True)
    if not args.save_oof:
        oof=pd.DataFrame(columns=['setting','repeat','participant_id','group','y_true',
                                  'pred_M0','pred_FULL',
                                  *[f'pred_without_{s}' for s in SEEDS]])
    return (pd.DataFrame(repeats),pd.DataFrame(ablation_repeats),
            pd.DataFrame(tuning),pd.DataFrame(oof),pd.DataFrame(diagnostic))


def summarize(results,args):
    r,drop,tuning,oof,group_diag=results
    full=[]
    for setting,part in r.groupby('setting',sort=False):
        row={'setting':setting,'n_repeats':len(part),'n':int(part.n.iloc[0])}
        for name in ('R2_M0','R2_FULL','MAE_M0','MAE_FULL',
                     'DeltaR2_FULL_minus_M0','DeltaMAE_M0_minus_FULL'):
            a=part[name].to_numpy(float)
            for suff,val in (('median',np.median(a)),('mean',np.mean(a)),
                             ('q10',np.quantile(a,.1)),('q90',np.quantile(a,.9))):
                row[f'{name}_{suff}']=float(val)
            if name.startswith('Delta'):
                row[f'{name}_positive_count']=int((a>0).sum())
                row[f'{name}_positive_fraction']=float((a>0).mean())
        full.append(row)
    seed_rows=[]
    for (setting,seed),part in drop.groupby(['setting','seed'],sort=False):
        row={'setting':setting,'seed':seed,'n_repeats':len(part),
             'n_removed_features':16,'n_remaining_features':176}
        for name in ('R2_FULL','R2_without','importance_DeltaR2','MAE_FULL',
                     'MAE_without','importance_DeltaMAE','importance_DeltaRMSE'):
            a=part[name].to_numpy(float)
            for suff,val in (('median',np.median(a)),('mean',np.mean(a)),
                             ('q10',np.quantile(a,.1)),('q90',np.quantile(a,.9))):
                row[f'{name}_{suff}']=float(val)
            if name.startswith('importance_'):
                row[name+'_positive_count']=int(np.sum(a>0))
                row[name+'_positive_fraction']=float(np.mean(a>0))
        seed_rows.append(row)
    seed_df=pd.DataFrame(seed_rows).sort_values(['setting','importance_DeltaR2_median'],
                                                ascending=[True,False])
    tuning_df=[]
    for (setting,variant),d in tuning.groupby(['setting','model'],sort=False):
        tuning_df.append({'setting':setting,'model':variant,'n_fits':len(d),
             'alpha_median':float(d.alpha.median()),
             'alpha_q10':float(d.alpha.quantile(.1)),
             'alpha_q90':float(d.alpha.quantile(.9)),
             'alpha_min_fraction':float(d.alpha_min.mean()),
             'alpha_max_fraction':float(d.alpha_max.mean())})
    diagnostics=[]
    for (setting,seed,group),d in group_diag.groupby(['setting','seed','group'],sort=False):
        diagnostics.append({'setting':setting,'seed':seed,'group':int(group),
             'n':int(d.n.iloc[0]),'n_repeats':len(d),
             'MSE_gain_median':float(d.MSE_gain_FULL_vs_without.median()),
             'MSE_gain_positive_fraction':float((d.MSE_gain_FULL_vs_without>0).mean()),
             'MAE_gain_median':float(d.MAE_gain_FULL_vs_without.median())})
    return pd.DataFrame(full),seed_df,pd.DataFrame(tuning_df),pd.DataFrame(diagnostics)


def bootstrap_fixed_oof(oof,nb,seed):
    """Bootstrap participants' *mean repeated OOF predictions*, without retraining.

    Not a complete pipeline bootstrap and not a corrected inferential test.
    """
    if oof.empty:return pd.DataFrame(),pd.DataFrame()
    cols=['pred_M0','pred_FULL',*[f'pred_without_{s}' for s in SEEDS]]
    all_means=[];out=[]
    for setting,block in oof.groupby('setting',sort=False):
        agg={v:'mean' for v in cols};agg['y_true']='first'
        avg=block.groupby(['participant_id','group'],sort=False,as_index=False).agg(agg)
        avg.insert(0,'setting',setting)
        all_means.append(avg)
        y=avg.y_true.to_numpy(float)
        g=avg.group.to_numpy(int)
        strata=[np.flatnonzero(g==k) for k in (1,2,3)]
        full=avg.pred_FULL.to_numpy(float)
        m0=avg.pred_M0.to_numpy(float)
        rng=np.random.default_rng(seed+SETTINGS.index(setting)*1009)
        # same bootstrap draws are reused for ALL 12 seeds (paired)
        draws=np.empty((nb,len(y)),np.int32)
        for i in range(nb):
            draws[i]=np.concatenate([rng.choice(a,size=len(a),replace=True) for a in strata])
        # draw-wise total sum of squares, per-sample R2 difference has common denominator
        yy=y[draws]
        den=np.square(yy-yy.mean(axis=1,keepdims=True)).sum(axis=1)
        if np.any(den<1e-12):raise ValueError('Degenerate bootstrap outcome variance')
        err_f=np.square(yy-full[draws]).sum(axis=1)
        err_0=np.square(yy-m0[draws]).sum(axis=1)
        u=(err_0-err_f)/den
        out.append({'setting':setting,'seed':'FULL_vs_M0','n_subjects':len(y),
                    'n_bootstrap':nb,'observed_importance':float(score(y,full)['R2']-score(y,m0)['R2']),
                    'bootstrap_q025':float(np.quantile(u,.025)),
                    'bootstrap_q975':float(np.quantile(u,.975)),
                    'bootstrap_positive_fraction':float(np.mean(u>0)),
                    'interpretation':'descriptive fixed-OOF bootstrap; not retrained model CI'})
        for s in SEEDS:
            without=avg[f'pred_without_{s}'].to_numpy(float)
            err_w=np.square(yy-without[draws]).sum(axis=1)
            ds=(err_w-err_f)/den
            out.append({'setting':setting,'seed':s,'n_subjects':len(y),
                    'n_bootstrap':nb,'observed_importance':float(score(y,full)['R2']-score(y,without)['R2']),
                    'bootstrap_q025':float(np.quantile(ds,.025)),
                    'bootstrap_q975':float(np.quantile(ds,.975)),
                    'bootstrap_positive_fraction':float(np.mean(ds>0)),
                    'interpretation':'descriptive fixed-OOF bootstrap; not retrained model CI'})
    return pd.DataFrame(out),pd.concat(all_means,ignore_index=True)


def plot_seed_importance(seed_df,path,setting='S2'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    part=seed_df.loc[seed_df.setting==setting].sort_values('importance_DeltaR2_median')
    if part.empty:return
    names=part.seed.to_list()
    x=part.importance_DeltaR2_median.to_numpy(float)
    low=x-part.importance_DeltaR2_q10.to_numpy(float)
    high=part.importance_DeltaR2_q90.to_numpy(float)-x
    fig,ax=plt.subplots(figsize=(8.5,6))
    ax.barh(names,x)
    ax.errorbar(x,np.arange(len(x)),xerr=np.vstack([np.maximum(0,low),np.maximum(0,high)]),
                fmt='none',capsize=3,ecolor='black',elinewidth=0.8)
    ax.axvline(0,color='gray',linewidth=1)
    ax.set_xlabel('OOF R² (full 192) minus OOF R² (without seed)')
    ax.set_title(f'OLD, CN+SCD+MCI, {setting}: 12-seed ablation\nMedian and 10th–90th percentile across CV repeats')
    fig.tight_layout()
    fig.savefig(path,dpi=190)
    plt.close(fig)


def parser():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input66',type=Path,default=here/'Z.csv')
    p.add_argument('--input2952',type=Path,default=here/'FC_seed12_BNA246_Z.csv')
    p.add_argument('--network-map',type=Path,default=here/'subregion_func_network_Yeo_updated.csv')
    p.add_argument('--output',type=Path,default=here/'Ridge_Yeo8_OLD_12seed_ablation_outputs')
    p.add_argument('--settings',nargs='+',choices=SETTINGS,default=['S2'],
                   help='S2 primary (age/sex/edu/diagnosis); optionally S0/S1 sensitivity')
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=20261121)
    p.add_argument('--alphas',nargs='+',type=float,default=np.logspace(-2,10,25).tolist())
    p.add_argument('--bootstrap',type=int,default=2000,
                   help='Descriptive fixed OOF subject bootstrap, NOT formal p values; 0 turns off')
    p.add_argument('--no-save-oof',dest='save_oof',action='store_false',
                   help='Skip full OOF predictions; disables bootstrap')
    p.set_defaults(save_oof=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--self-test',action='store_true')
    return p.parse_args()


def self_test():
    rng=np.random.default_rng(1309)
    X=rng.normal(size=(75,192));y=rng.normal(size=75)
    cov=rng.normal(size=(75,5))
    meta=pd.DataFrame([{'feature':f'{s}|N{net:02d}|{direction}',
                        'seed':s,'Yeo8_network':net,'direction':direction}
                       for s in SEEDS for net in range(1,9) for direction in ('positive','negative')])
    validate_feature_groups(X,meta)
    groups=variants(meta)
    assert set(groups)=={'FULL',*[f'without_{s}' for s in SEEDS]}
    assert all(len(v)==176 for k,v in groups.items() if k!='FULL')
    for s in SEEDS:
        remain=meta.iloc[groups[f'without_{s}']]
        assert (remain.seed!=s).all()
    # Match previous partially-penalized Ridge implementation and block normal eq.
    tr=np.arange(58);va=np.arange(58,75)
    alphas=[.1,1,10,100]
    C,V=designs(cov[tr],cov[va])
    sc=StandardScaler().fit(X[tr]);B=sc.transform(X[va])
    lhs=np.column_stack([C,sc.transform(X[tr])]); rhs=np.column_stack([V,B])
    actual=ridge_curve(X[tr],X[va],cov[tr],cov[va],y[tr],alphas)
    for i,a in enumerate(alphas):
        penalty=np.diag(np.r_[np.zeros(C.shape[1]),np.full(192,float(a))])
        # Stable least squares via augmented representation, not normal eq with huge condition number
        M=np.vstack([lhs,np.diag(np.sqrt(np.diag(penalty)))])
        yy=np.r_[y[tr],np.zeros(M.shape[1])]
        b=np.linalg.lstsq(M,yy,rcond=None)[0]
        if np.max(np.abs(actual[:,i]-rhs@b))>1e-7:
            raise AssertionError(f'Ridge FWL mismatch alpha={a}')
    print('PASS: all 12 disjoint 16-feature seed masks, 176-feature ablations, FWL Ridge numerical identity')


def run():
    args=parser()
    if args.self_test:return self_test()
    if min(args.folds,args.inner_folds)<2 or args.repeats<1 or args.bootstrap<0:
        raise ValueError('Invalid CV/bootstrap settings')
    alpha=np.asarray(args.alphas,float)
    if len(alpha)<2 or not np.isfinite(alpha).all() or np.any(alpha<=0) or np.any(np.diff(alpha)<=0):
        raise ValueError('Ridge alphas must be strictly increasing positive finite numbers')
    args.alphas=alpha
    for f in (args.input66,args.input2952,args.network_map):
        if not f.is_file():raise FileNotFoundError(f)
    work,X,feature_meta,roi_map,sample=load_data(args)
    if (work.group.value_counts()<max(args.folds,args.inner_folds)).any():
        raise ValueError('At least one group too small for stratified CV')
    if sample['fullbrain_Z_sd']<.6 and sample['fraction_absZ_gt_1_96']<.001:
        warnings.warn('Unexpectedly narrow wholebrain FC-Z distribution')
    output=args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    hashes={f.name:digest(f) for f in (args.input66,args.input2952,args.network_map)}
    hashes['script']=digest(Path(__file__).resolve())
    options={'settings':list(args.settings),'repeats':args.repeats,'folds':args.folds,
             'inner_folds':args.inner_folds,'seed':args.seed,'alphas':alpha.tolist(),
             'bootstrap':args.bootstrap,'save_oof':args.save_oof}
    mp=output/'00_run_metadata.json'
    if mp.is_file():
        old=json.loads(mp.read_text(encoding='utf-8'))
        if old['hashes']!=hashes or old['options']!=options:
            raise ValueError('Output folder belongs to a different script/data/settings; use new --output')
        if not args.resume:
            raise ValueError('Output folder exists; use --resume')
    else:
        mp.write_text(json.dumps({'hashes':hashes,'options':options,'sample':sample,
           'scientific_notes':[
           'S2 primary. S0 no covariates, S1 age/sex/education, S2 adds diagnosis.',
           'Full and all seed drop models use exact same outer CV test sets. All alpha parameters are separately tuned in inner CV.',
           'Ablated seed is the SOURCE ROI with sixteen positive/negative Yeo8 network summaries removed.',
           'Ablation is predictive reliance and cannot infer causality or independent importance.',
           'This follow-up OLD focus is outcome-informed exploration; independent validation is needed.',
           'Quantiles across CV repeats and fixed OOF bootstrap are descriptive, not corrected significance tests.',
           'Upstream normative FC-Z must have been generated without CN in-sample optimism; cannot be audited from these 3 inputs.'
           ]},ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(feature_meta,output/'00_Yeo8_feature_seed_mapping.csv')
    save_csv(roi_map,output/'00_BNA246_Yeo8_mapping.csv')
    save_csv(pd.DataFrame([sample]),output/'00_sample_sizes.csv')
    tasks=[]
    for setting in args.settings:
        folder=output/'tasks'
        required=[folder/f'{setting}__{suffix}.csv' for suffix in
                  ('repeat_full','repeat_ablation','fold_alpha','OOF_wide','diagnosis_diagnostics')]
        if required[0].is_file():
            if not args.resume:raise ValueError(f'{required[0]} already exists')
            if not all(q.is_file() for q in required):
                raise ValueError(f'Partial output {setting}. Remove this settings task files and resume.')
            z=pd.read_csv(required[0])
            if len(z)!=args.repeats or set(z.repeat)!=set(range(1,args.repeats+1)):
                raise ValueError(f'Incomplete {setting} task results')
            print(f'[RESUME SKIP] {setting}',flush=True)
        else:
            print(f'[RUN] OLD / all three groups / Yeo8 / {setting} / '
                  f'n={len(work)} / 12 seed ablations',flush=True)
            data=main_cv(work,X,feature_meta,setting,args)
            for df,path in zip(data,required):
                # Empty OOF is intentionally written if --no-save-oof.
                save_csv(df,path)
            print(f'[DONE] {setting}',flush=True)
        tasks.append(required)
    results=tuple(pd.concat([pd.read_csv(entry[i],dtype={'participant_id':'string'} if i==3 else None)
                           for entry in tasks],ignore_index=True) for i in range(5))
    repeats,ablation,tuning,oof,group_diag=results
    fullsummary,seedsummary,tuning_summary,group_summary=summarize(results,args)
    save_csv(repeats,output/'01_full_model_vs_clinical_baseline_per_repeat.csv')
    save_csv(ablation,output/'02_seed_ablation_per_repeat.csv')
    save_csv(fullsummary,output/'03_full_model_baseline_summary.csv')
    save_csv(seedsummary,output/'03_seed_importance_ranked.csv')
    save_csv(tuning,output/'04_all_alpha_per_fold.csv')
    save_csv(tuning_summary,output/'04_alpha_stability_summary.csv')
    save_csv(group_summary,output/'05_diagnosis_subgroup_diagnostics.csv')
    if args.bootstrap and args.save_oof:
        boot,avg=bootstrap_fixed_oof(oof,args.bootstrap,args.seed+1309)
        save_csv(boot,output/'06_fixed_OOF_bootstrap_descriptive.csv')
        save_csv(avg,output/'06_participant_mean_OOF_predictions.csv')
    for s in args.settings:
        plot_seed_importance(seedsummary,output/f'07_seed_importance_{s}.png',s)
    print('\nCOMPLETE. Primary: 03_seed_importance_ranked.csv; '
          'paired: 02_seed_ablation_per_repeat.csv; '
          'stability: 04_alpha_stability_summary.csv, 06_fixed_OOF_bootstrap_descriptive.csv',
          flush=True)


if __name__=='__main__':
    run()
