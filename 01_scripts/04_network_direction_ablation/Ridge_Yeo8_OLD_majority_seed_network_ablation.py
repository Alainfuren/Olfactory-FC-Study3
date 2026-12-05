#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Study part 3: Stage-2 S2 positive + majority-consistent seeds -> Yeo8 networks.

Standalone continuation of Ridge_Yeo8_OLD_12seed_ablation.py. All data
construction, FWL Ridge, CV splits, and tuning are unchanged.

Stage-2 seed selection (fixed before network ablation): S2 median
DeltaR2 = R2_FULL - R2_without_seed must be > 0, AND strictly more than
half of the 20 repeats must show DeltaR2 > 0 (at least 11/20).
No MAE gate or top-k cap. This majority threshold is a transparent
EXPLORATORY consistency criterion, NOT a statistical significance test.

Layer 1: for each selected source seed and each of N01-N08, remove BOTH
positive/negative deviation summaries (192 vs 190 features).
Layer 2 (unchanged exploratory rule): within each seed select up to two S2
networks with median DeltaR2>0, fraction-positive >= 0.60 and median
DeltaMAE>0. Ablate each direction individually (192 vs 191 features).
S0/S1 use the SAME seeds and S2-chosen networks without reselection.

Importance estimates are exploratory predictive reliance, not significance,
causality, or independent external validation. Repeated-CV summaries and
fixed-OOF subject bootstrap are descriptive only.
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



NETWORK_NAMES = {1:'Visual',2:'Somatomotor',3:'Dorsal Attention',
                 4:'Ventral Attention',5:'Limbic',6:'Frontoparietal',
                 7:'Default',8:'Subcortical'}


def canonical_settings(items):
    result=['S2']
    result.extend(s for s in ('S0','S1') if s in items)
    return result


def pick_positive_seeds(rank_path, meta_path, paths, args):
    """Hard provenance / CV checks before using S2 seed-ranking information."""
    if not rank_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError('Stage-2 needs 03_seed_importance_ranked.csv and 00_run_metadata.json; '
                                'set --stage2-output to its actual results directory.')
    previous=json.loads(meta_path.read_text(encoding='utf-8'))
    for p in paths:
        if p.name not in previous['hashes'] or digest(p)!=previous['hashes'][p.name]:
            raise ValueError(f'Stage-2 and current data hash differ: {p}. Use identical inputs!')
    options=previous['options']
    if 'S2' not in options['settings']:
        raise ValueError('Stage-2 outputs must include S2: ranking is defined on S2 only.')
    current={'repeats':args.repeats,'folds':args.folds,'inner_folds':args.inner_folds,'seed':args.seed}
    for key,value in current.items():
        if options[key]!=value and not args.allow_test_cv_change:
            raise ValueError(f'{key} differs from stage 2 ({value} versus {options[key]}). '
                             'Keep identical CV, or use --allow-test-cv-change for SMOKE TEST ONLY.')
    prev_alpha=np.asarray(options['alphas'],float)
    if (len(prev_alpha)!=len(args.alphas) or
            not np.allclose(prev_alpha,args.alphas,rtol=1e-13,atol=0)):
        if not args.allow_test_cv_change:
            raise ValueError('Alpha search grid differs from stage 2.')
    rank=pd.read_csv(rank_path,encoding='utf-8-sig')
    required={'setting','seed','n_repeats','importance_DeltaR2_median',
              'importance_DeltaR2_positive_count','importance_DeltaR2_positive_fraction',
              'importance_DeltaMAE_median'}
    if not required.issubset(rank):raise ValueError('Stage-2 rank CSV missing required columns')
    s2=rank.loc[rank.setting=='S2'].copy()
    if len(s2)!=12 or set(s2.seed)!=set(SEEDS):
        raise ValueError('Stage-2 S2 ranking must have exactly the original 12 seed records.')
    # Strictly > half, e.g. 11 or more positive repeats out of 20.
    # Used ONLY as a descriptive exploratory screen, not as a p-value.
    if s2.seed.duplicated().any():
        raise ValueError('Duplicate seeds in S2 ranking')
    values=pd.to_numeric(s2['importance_DeltaR2_median'],errors='raise').to_numpy(float)
    nrep=pd.to_numeric(s2['n_repeats'],errors='raise').to_numpy(float)
    count=pd.to_numeric(s2['importance_DeltaR2_positive_count'],errors='raise').to_numpy(float)
    fraction=pd.to_numeric(s2['importance_DeltaR2_positive_fraction'],errors='raise').to_numpy(float)
    if not (np.isfinite(values).all() and np.isfinite(nrep).all() and
            np.isfinite(count).all() and np.isfinite(fraction).all()):
        raise ValueError('Nonfinite S2 selection metrics')
    if (np.any(nrep != int(options['repeats'])) or np.any(count != np.floor(count)) or
            np.any(count < 0) or np.any(count > nrep) or
            np.any(np.abs(fraction - count / nrep) > 1e-8)):
        raise ValueError('S2 ranking has inconsistent n_repeats / positive_count / fraction')
    s2['median_positive'] = values > 0
    s2['majority_positive'] = count > nrep / 2
    s2['eligible'] = s2['median_positive'] & s2['majority_positive']
    eligible=s2.loc[s2.eligible].sort_values(['importance_DeltaR2_median','seed'],
                                            ascending=[False,True])
    if eligible.empty:
        raise ValueError('No seeds meet BOTH S2 median DeltaR2>0 and positive count > half.')
    chosen=tuple(eligible.seed.astype(str))
    s2['selected_for_stage3']=s2.seed.isin(chosen)
    s2['selection_rule']=(
        'S2 median (R2_FULL - R2_without_seed)>0 AND positive_count > n_repeats/2; '
        'no MAE cutoff or top-k restriction; exploratory only')
    s2['selection_rank']=np.nan
    s2.loc[eligible.index,'selection_rank']=np.arange(1,len(eligible)+1)
    return chosen,s2,previous


def level1_variants(meta,seeds):
    allcols=np.arange(len(meta))
    result={'FULL':{'idx':allcols,'seed':'FULL','network':0,'direction':'both',
                    'network_name':'All networks','n_removed':0}}
    for seed in seeds:
        for network in range(1,9):
            keep=~((meta.seed.to_numpy()==seed)&
                   (meta.Yeo8_network.to_numpy(int)==network))
            col=allcols[keep]
            if len(col)!=190:raise AssertionError('Network ablation must remove exactly 2 dimensions')
            name=f'without_{seed}_N{network:02d}_both'
            result[name]={'idx':col,'seed':seed,'network':network,'direction':'both',
                          'network_name':NETWORK_NAMES[network],'n_removed':2}
    return result


def level2_variants(meta,selected):
    allcols=np.arange(len(meta))
    result={}
    for _,row in selected.iterrows():
        seed=str(row.seed); network=int(row.network)
        for direction in ('positive','negative'):
            mask=~((meta.seed.to_numpy()==seed)&
                   (meta.Yeo8_network.to_numpy(int)==network)&
                   (meta.direction.to_numpy()==direction))
            col=allcols[mask]
            if len(col)!=191:raise AssertionError('Direction ablation must remove exactly 1 dimension')
            name=f'without_{seed}_N{network:02d}_{direction}'
            result[name]={'idx':col,'seed':seed,'network':network,'direction':direction,
                          'network_name':NETWORK_NAMES[network],'n_removed':1}
    return result


def get_predictions_from_oof(oof,work,repeats):
    """Rebuild FULL predictions in matching row order, verifying ID and target."""
    ordered=[]
    ids=work.participant_id.astype(str).to_numpy()
    y=work.Old.to_numpy(float)
    for rep in range(1,repeats+1):
        d=oof.loc[oof.repeat==rep].copy()
        if len(d)!=len(work) or d.participant_id.astype(str).duplicated().any():
            raise ValueError(f'OOF incomplete or duplicated in repeat {rep}')
        d=d.set_index('participant_id').loc[ids]
        if not np.allclose(d.y_true.to_numpy(float),y,atol=1e-10,rtol=0):
            raise ValueError('OOF participant/target alignment differs from current data')
        ordered.append(d.pred_FULL.to_numpy(float))
    return np.vstack(ordered)


def stage2_full_audit(stage2_dir,setting,current_oof,work,args):
    oldfile=stage2_dir/'tasks'/f'{setting}__OOF_wide.csv'
    if not oldfile.is_file():
        raise FileNotFoundError(f'{oldfile}: original OOF is required to prove matching FULL model.')
    past=pd.read_csv(oldfile,dtype={'participant_id':'string'})
    if not args.allow_test_cv_change:
        previous=get_predictions_from_oof(past,work,args.repeats)
        now=get_predictions_from_oof(current_oof,work,args.repeats)
        maxdiff=float(np.max(np.abs(previous-now)))
        if maxdiff>2e-8:
            raise ValueError(f'Stage-3 FULL differs from stage-2 FULL in {setting}: {maxdiff:.4g}')
        return {'setting':setting,'n_predictions_compared':int(now.size),
                'max_absolute_prediction_diff':maxdiff,'passed':True}
    return {'setting':setting,'n_predictions_compared':0,
            'max_absolute_prediction_diff':np.nan,'passed':'TEST MODE: not checked'}


def run_layer(work,X,setting,layer,varinfo,args,base_oof=None):
    """Strictly paired nested CV; direction layer reuses the level-1 FULL predictions."""
    y=work.Old.to_numpy(float)
    diagnosis=work.group.to_numpy(int)
    cov=covariates(work,setting)
    n=len(y);repeat_rows=[];tuning_rows=[];oof_rows=[];diagnostics=[]
    if layer==1:
        choices=list(varinfo)
        if not choices or choices[0]!='FULL':raise AssertionError('Layer 1 FULL missing')
    else:
        choices=list(varinfo)
        if base_oof is None:raise ValueError('Layer 2 needs exact level-1 FULL OOF.')
        full_by_repeat=get_predictions_from_oof(base_oof,work,args.repeats)
    xvariants={key:X[:,inf['idx']] for key,inf in varinfo.items()}
    timer=time.monotonic()
    for rep in range(1,args.repeats+1):
        pred={name:np.full(n,np.nan) for name in choices}
        if layer==2:pred['FULL']=full_by_repeat[rep-1]
        outer=StratifiedKFold(n_splits=args.folds,shuffle=True,
                             random_state=args.seed+rep-1)
        for fold,(tr,va) in enumerate(outer.split(np.zeros(n),diagnosis),1):
            inner=list(StratifiedKFold(n_splits=args.inner_folds,shuffle=True,
                                      random_state=args.seed+rep*100+fold)
                       .split(np.zeros(len(tr)),diagnosis[tr]))
            for name in choices:
                A=xvariants[name]
                sse=np.zeros(len(args.alphas),float)
                for itr,iva in inner:
                    p=ridge_curve(A[tr[itr]],A[tr[iva]],cov[tr[itr]],
                                  cov[tr[iva]],y[tr[itr]],args.alphas)
                    sse+=np.square(y[tr[iva],None]-p).sum(axis=0)
                aidx=int(np.argmin(sse))
                alpha=float(args.alphas[aidx])
                pred[name][va]=ridge_curve(A[tr],A[va],cov[tr],cov[va],
                                           y[tr],[alpha])[:,0]
                info=varinfo[name]
                tuning_rows.append({'setting':setting,'level':layer,'repeat':rep,'fold':fold,
                                    'model':name,'seed':info['seed'],'network':info['network'],
                                    'direction':info['direction'],'n_features':len(info['idx']),
                                    'alpha':alpha,'alpha_index':aidx,
                                    'alpha_min':int(aidx==0),
                                    'alpha_max':int(aidx==len(args.alphas)-1)})
        if any(not np.isfinite(v).all() for v in pred.values()):
            raise ValueError(f'Missing OOF prediction at level {layer}, setting {setting}, repeat {rep}')
        full=score(y,pred['FULL'])
        if layer==1:
            repeat_rows.append({'setting':setting,'level':layer,'repeat':rep,
                                'model':'FULL','seed':'FULL','network':0,
                                'network_name':'All networks','direction':'both',
                                'n_removed':0,'n_remaining':192,
                                'R2_FULL':full['R2'],'R2_without':full['R2'],
                                'importance_DeltaR2':0.,'MAE_FULL':full['MAE'],
                                'MAE_without':full['MAE'],'importance_DeltaMAE':0.,
                                'RMSE_FULL':full['RMSE'],'RMSE_without':full['RMSE'],
                                'importance_DeltaRMSE':0.})
        for name in choices:
            if name=='FULL':continue
            ss=score(y,pred[name]);info=varinfo[name]
            repeat_rows.append({'setting':setting,'level':layer,'repeat':rep,
                  'model':name,'seed':info['seed'],'network':info['network'],
                  'network_name':info['network_name'],'direction':info['direction'],
                  'n_removed':info['n_removed'],'n_remaining':len(info['idx']),
                  'R2_FULL':full['R2'],'R2_without':ss['R2'],
                  'importance_DeltaR2':full['R2']-ss['R2'],
                  'MAE_FULL':full['MAE'],'MAE_without':ss['MAE'],
                  'importance_DeltaMAE':ss['MAE']-full['MAE'],
                  'RMSE_FULL':full['RMSE'],'RMSE_without':ss['RMSE'],
                  'importance_DeltaRMSE':ss['RMSE']-full['RMSE']})
            for group in (1,2,3):
                mask=diagnosis==group
                diagnostics.append({'setting':setting,'level':layer,'repeat':rep,
                   'seed':info['seed'],'network':info['network'],
                   'network_name':info['network_name'],'direction':info['direction'],
                   'group':group,'n':int(mask.sum()),
                   'MSE_gain':float(np.square(y[mask]-pred[name][mask]).mean()-
                                    np.square(y[mask]-pred['FULL'][mask]).mean()),
                   'MAE_gain':float(np.abs(y[mask]-pred[name][mask]).mean()-
                                    np.abs(y[mask]-pred['FULL'][mask]).mean())})
        for i in range(n):
            oof_rows.append({'setting':setting,'level':layer,'repeat':rep,
               'participant_id':str(work.participant_id.iloc[i]),
               'group':int(diagnosis[i]),'y_true':float(y[i]),
               'pred_FULL':float(pred['FULL'][i]),
               **{f'pred_{name}':float(pred[name][i]) for name in choices if name!='FULL'}})
        if rep==1 or rep%max(1,args.repeats//5)==0 or rep==args.repeats:
            top=sorted((r for r in repeat_rows if r['repeat']==rep and r['model']!='FULL'),
                       key=lambda r:r['importance_DeltaR2'],reverse=True)[:2]
            print(f'  [{setting} L{layer}] {rep}/{args.repeats} repeat; FULL R2={full["R2"]:+.5f}; '
                  +'top drops: '+', '.join(f'{r["model"]}={r["importance_DeltaR2"]:+.4f}'
                                         for r in top)+f'; {time.monotonic()-timer:.1f}s',flush=True)
    return (pd.DataFrame(repeat_rows),pd.DataFrame(tuning_rows),
            pd.DataFrame(oof_rows),pd.DataFrame(diagnostics))


def summarize_repeats(data):
    columns=['importance_DeltaR2','importance_DeltaMAE','importance_DeltaRMSE',
             'R2_FULL','R2_without','MAE_FULL','MAE_without']
    output=[]
    groupcols=['setting','level','model','seed','network','network_name','direction','n_removed','n_remaining']
    for key,sub in data.groupby(groupcols,sort=False,dropna=False):
        row=dict(zip(groupcols,key));row['n_repeats']=len(sub)
        for c in columns:
            vals=sub[c].to_numpy(float)
            row[f'{c}_median']=float(np.median(vals))
            row[f'{c}_mean']=float(np.mean(vals))
            row[f'{c}_q10']=float(np.quantile(vals,.1))
            row[f'{c}_q90']=float(np.quantile(vals,.9))
            if c.startswith('importance_'):
                row[f'{c}_positive_count']=int((vals>0).sum())
                row[f'{c}_positive_fraction']=float((vals>0).mean())
        output.append(row)
    result=pd.DataFrame(output)
    return result.sort_values(['setting','seed','importance_DeltaR2_median'],
                              ascending=[True,True,False]).reset_index(drop=True)


def pick_networks(s2_summary,seeds,args):
    out=[]
    eligible_by_seed={}
    for source in seeds:
        allnet=s2_summary[(s2_summary.setting=='S2')&
                          (s2_summary.seed==source)&
                          (s2_summary.direction=='both')].copy()
        if len(allnet)!=8:raise ValueError(f'{source} should have exactly 8 Yeo8 networks')
        allnet=allnet.sort_values(['importance_DeltaR2_median','network'],
                                ascending=[False,True]).reset_index(drop=True)
        allnet['S2_rank']=np.arange(1,len(allnet)+1)
        ok=(allnet.importance_DeltaR2_median>0)&\
           (allnet.importance_DeltaR2_positive_fraction>=args.network_min_fraction-1e-12)&\
           (allnet.importance_DeltaMAE_median>0)
        allnet['eligible_for_direction']=ok
        chosen=allnet.loc[ok].head(args.top_networks)
        eligible_by_seed[source]=chosen.network.to_list()
        allnet['selected_for_direction']=allnet.network.isin(chosen.network)
        allnet['network_selection_rule']=(f'S2 median DeltaR2>0, positive fraction>='
           f'{args.network_min_fraction}, median DeltaMAE>0; select up to top '
           f'{args.top_networks} per seed')
        out.append(allnet)
    combined=pd.concat(out,ignore_index=True)
    selected=combined.loc[combined.selected_for_direction].copy()
    return combined,selected


def rank_consistency(per_repeat):
    results=[]
    for (setting,seed),sub in per_repeat.groupby(['setting','seed'],sort=False):
        for rep,block in sub.groupby('repeat'):
            x=block.sort_values(['importance_DeltaR2','network'],ascending=[False,True]).copy()
            x['rank']=np.arange(1,len(x)+1)
            x['ranked_first']=x['rank']==1
            x['ranked_top2']=x['rank']<=2
            results.extend(x[['setting','seed','network','network_name','repeat','rank',
                               'ranked_first','ranked_top2']].to_dict('records'))
    df=pd.DataFrame(results)
    return (df.groupby(['setting','seed','network','network_name'],as_index=False)
            .agg(mean_rank=('rank','mean'),median_rank=('rank','median'),
                 top1_fraction=('ranked_first','mean'),top2_fraction=('ranked_top2','mean'),
                 n_repeats=('repeat','size')))


def summarize_diagnostics(diag):
    if diag.empty:return pd.DataFrame()
    groupcols=['setting','level','seed','network','network_name','direction','group']
    out=(diag.groupby(groupcols,as_index=False).agg(
        n=('n','first'),n_repeats=('repeat','nunique'),
        MSE_gain_median=('MSE_gain','median'),
        MSE_gain_positive_fraction=('MSE_gain',lambda x:float((x>0).mean())),
        MAE_gain_median=('MAE_gain','median')))
    return out


def describe_fixed_oof(oof,summary,nb,random_seed):
    """Descriptive ONLY; averages each subject's repeated OOF predictions before resampling."""
    if nb<=0:return pd.DataFrame(),pd.DataFrame()
    allrows=[];obs=[]
    for setting,data in oof.groupby('setting',sort=False):
        meta_cols=['participant_id','group']; cols=[c for c in data if c.startswith('pred_')]
        aggreg={c:'mean' for c in cols};aggreg['y_true']='first'
        by_id=data.groupby(meta_cols,as_index=False,sort=False).agg(aggreg)
        by_id.insert(0,'setting',setting)
        allrows.append(by_id)
        y=by_id.y_true.to_numpy(float)
        groups=by_id.group.to_numpy(int)
        strata=[np.flatnonzero(groups==g) for g in (1,2,3)]
        rng=np.random.default_rng(random_seed+SETTINGS.index(setting)*1009)
        draws=np.concatenate([rng.choice(ix,size=(nb,len(ix)),replace=True)
                              for ix in strata],axis=1)
        yy=y[draws]
        denom=np.square(yy-yy.mean(axis=1,keepdims=True)).sum(axis=1)
        if np.any(denom<=0):raise ValueError('Degenerate bootstrap sampled outcome variance')
        full=by_id.pred_FULL.to_numpy(float)
        base_loss=np.square(yy-full[draws]).sum(axis=1)
        full_r2=score(y,full)['R2']
        for name in cols:
            if name=='pred_FULL':continue
            predicted=by_id[name].to_numpy(float)
            dif=(np.square(yy-predicted[draws]).sum(axis=1)-base_loss)/denom
            obs.append({'setting':setting,'model':name[5:],'n_bootstrap':nb,
                        'n_subjects':len(y),'observed_importance':full_r2-score(y,predicted)['R2'],
                        'bootstrap_q025':float(np.quantile(dif,.025)),
                        'bootstrap_q975':float(np.quantile(dif,.975)),
                        'bootstrap_positive_fraction':float(np.mean(dif>0)),
                        'interpretation':'DESCRIPTIVE fixed averaged OOF; not a full-pipeline CI or p value'})
    return pd.DataFrame(obs),pd.concat(allrows,ignore_index=True)


def create_plot(part,path,title):
    if part.empty:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    part=part.sort_values('importance_DeltaR2_median')
    labels=[f'{r.seed} → N{int(r.network):02d} {r.network_name}'
            +('' if r.direction=='both' else f' [{r.direction}]')
            for r in part.itertuples()]
    vals=part.importance_DeltaR2_median.to_numpy(float)
    errs=np.vstack([np.maximum(0,vals-part.importance_DeltaR2_q10.to_numpy(float)),
                    np.maximum(0,part.importance_DeltaR2_q90.to_numpy(float)-vals)])
    fig,ax=plt.subplots(figsize=(11,max(5,len(part)*.34+1.7)))
    ax.barh(np.arange(len(part)),vals)
    ax.errorbar(vals,np.arange(len(part)),xerr=errs,fmt='none',ecolor='black',capsize=2)
    ax.set_yticks(range(len(part)),labels,fontsize=9)
    ax.axvline(0,color='grey',linewidth=1)
    ax.set_xlabel('Full OOF R² − ablation OOF R² (median; 10th–90th pct across repeats)')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path,dpi=170)
    plt.close(fig)


def task_files(folder):
    return [folder/f'{x}.csv' for x in ('per_repeat','fold_tuning','OOF_wide','diagnostics')]


def execute_task(work,X,setting,layer,variants_data,args,output,stage2_dir,previous_oof=None):
    folder=output/'tasks'/f'{setting}_L{layer}'
    files=task_files(folder)
    if any(p.exists() for p in files):
        if not args.resume:raise ValueError(f'Task already exists: {folder}; use --resume')
        if not all(p.exists() for p in files):
            raise ValueError(f'Incomplete task {folder}; remove this one task folder and use --resume')
        results=tuple(pd.read_csv(p,dtype={'participant_id':'string'} if i==2 else None)
                      for i,p in enumerate(files))
        required_n=args.repeats*len(variants_data)
        if len(results[0])!=required_n:
            raise ValueError(f'Incomplete task data in {folder}: {len(results[0])} not {required_n}')
        print(f'[RESUME] Skipping completed {setting} L{layer}',flush=True)
    else:
        print(f'[RUN] {setting} Layer {layer}; {len(variants_data)} fitted variants; '
              f'OLD, n={len(work)}, {args.repeats}x{args.folds} outer CV',flush=True)
        results=run_layer(work,X,setting,layer,variants_data,args,previous_oof)
        folder.mkdir(parents=True,exist_ok=True)
        for df,path in zip(results,files):
            temp=path.with_suffix('.csv.tmp')
            save_csv(df,temp)
            os.replace(temp,path)
        print(f'[DONE] {setting} L{layer}',flush=True)
    if layer==1:
        audit=stage2_full_audit(stage2_dir,setting,results[2],work,args)
        return results,audit
    # Numerical self-consistency: level 2 reuses exactly the SAME FULL as level 1.
    got=get_predictions_from_oof(results[2],work,args.repeats)
    wanted=get_predictions_from_oof(previous_oof,work,args.repeats)
    if not np.array_equal(got,wanted):
        if np.max(np.abs(got-wanted))>1e-9:
            raise ValueError(f'Layer-2 FULL mismatch in {setting}')
    return results,None


def arg_parser():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input66',type=Path,default=here/'Z.csv')
    p.add_argument('--input2952',type=Path,default=here/'FC_seed12_BNA246_Z.csv')
    p.add_argument('--network-map',type=Path,default=here/'subregion_func_network_Yeo_updated.csv')
    p.add_argument('--stage2-output',type=Path,default=None,
                   help='Folder containing stage-2 03_seed_importance_ranked.csv and 00_run_metadata.json')
    p.add_argument('--output',type=Path,default=here/'Ridge_Yeo8_OLD_majority_seed_network_ablation_outputs')
    p.add_argument('--settings',nargs='+',choices=SETTINGS,default=['S2'],
                   help='S2 primary; pass --settings S0 S1 S2 for all sensitivity analyses')
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=20261121)
    p.add_argument('--alphas',nargs='+',type=float,default=np.logspace(-2,10,25).tolist())
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--top-networks',type=int,default=2,
                   help='At most 2 eligible S2 Yeo networks per selected seed')
    p.add_argument('--network-min-fraction',type=float,default=.60,
                   help='Direction-follow-up S2 network positive fraction threshold, default 12/20')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--allow-test-cv-change',action='store_true',
                   help='SMOKE TEST ONLY. Disables stage-2 full OOF verification; not for final analysis.')
    return p.parse_args()


def self_test():
    rng=np.random.default_rng(2026)
    meta=pd.DataFrame([{'feature':f'{seed}|N{n:02d}|{direction}',
         'seed':seed,'Yeo8_network':n,'direction':direction}
         for seed in SEEDS for n in range(1,9) for direction in ('positive','negative')])
    X=rng.normal(size=(60,192))
    validate_feature_groups(X,meta)
    seeds=('Pri_r','IN_l','HP_l','AM_r','AM_l')
    one=level1_variants(meta,seeds)
    assert len(one)==1+8*len(seeds)
    assert all(len(info['idx'])==190 for key,info in one.items() if key!='FULL')
    choices=pd.DataFrame([{'seed':s,'network':i} for s in seeds for i in (2,6)])
    two=level2_variants(meta,choices)
    assert len(two)==2*2*len(seeds)
    assert all(len(info['idx'])==191 for info in two.values())
    for s in seeds:
        for n in range(1,9):
            for direction in ('positive','negative'):
                key=f'without_{s}_N{n:02d}_both'
                deleted=set(np.arange(192))-set(one[key]['idx'])
                assert deleted==set(meta.index[(meta.seed==s)&(meta.Yeo8_network==n)])
    # Exact identity to augmented (unpenalized covariate) ridge solution.
    A=X[:42]; B=X[42:]; c=rng.normal(size=(60,5)); y=rng.normal(size=42)
    for alpha in (.1,10.,1000.):
        pred=ridge_curve(A,B,c[:42],c[42:],y,[alpha])[:,0]
        C,V=designs(c[:42],c[42:])
        sc=StandardScaler().fit(A)
        lhs=np.column_stack([C,sc.transform(A)])
        rhs=np.column_stack([V,sc.transform(B)])
        penalty=np.diag(np.r_[np.zeros(C.shape[1]),np.full(192,np.sqrt(alpha))])
        coeff=np.linalg.lstsq(np.vstack([lhs,penalty]),
                              np.r_[y,np.zeros(lhs.shape[1])],rcond=None)[0]
        assert np.max(np.abs(pred-rhs@coeff))<1e-7
    print(f'SELF-TEST PASS: {8*len(seeds)} network (2D) and {len(two)} example direction (1D) masks; FWL Ridge exact')


def main():
    args=arg_parser()
    if args.self_test:
        self_test();return
    if not (2<=args.folds and 2<=args.inner_folds and args.repeats>=1 and args.bootstrap>=0):
        raise ValueError('Invalid CV / bootstrap settings')
    if args.top_networks not in (1,2,3,4,5,6,7,8):
        raise ValueError('--top-networks must be 1..8')
    if not (0<args.network_min_fraction<=1):
        raise ValueError('--network-min-fraction must be in (0,1]')
    if 'S2' not in args.settings:
        raise ValueError('S2 is required for fixed primary seed/network selection')
    alpha=np.asarray(args.alphas,float)
    if len(alpha)<2 or not np.isfinite(alpha).all() or np.any(alpha<=0) or np.any(np.diff(alpha)<=0):
        raise ValueError('Invalid alpha grid')
    args.alphas=alpha
    args.settings=canonical_settings(args.settings)
    if args.allow_test_cv_change:
        warnings.warn('TEST MODE: stage-2 exact full-model OOF check disabled! DO NOT REPORT TEST RESULTS.')
    paths=(args.input66.resolve(),args.input2952.resolve(),args.network_map.resolve())
    for p in paths:
        if not p.is_file():raise FileNotFoundError(p)
    here=Path(__file__).resolve().parent
    if args.stage2_output is None:
        candidates=[here/'Ridge_Yeo8_OLD_12seed_ablation_ALLsettings_outputs',
                    here/'Ridge_Yeo8_OLD_12seed_ablation_outputs']
        matches=[p for p in candidates if (p/'03_seed_importance_ranked.csv').is_file()]
        if len(matches)!=1:
            raise FileNotFoundError('Set --stage2-output explicitly to the extracted Stage-2 results folder.')
        stage2=matches[0]
    else:stage2=args.stage2_output.expanduser().resolve()
    if not stage2.is_dir():raise FileNotFoundError(f'Stage-2 directory not found: {stage2}')
    chosen,s2_seed_table,prior=pick_positive_seeds(stage2/'03_seed_importance_ranked.csv',
                                                stage2/'00_run_metadata.json',paths,args)
    print(f'SELECTED {len(chosen)} seeds: S2 median DeltaR2>0 and positive repeats > half:',
          ', '.join(chosen),flush=True)
    work,X,feature_meta,roi_map,sample=load_data(args)
    if (work.group.value_counts()<max(args.folds,args.inner_folds)).any():
        raise ValueError('Group sample too small for stratified CV')
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    source_hashes={p.name:digest(p) for p in paths}
    source_hashes['stage2_rank']=digest(stage2/'03_seed_importance_ranked.csv')
    source_hashes['stage2_metadata']=digest(stage2/'00_run_metadata.json')
    source_hashes['script']=digest(Path(__file__).resolve())
    options={'settings':args.settings,'repeats':args.repeats,'folds':args.folds,
             'inner_folds':args.inner_folds,'seed':args.seed,'alphas':alpha.tolist(),
             'top_networks':args.top_networks,'network_min_fraction':args.network_min_fraction,
             'bootstrap':args.bootstrap,'allow_test_cv_change':args.allow_test_cv_change}
    meta_file=out/'00_run_metadata.json'
    if meta_file.is_file():
        old=json.loads(meta_file.read_text(encoding='utf-8'))
        if old['hashes']!=source_hashes or old['options']!=options:
            raise ValueError('Output folder belongs to different script/data/settings; use new --output')
        if not args.resume:raise ValueError('Existing output folder; run with --resume')
    else:
        meta_file.write_text(json.dumps({'hashes':source_hashes,'options':options,
           'stage2_source_dir':str(stage2),'sample':sample,'selected_seeds':list(chosen),
           'scientific_notes':[
             'Seed selection: S2 median (R2_FULL - R2_without_seed)>0 AND positive repeats >50%; no MAE or top-k gate. This is exploratory, not inferential.',
             'Level1: FULL 192 vs removing seed-to-Yeo network positive AND negative dimensions, 190.',
             'Level2: network selection based on layer1 S2 only; compare 192 FULL to -1=191 for each sign.',
             'All network and direction models use same subject set and same outer folds as stage2; alpha independently inner tuned.',
             'S0/S1 sensitivity uses the S2-selected seed and network targets; no setting-specific re-selection.',
             'Twenty repeated CV splits are not independent observations; no inferential seed/network p values.',
             'Fixed predicted-OOF bootstrap is DESCRIPTIVE, not retrained full-pipeline CI.',
             'Yeo8 summary direction means magnitude of positive/negative normative FC Z, not FC correlation sign.',
             'Networks 1-7 Yeo cortex; 8 is subcortical, not an eighth canonical cortical Yeo network.',
             'All results, including direction selection, are outcome-informed exploratory analyses.'
           ]},ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(s2_seed_table,out/'00_stage2_S2_all12_selection_audit.csv')
    save_csv(feature_meta,out/'00_Yeo8_192_feature_mapping.csv')
    save_csv(roi_map,out/'00_BNA246_Yeo8_mapping.csv')
    save_csv(pd.DataFrame([sample]),out/'00_sample_sizes.csv')
    net_masks=level1_variants(feature_meta,chosen)
    first_s2,audit_s2=execute_task(work,X,'S2',1,net_masks,args,out,stage2)
    summary_s2=summarize_repeats(first_s2[0])
    chosen_network_table,selected_networks=pick_networks(summary_s2,chosen,args)
    save_csv(chosen_network_table,out/'03_S2_all_seed_networks_selection_audit.csv')
    save_csv(selected_networks,out/'03_S2_networks_selected_for_direction.csv')
    print('S2 network-to-direction selection:')
    for seed in chosen:
        ids=selected_networks.loc[selected_networks.seed==seed,'network'].to_list()
        print(' ',seed,', '.join(f'N{int(net):02d}' for net in ids) or 'NONE (no eligible network)',flush=True)
    dir_masks=level2_variants(feature_meta,selected_networks)
    all_one=[first_s2];all_two=[];all_audits=[audit_s2]
    if dir_masks:
        second_s2,_=execute_task(work,X,'S2',2,dir_masks,args,out,stage2,first_s2[2])
        all_two.append(second_s2)
    for setting in args.settings:
        if setting=='S2':continue
        first,audit=execute_task(work,X,setting,1,net_masks,args,out,stage2)
        all_one.append(first);all_audits.append(audit)
        if dir_masks:
            second,_=execute_task(work,X,setting,2,dir_masks,args,out,stage2,first[2])
            all_two.append(second)
    one=tuple(pd.concat([v[i] for v in all_one],ignore_index=True) for i in range(4))
    two=tuple(pd.concat([v[i] for v in all_two],ignore_index=True) for i in range(4)) if all_two else None
    summ1=summarize_repeats(one[0])
    summ1=summ1.loc[summ1.model!='FULL'].copy()
    save_csv(one[0],out/'01_level1_network_per_repeat.csv')
    save_csv(summ1,out/'02_level1_network_importance_ranked.csv')
    save_csv(rank_consistency(one[0].loc[one[0].model!='FULL']),
             out/'03_network_rank_consistency.csv')
    save_csv(pd.DataFrame(all_audits),out/'00_stage2_FULL_reproduction_audit.csv')
    tuning=one[1].copy();diag=one[3].copy()
    if two is not None:
        summ2=summarize_repeats(two[0])
        save_csv(two[0],out/'04_level2_direction_per_repeat.csv')
        save_csv(summ2,out/'04_level2_direction_importance_ranked.csv')
        tuning=pd.concat([tuning,two[1]],ignore_index=True)
        diag=pd.concat([diag,two[3]],ignore_index=True)
    else:
        save_csv(pd.DataFrame(columns=['setting','seed','network','direction']),
                 out/'04_level2_NO_ELIGIBLE_NETWORKS.csv')
    save_csv(tuning,out/'05_alpha_all_folds.csv')
    tuning_summary=(tuning.groupby(['setting','level','model','seed','network','direction'],
         as_index=False).agg(n_fits=('alpha','size'),alpha_median=('alpha','median'),
            alpha_q10=('alpha',lambda x:float(np.quantile(x,.1))),
            alpha_q90=('alpha',lambda x:float(np.quantile(x,.9))),
            alpha_at_min_fraction=('alpha_min','mean'),
            alpha_at_max_fraction=('alpha_max','mean')))
    save_csv(tuning_summary,out/'05_alpha_stability_summary.csv')
    save_csv(summarize_diagnostics(diag),out/'06_diagnosis_subgroup_diagnostics.csv')
    if args.bootstrap:
        for layer,results in ((1,one),(2,two)):
            if results is None:continue
            boot,means=describe_fixed_oof(results[2],None,args.bootstrap,args.seed+1309+layer)
            save_csv(boot,out/f'06_L{layer}_fixed_OOF_bootstrap_DESCRIPTIVE.csv')
            save_csv(means,out/f'06_L{layer}_subject_mean_OOF_predictions.csv')
    for setting in args.settings:
        for seed in chosen:
            part=summ1[(summ1.setting==setting)&(summ1.seed==seed)]
            create_plot(part,out/f'07_L1_{setting}_{seed}_networks.png',
                        f'OLD {setting} {seed}: seed-to-network ablation (2 features removed)')
            if two is not None:
                part=summ2[(summ2.setting==setting)&(summ2.seed==seed)]
                if not part.empty:
                    create_plot(part,out/f'07_L2_{setting}_{seed}_direction.png',
                                f'OLD {setting} {seed}: selected network sign ablations (1 removed)')
    print('\nCOMPLETE: 02_level1_network_importance_ranked.csv; '
          '03_S2_networks_selected_for_direction.csv; '
          '04_level2_direction_importance_ranked.csv (if eligible); '
          '00_stage2_FULL_reproduction_audit.csv',flush=True)


if __name__=='__main__':
    main()
