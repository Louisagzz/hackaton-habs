"""Nested, participant-grouped prediction from fixed HABS EEG representations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from crossday_full_design import frozen_covariates, sha256

SEEDS=(2026,2027,2028)
ALPHAS=np.array([10.,100.,1000.,10000.])
MODES=('direct','residual','adjusted')


def splits(groups, indices, seed):
    unique=np.unique(groups[indices])
    blocks=np.array_split(np.random.default_rng(seed).permutation(unique),3)
    return [(indices[~np.isin(groups[indices],block)],indices[np.isin(groups[indices],block)])
            for block in blocks]


def category(identities, values, fit, dst):
    codes=identities[fit]
    counts=np.bincount(codes,minlength=identities.max()+1)
    sums=np.zeros((len(counts),values.shape[1]),dtype=np.float64)
    np.add.at(sums,codes,values[fit])
    return sums[identities[dst]], counts[identities[dst],None]


def stimulus(values, fit, dst):
    mean=values[fit].mean(axis=0)
    su,n=category(THEMES,values,fit,dst)
    parent=(su+5*mean)/(n+5)
    su,n=category(VIDEO,values,fit,dst)
    return (su+5*parent)/(n+5)


def ridge_path(x, y):
    mean=x.mean(axis=0)
    ybar=float(y.mean())
    centered=x-mean
    vals,vec=np.linalg.eigh(centered.T@centered)
    weights=vec@((vec.T@(centered.T@(y-ybar)))[:,None]/(vals[:,None]+ALPHAS))
    return weights,ybar-mean@weights


def prediction_paths(x, fit, dst, seed, bundle=False):
    scale=StandardScaler().fit(x[fit])
    transformed=scale.transform(x)
    pca=None
    if transformed.shape[1]>24:
        pca=PCA(n_components=24,svd_solver='randomized',random_state=seed).fit(transformed[fit])
        transformed=pca.transform(transformed)
    values=np.column_stack([Y,transformed])
    prior=stimulus(values,fit,dst)
    cv=np.empty((len(fit),values.shape[1]))
    loc=np.full(len(x),-1)
    loc[fit]=np.arange(len(fit))
    for a,b in splits(GROUPS,fit,seed+97):
        cv[loc[b]]=stimulus(values,a,b)
    adjusted_x=transformed[fit]-cv[:,1:]
    adjusted_y=Y[fit]-cv[:,0]
    conditions=((transformed[fit],Y[fit],transformed[dst],np.zeros(len(dst))),
                (transformed[fit],adjusted_y,transformed[dst],prior[:,0]),
                (adjusted_x,adjusted_y,transformed[dst]-prior[:,1:],prior[:,0]))
    preds,params={},{}
    for mode,(train,y,query,offset) in zip(MODES,conditions):
        w,intercept=ridge_path(train.astype('float64'),y)
        preds[mode]=query@w+intercept+offset[:,None]
        params[mode]=(w,intercept)
    state=dict(scale=scale,pca=pca,models=params) if bundle else None
    return preds,prior[:,0],state


def macro_path(y, p, groups):
    _,ix=np.unique(groups,return_inverse=True)
    vals=np.abs(y[:,None]-np.clip(p,1,9))
    totals=np.zeros((ix.max()+1,vals.shape[1]))
    np.add.at(totals,ix,vals)
    return (totals/np.bincount(ix)[:,None]).mean(axis=0)


def select(x,fit,seed):
    inner={m:[] for m in MODES}
    for a,b in splits(GROUPS,fit,seed+13):
        predictions,_,_=prediction_paths(x,a,b,seed)
        for m,values in predictions.items():
            inner[m].append(macro_path(Y[b],values,GROUPS[b]))
    criterion={m:np.mean(s,axis=0) for m,s in inner.items()}
    return {k:int(np.argmin(value)) for k,value in criterion.items()},criterion


def fit_representation(path, out):
    name=path.stem
    dst=out/name
    dst.mkdir(exist_ok=True)
    marker=dst/'complete.json'
    if marker.is_file():
        return name
    x=np.load(path)
    if x.ndim!=2 or len(x)!=len(Y) or not np.isfinite(x).all():
        raise ValueError(f'Incompatible representation {name}')
    time=perf_counter()
    scores=[]
    for seed in SEEDS:
        oof={m:np.full(len(Y),np.nan) for m in MODES}
        stim=np.full(len(Y),np.nan)
        for a,b in splits(GROUPS,TRAIN,seed):
            choice,_=select(x,a,seed)
            pred,prior,_=prediction_paths(x,a,b,seed)
            stim[b]=prior
            for m,i in choice.items():
                oof[m][b]=pred[m][:,i]
        choice,criterion=select(x,TRAIN,seed)
        pred,prior,state=prediction_paths(x,TRAIN,VALID,seed,bundle=True)
        if not np.allclose(prior,ROWS.iloc[VALID].stimulus.to_numpy(),atol=1e-12):
            raise ValueError('Stimulus prior no longer matches frozen validation baseline')
        table=pd.DataFrame(dict(row_id=ROWS.iloc[VALID].row_id,stimulus=prior,
                                **{m:pred[m][:,i] for m,i in choice.items()}))
        table.to_csv(dst/f'predictions_{seed}.csv',index=False)
        state.update(choice=choice,seed=seed,alphas=ALPHAS,train_stimulus_tokens=VIDEO[TRAIN])
        joblib.dump(state,dst/f'fit_{seed}.joblib')
        scores.append(dict(seed=seed,selected_alphas={m:float(ALPHAS[i]) for m,i in choice.items()},
                           validation_curve={m:v.tolist() for m,v in criterion.items()},
                           nested_source_mae={m:float(macro_path(Y[TRAIN],values[TRAIN,None],GROUPS[TRAIN])[0])
                                              for m,values in {**oof,'stimulus':stim}.items()}))
    marker.write_text(json.dumps(dict(name=name,features=x.shape[1],input_sha256=sha256(path),
                                     scores=scores,elapsed_s=perf_counter()-time),indent=2))
    print(json.dumps(dict(representation=name,elapsed_s=round(perf_counter()-time,2))),flush=True)
    return name


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--features',type=Path,nargs='+',required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    os.umask(0o077)
    a.out.mkdir(exist_ok=True,parents=True)
    root=Path(__file__).resolve().parents[2]/'reports'
    baseline=root/'habs_architecture_baselines/data'
    global ROWS, TRAIN, VALID, Y, GROUPS, THEMES, VIDEO
    ROWS=pd.read_csv(baseline/'rows.csv')
    cov=frozen_covariates().set_index('row_id')
    reserved=set(cov.loc[cov.participant_split.eq('test'),'participant_id'])
    if set(ROWS.participant_id)&reserved or len(reserved)!=74:
        raise ValueError('Reserved population was not isolated')
    joined=cov.loc[ROWS.row_id]
    THEMES=pd.factorize(joined.video_theme.fillna(''),sort=True)[0]
    VIDEO=pd.factorize(joined.video.fillna(''),sort=True)[0]
    Y=ROWS.target.to_numpy()
    GROUPS=ROWS.participant_id.to_numpy()
    TRAIN=np.flatnonzero(ROWS.participant_split.eq('train'))
    VALID=np.flatnonzero(ROWS.participant_split.eq('validation'))
    if len(np.unique(GROUPS[TRAIN]))!=87 or len(np.unique(GROUPS[VALID]))!=21:
        raise ValueError('Participant coverage differs from frozen development scope')
    paths=[]
    for path in a.features:
        paths.extend(sorted(path.glob('*.npy'))) if path.is_dir() else paths.append(path)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for task in as_completed([pool.submit(fit_representation,path,a.out) for path in paths]):
            task.result()


if __name__=='__main__':
    main()
