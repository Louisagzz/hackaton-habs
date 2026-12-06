"""Repeat central-region and gamma sensitivity checks inside held development groups."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from habs_crossday_baseline import stimulus_predictions
from habs_phase5_protocol import SEEDS
from habs_representation_models import ALPHAS, ridge_path


def artifact_proxy(waves,slots,peripheral):
    f=np.fft.rfftfreq(1600,1/200)
    upper=(f>=55)&(f<74)
    out=[]
    for inds in np.array_split(slots,80):
        v=waves[inds]
        fft=np.fft.rfft(v*np.hanning(1600),axis=-1)
        q=np.log1p(np.square(np.abs(fft[...,upper])).mean(axis=-1))
        out.append(np.column_stack([q.mean(axis=1),q[:,peripheral].mean(axis=1),
                                     np.log1p(np.sqrt(np.mean(np.diff(v[:,peripheral],axis=-1)**2,axis=(1,2))))]))
    return np.concatenate(out)


def targets(rows,fit,fold):
    y=np.zeros(len(rows))
    ids=np.random.default_rng(9120+fold).permutation(rows.iloc[fit].participant_id.unique())
    for block in np.array_split(ids,3):
        mask=rows.iloc[fit].participant_id.isin(block)
        a,b=fit[~mask],fit[mask]
        p,_=stimulus_predictions(rows.iloc[a],rows.iloc[b])
        y[b]=rows.iloc[b].target.to_numpy()-p
    return y


def adjusted(x,nuisance,idx):
    # Alpha is fixed for artifact regression; no held participant proxy fitting.
    if nuisance is None:
        return x
    q=StandardScaler().fit(nuisance[idx]).transform(nuisance)
    q=q-q[idx].mean(axis=0)
    center=x-x[idx].mean(axis=0)
    beta=np.linalg.solve(q[idx].T@q[idx]+10*np.eye(q.shape[1]),q[idx].T@center[idx])
    return x-q@beta


def fit(rows,x,nuisance,fold,cfg,seed):
    ix=lambda key:np.flatnonzero(rows.participant_id.isin(fold[key]))
    train,valid,test=(ix(k) for k in ('fit','inner','outer'))
    transformed=StandardScaler().fit(x[train]).transform(x)
    transformed=adjusted(transformed,nuisance,train)
    if transformed.shape[1]>cfg:
        p=PCA(n_components=cfg,svd_solver='randomized',random_state=seed)
        transformed=p.fit(transformed[train]).transform(transformed)
    r=targets(rows,train,fold['fold'])
    stim,g=stimulus_predictions(rows.iloc[train],rows)
    w,b=ridge_path(transformed[train].astype('float64'),r[train])
    candidates=transformed@w+b+stim[:,None]
    err=np.abs(rows.iloc[valid].target.to_numpy()[:,None]-np.clip(candidates[valid],1,9))
    loss=pd.DataFrame(err).groupby(rows.iloc[valid].participant_id.to_numpy()).mean().mean(axis=0)
    alpha=int(loss.idxmin())
    return pd.DataFrame(dict(row_id=rows.iloc[test].row_id,prior=stim[test],global_mean=g,
                             direct=np.full(len(test),g),correction=candidates[test,alpha]-stim[test])),float(ALPHAS[alpha])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.root
    phase4=root.parent/'research_phase4'
    old=root.parent/'habs_architecture_baselines/data'
    rows=pd.read_csv(root/'protocol/source_internal.csv')
    rows['rating_arousal']=rows.target
    protocol=json.loads((root/'protocol/frozen_internal.json').read_text())
    slots=rows.slot.to_numpy()
    names=json.loads((old/'complete.json').read_text())['channels']
    groups=json.loads((phase4/'features/features.json').read_text())['region_channels']
    lookup={name:i for i,name in enumerate(names)}
    central=[lookup[name] for name in groups['central']]
    other=np.setdiff1d(np.arange(len(names)),central)
    peripheral=[lookup[n] for n in ('Fp1','Fp2','AF7','AF8','F9','F10','FT7','FT8','T7','T8','TP7','TP8')]
    trial=np.load(old/'spectral.npy',mmap_mode='r')[slots].reshape(len(slots),len(names),8,10).mean(axis=2)
    proxy=artifact_proxy(np.load(phase4/'foundation/native_200hz.npy',mmap_mode='r'),slots,peripheral)
    y=trial[:,:,[4,9]]
    all_=[('all',trial,None),('without_central',trial[:,other],None),('central',trial[:,central],None)]
    for prefix in ('FC','CP','C'):
        ix=[lookup[n] for n in names if n.rstrip('0123456789z')==prefix]
        all_ += [('only_'+prefix.lower(),trial[:,ix],None),
                 ('without_'+prefix.lower(),trial[:,np.setdiff1d(np.arange(len(names)),ix)],None)]
    rng=np.random.default_rng(2026)
    for j in range(6):
        matched=rng.choice(other,len(central),replace=False)
        all_ += [(f'omission_control_{j+1}',trial[:,np.setdiff1d(np.arange(len(names)),matched)],None)]
    all_ += [('gamma',y,None),('gamma_artifact_adjusted',y,proxy),
             ('gamma_without_peripheral',y[:,np.setdiff1d(np.arange(len(names)),peripheral)],None),
             ('high_frequency_artifact_proxy',proxy,None)]
    grade={}
    start=perf_counter()
    for name,values,nuisance in all_:
        x=values.reshape(len(slots),-1)
        for cfg in (8,24,48):
            if name.startswith('omission_control_') and cfg!=24:
                continue
            if name.startswith(('gamma','high_')) and cfg!=24:
                continue
            key=f'{name}_pca{cfg}'
            alpha=[]
            for seed in SEEDS:
                for fold in protocol['folds']:
                    tab,selected=fit(rows,x,nuisance,fold,cfg,seed)
                    dest=a.out/key/f"fold_{fold['fold']}_seed_{seed}"
                    dest.mkdir(exist_ok=True,parents=True)
                    tab.to_csv(dest/'outer_predictions.csv',index=False)
                    alpha.append(selected)
            grade[key]=dict(dimensions=x.shape[1],selected_penalties=alpha)
        print(json.dumps(dict(region=name,elapsed_s=perf_counter()-start)),flush=True)
    (a.out/'ablations.json').write_text(json.dumps(dict(models=grade,elapsed_s=perf_counter()-start,
        central_channels=groups['central'],artifact_proxy_channels=[names[i] for i in peripheral]),indent=2))


if __name__=='__main__':
    main()
