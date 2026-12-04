"""Compare source-only shrinkage, unlabeled CORAL, and few-shot calibration on fixed trials."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from emoeeg_crosscontext import CONTEXTS, labels, load


def sqrt_matrix(x, power):
    values,vectors=np.linalg.eigh(x)
    return (vectors*values.clip(1e-4)**power) @ vectors.T


def resample_ci(x):
    values=np.asarray(x)
    rng=np.random.default_rng(2026)
    draws=rng.choice(values,(6000,len(values)),replace=True).mean(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()


def train(x,y):
    return LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(x,y)


def setup(x,a,b):
    scale=StandardScaler().fit(x)
    xs=scale.transform(x)
    pca=PCA(n_components=min(8,len(x)-1),svd_solver='full').fit(xs)
    return [pca.transform(scale.transform(t)) for t in (x,a,b)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kind',choices=['de','psd'],default='de')
    a=p.parse_args()
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    root=Path(__file__).resolve().parents[2]/'reports'
    old=root/'reproduction_v2'
    data,_,_=load(root/'habs_architecture_baselines/emoeeg_derivatives',old/'emoeeg_mc/derivative_manifest.json',
                  old/'sources/EmoEEG-MC/Readme.md',a.kind)
    data=data.mean(axis=3)
    records=[]
    for classes in (2,7):
        candidate,target=labels(classes)
        slot=candidate%3
        for pid in range(len(data)):
            for context in range(2):
                s,t=data[pid,context],data[pid,1-context]
                for fold in range(3):
                    query=slot==fold
                    calib=slot==(fold+1)%3
                    fit=~query
                    x,adapt,z=s[candidate[fit]],t[candidate[calib]],t[candidate[query]]
                    y,adapt_y,target_y=target[fit],target[calib],target[query]
                    pred={}
                    pred['source_shrinkage']=train(x,y).predict(z)
                    x,adapt,z=setup(x,adapt,z)
                    model=train(x,y)
                    pred['source_pca_shrinkage']=model.predict(z)
                    sx,tx=LedoitWolf().fit(x),LedoitWolf().fit(adapt)
                    align=(z-tx.location_)@sqrt_matrix(tx.covariance_,-.5)@sqrt_matrix(sx.covariance_,.5)+sx.location_
                    pred['unlabeled_coral']=model.predict(align)
                    pred['few_shot_one_per_emotion']=train(np.concatenate([x,adapt]),
                                                        np.concatenate([y,adapt_y])).predict(z)
                    rng=np.random.default_rng(np.random.SeedSequence([2026,pid,context,classes,fold]))
                    shuffled=np.array([rng.permutation(target_y) for _ in range(200)])
                    for method,values in pred.items():
                        records.append(dict(id=pid+1,direction=CONTEXTS[context]+'→'+CONTEXTS[1-context],
                                            fold=fold,classes=classes,method=method,
                                            accuracy=float(np.mean(values==target_y)),
                                            permutation_mean=float(np.mean(shuffled==values))))
    frame=pd.DataFrame(records)
    frame.to_csv(a.out/f'{a.kind}_folds.csv',index=False)
    scores=[]
    for k, group in frame.groupby('classes'):
        by_id=group.groupby(['id','method']).accuracy.mean().unstack()
        for method, values in by_id.items():
            d=values-by_id.source_pca_shrinkage
            scores.append(dict(classes=int(k),method=method,accuracy=float(values.mean()),ci95=resample_ci(values),
                               paired_vs_source_pca=float(d.mean()),paired_ci95=resample_ci(d),
                               permutation_mean=float(group.loc[group.method.eq(method),'permutation_mean'].mean())))
    d=dict(feature=a.kind,participants=len(data),elapsed_s=perf_counter()-started,scores=scores)
    (a.out/f'{a.kind}_results.json').write_text(json.dumps(d,indent=2))
    print(json.dumps(d),flush=True)


if __name__=='__main__':
    main()
