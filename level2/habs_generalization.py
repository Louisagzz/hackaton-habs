"""Development-only embedding probes and training-calibrated residual shrinkage."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossday_full_design import frozen_covariates, sha256
from crossday_linear import source_residuals, STIM
from habs_crossday_baseline import stimulus_predictions
from habs_architecture_score import paired_limits


def folded_residuals(rows):
    groups=rows.participant_id.to_numpy()
    for fit, held in GroupKFold(n_splits=5).split(rows,groups=groups):
        sample, query=rows.iloc[fit], rows.iloc[held]
        stimulus,_=stimulus_predictions(sample,query[STIM])
        yield fit,held,source_residuals(sample).to_numpy(),query.rating_arousal.to_numpy()-stimulus


def build():
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
                         StandardScaler(),PCA(n_components=24,random_state=2026),
                         Ridge(alpha=1000.))


def distance(model,x):
    basis=model[:-1].transform(x)
    variance=model.named_steps['pca'].explained_variance_.clip(1e-8)
    return np.mean(basis**2/variance,axis=1)


def fit_family(x, rows, folds, output, name):
    train=rows.participant_split.eq('train').to_numpy()
    targets=rows.loc[train,'residual'].to_numpy()
    xtr=x[train]
    pred=np.zeros(len(targets))
    observed=np.zeros(len(targets))
    shifted=np.zeros(len(targets))
    for a,b,y,z in folds:
        model=build().fit(xtr[a],y)
        pred[b]=model.predict(xtr[b])
        observed[b]=z
        shifted[b]=distance(model,xtr[b])
    cutoff=float(np.median(shifted))
    def weight(p,y):
        return float(np.clip(np.dot(p,y)/max(np.dot(p,p),1e-12),0.,1.))
    constant=weight(pred,observed)
    near=shifted<=cutoff
    low,high=weight(pred[near],observed[near]),weight(pred[~near],observed[~near])
    if high>low:
        low=high=constant
    model=build().fit(xtr,targets)
    joblib.dump(dict(model=model,constant=constant,near=low,far=high,threshold=cutoff),
                output/f'{name}.joblib')
    signal=model.predict(x)
    uncertainty=distance(model,x)
    return {name:signal,name+'_constant':signal*constant,name+'_distance':signal*np.where(uncertainty<=cutoff,low,high)}, dict(
        n_source=len(targets),selected_shrinkage=constant,near_weight=low,far_weight=high,
        cutoff=cutoff,oof_residual_mae=float(np.mean(np.abs(observed-pred))),
        oof_stimulus_residual_mae=float(np.mean(np.abs(observed))),
        oof_gated_residual_mae=float(np.mean(np.abs(observed-pred*np.where(near,low,high)))))


def centroid_id(x, fit, held, label):
    a,b=label[fit],label[held]
    scale=StandardScaler().fit(x[fit])
    train, val=scale.transform(x[fit]),scale.transform(x[held])
    ids=np.unique(a)
    known=np.isin(b,ids)
    means=np.stack([train[a==i].mean(axis=0) for i in ids])
    squared=np.square(val[known]).sum(axis=1)[:,None]+np.square(means).sum(axis=1)-2*val[known]@means.T
    pred=ids[squared.argmin(axis=1)]
    return dict(accuracy=float(np.mean(pred==b[known])),classes=len(ids),
                test_trials=int(known.sum()),balanced_chance=1/len(ids))


def probes(x, rows, cov):
    development=rows.participant_split.eq('validation').to_numpy()
    train=~development
    first=rows.day.eq(1).to_numpy()
    later=rows.day.gt(1).to_numpy()
    pid=rows.participant_id.to_numpy()
    person=centroid_id(x,development & first,development & later,pid)
    sessions=(rows.participant_id+':'+rows.day.astype(str)).to_numpy()
    occurrence=rows.groupby(['participant_id','day']).cumcount().to_numpy()
    session=centroid_id(x,development & (occurrence%2==0),development & (occurrence%2==1),sessions)
    themes=cov.video_theme.fillna('missing').to_numpy()
    reg=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1000.)).fit(x[train],themes[train])
    known=development & np.isin(themes,reg.classes_)
    guess=reg.predict(x[known])
    stimulus=dict(theme_balanced_accuracy=float(balanced_accuracy_score(themes[known],guess)),
                  accuracy=float(np.mean(guess==themes[known])),labels=len(reg.classes_),trials=int(known.sum()))
    videos=cov.video.fillna('missing').to_numpy()
    stimulus['video']=centroid_id(x,train,development,videos)
    normalized=StandardScaler().fit(x[train]).transform(x)
    meta=rows.loc[development,['participant_id','day']].copy()
    center=pd.DataFrame(normalized[development]).groupby([meta.participant_id.to_numpy(),meta.day.to_numpy()]).mean()
    within, across=[], []
    for pid in center.index.get_level_values(0).unique():
        group=center.loc[pid]
        if 1 not in group.index or 2 not in group.index:
            continue
        within.append(float(np.sqrt(np.mean((group.loc[1]-group.loc[2])**2))))
        other=center.loc[center.index.get_level_values(0)!=pid]
        second=other.loc[other.index.get_level_values(1)==2]
        across.append(float(np.sqrt(np.square(second.to_numpy()-group.loc[1].to_numpy()).mean(axis=1)).mean()))
    return dict(identity_day1_to_later=person,session_alternating_trial_probe=session,stimulus=stimulus,
                day1_day2=dict(ids=len(within),within_id_distance=float(np.mean(within)),
                               different_id_distance=float(np.mean(across))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    os.umask(0o077)
    out=args.out
    start=perf_counter()
    root=Path(__file__).resolve().parents[1]
    previous=root/'reports/habs_architecture_baselines'
    data=previous/'data'
    provenance=json.loads((out/'embeddings_provenance.json').read_text())
    if sha256(data/'rows.csv')!=provenance['row_index_sha256']:
        raise ValueError('Input row order changed')
    rows=pd.read_csv(data/'rows.csv').set_index('row_id')
    cov=frozen_covariates().set_index('row_id').loc[rows.index].copy()
    rows[STIM]=cov[STIM]
    rows['rating_arousal']=rows.target
    train=rows.participant_split.eq('train')
    spread=list(folded_residuals(rows.loc[train]))
    emb=np.load(out/'embeddings_internal.npy')
    spectral=np.load(data/'spectral.npy',mmap_mode='r').reshape(len(rows),62,8,10).mean(axis=2).reshape(len(rows),620)
    columns=pd.read_csv(data/'events.csv',nrows=0).columns
    power=[c for c in columns if c.startswith('eeg__') and '__logpower_' in c and 'norm__'+c in columns]
    old=pd.read_csv(data/'events.csv',usecols=['participant_id','day','start_marker','video',*power,*['norm__'+c for c in power]])
    old=old.set_index(['participant_id','day','start_marker','video'])
    matched=old.loc[list(cov[['participant_id','day','start_marker','video']].itertuples(index=False,name=None))]
    results={}
    prediction={}
    for name,x in [('pooled_62',spectral),('absolute_14',matched[power].to_numpy()),
                   ('rest_14',matched[['norm__'+c for c in power]].to_numpy())]:
        estimates,metrics=fit_family(x,rows,spread,out,name)
        prediction.update(estimates)
        results[name]=metrics
    reference=pd.read_csv(previous/'results/references.csv')
    for name,values in prediction.items():
        signal=pd.Series(values,index=rows.index)
        reference[name]=reference.ratings_only+reference.row_id.map(signal)
    summary=[]
    model_names=['stimulus','ratings_only','cdra_neural_v1',*prediction]
    for (panel,dose,arm),group in reference.groupby(['panel','dose','arm']):
        target=rows.loc[group.row_id]
        y=target.target.to_numpy()
        all_err=np.abs(np.clip(group[model_names].to_numpy(),1,9)-y[:,None])
        by_id=pd.DataFrame(all_err,columns=model_names).groupby(target.participant_id.to_numpy()).mean()
        rng=np.random.default_rng(2026)
        weights=rng.multinomial(len(by_id),np.full(len(by_id),1/len(by_id)),size=4000)/len(by_id)
        for key in model_names:
            delta=by_id[key]-by_id.ratings_only
            summary.append(dict(panel=panel,dose=int(dose),arm=arm,model=key,ids=len(by_id),
                        queries=len(group),mae=float(by_id[key].mean()),delta_ratings=float(delta.mean()),
                        ci95=paired_limits(delta,weights)))
    report=dict(embedding_probes=probes(emb,rows,cov),source_crossfit=results,
                summary=summary,elapsed_s=perf_counter()-start,fit_ids=int(rows.loc[train,'participant_id'].nunique()))
    (out/'generalization.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.DataFrame(summary).to_csv(out/'matched_results.csv',index=False)
    print(json.dumps({k:v for k,v in report.items() if k!='summary'}),flush=True)


if __name__=='__main__':
    main()
