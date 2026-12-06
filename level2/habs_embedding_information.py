"""Measure information in frozen EEG embeddings with explicit stimulus controls."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from crossday_full_design import frozen_covariates, sha256


def ci(values):
    x=np.asarray(values,dtype=float)
    if len(x)<2:
        return None
    rng=np.random.default_rng(2026)
    samples=rng.choice(x,(5000,len(x)),replace=True).mean(axis=1)
    return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]


def stimulus_embedding(x, table, tr):
    f=table.loc[tr]
    global_mean=x[tr].mean(axis=0)
    df=pd.DataFrame(x[tr],index=f.index)
    def moments(key):
        return df.groupby(f[key]).sum().reindex(table[key]).fillna(0).to_numpy(), f[key].value_counts().reindex(table[key]).fillna(0).to_numpy()[:,None]
    sums,n=moments('video_theme')
    parent=(sums+5*global_mean)/(n+5)
    sums,n=moments('video')
    return (sums+5*parent)/(n+5)


def macro_accuracy(truth,predicted,pids,nlabels):
    correct=(truth==predicted)
    by_id=pd.Series(correct).groupby(pids).mean().to_numpy()
    return dict(participant_macro_accuracy=float(by_id.mean()),ci95=ci(by_id),
                rows=len(correct),participants=len(by_id),choices=nlabels,uniform_reference=1./nlabels)


def centroid(x, train, held, y, pid):
    support=np.unique(y[train])
    selected=held & np.isin(y,support)
    bank=np.stack([x[train & (y==k)].mean(axis=0) for k in support])
    query=x[selected]
    distance=(query**2).sum(axis=1)[:,None]+(bank**2).sum(axis=1)[None,:]-2*query@bank.T
    best=support[distance.argmin(axis=1)]
    return macro_accuracy(y[selected],best,pid[selected],len(support))


def day_class(x, table, tr, va):
    day=table.day.to_numpy()
    fit=tr & np.isin(day,[1,2])
    held=va & np.isin(day,[1,2])
    y=day[held]
    guess=RidgeClassifier(alpha=1000.,class_weight='balanced').fit(x[fit],day[fit]).predict(x[held])
    out=macro_accuracy(y,guess,table.participant_id.to_numpy()[held],2)
    out['balanced_accuracy']=float(np.mean([(y[y==k]==guess[y==k]).mean() for k in (1,2)]))
    return out


def cohort_class(x, t, tr, va):
    df=pd.DataFrame(x, index=t.index)
    by_pid=df.groupby(t.participant_id).mean()
    meta=t.drop_duplicates('participant_id').set_index('participant_id')
    fit=by_pid.loc[meta.index[meta.participant_split.eq('train')]]
    held=by_pid.loc[meta.index[meta.participant_split.eq('validation')]]
    labels=meta.loc[fit.index].cohort.to_numpy()
    target=meta.loc[held.index].cohort.to_numpy()
    model=RidgeClassifier(alpha=20.,class_weight='balanced').fit(fit,labels)
    predicted=model.predict(held)
    out=macro_accuracy(target,predicted,held.index,len(model.classes_))
    rng=np.random.default_rng(2026)
    null=np.array([np.mean(rng.permutation(target)==predicted) for _ in range(1500)])
    out['cohort_counts']=meta.loc[held.index].cohort.value_counts().to_dict()
    out['permuted_mean']=float(null.mean())
    out['permuted_95pct']=np.quantile(null,[.025,.975]).tolist()
    return out


def similarity(x, t, va, matching):
    index=t.loc[va,['participant_id','day','cohort',matching]]
    centers=pd.DataFrame(x[va],index=index.index).groupby([index[c] for c in index.columns]).mean()
    bank={(p,d,c,s):row.to_numpy() for (p,d,c,s),row in centers.iterrows()}
    by_id=defaultdict(list)
    for (pid,day,cohort,stim), a in bank.items():
        if day!=1 or (pid,2,cohort,stim) not in bank:
            continue
        b=bank[pid,2,cohort,stim]
        options=[v for (p,d,c,s),v in bank.items() if p!=pid and d==2 and c==cohort and s==stim]
        if not options:
            continue
        within=float(np.sqrt(np.square(a-b).mean()))
        between=float(np.sqrt(np.square(np.stack(options)-a).mean(axis=1)).mean())
        by_id[pid].append((within,between))
    if not by_id:
        return dict(participants=0,matched_units=0)
    rows=np.stack([np.mean(v,axis=0) for v in by_id.values()])
    delta=rows[:,0]-rows[:,1]
    return dict(participants=len(rows),matched_units=sum(map(len,by_id.values())),
                within=float(rows[:,0].mean()),between=float(rows[:,1].mean()),
                within_minus_between=float(delta.mean()),ci95=ci(delta))


def analyze(file,t,tr,va):
    raw=np.load(file)
    if len(raw)!=len(t) or not np.isfinite(raw).all():
        raise ValueError('Embedding rows differ from frozen mapping')
    scaling=StandardScaler().fit(raw[tr])
    standardized=scaling.transform(raw)
    pred=stimulus_embedding(standardized,t,tr)
    adjusted=standardized-pred
    day=t.day.to_numpy()
    pid=t.participant_id.to_numpy()
    session=(t.participant_id+':'+t.day.astype(str)).to_numpy()
    ordered=t.sort_values('window_relative_start_s').groupby(['participant_id','day']).cumcount()
    even=ordered.reindex(t.index).to_numpy()%2==0
    cells={}
    for label,x in [('raw',standardized),('stimulus_adjusted',adjusted)]:
        cells[label]=dict(
            cohort=cohort_class(x,t,tr,va),
            day_identity=day_class(x,t,tr,va),
            participant_enrollment=centroid(x,va&(day==1),va&(day>1),pid,pid),
            session_enrollment=centroid(x,va&even,va&~even,session,pid),
            theme=centroid(x,tr,va,t.video_theme.to_numpy(),pid),
            video=centroid(x,tr,va,t.video.to_numpy(),pid),
            same_video_day_similarity=similarity(x,t,va,'video'),
            same_theme_day_similarity=similarity(x,t,va,'video_theme'))
    return dict(input_sha256=sha256(file),dimensions=list(raw.shape),metrics=cells)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    data=Path(__file__).resolve().parents[1]/'reports/habs_architecture_baselines/data'
    t=pd.read_csv(data/'rows.csv').set_index('row_id')
    c=frozen_covariates().set_index('row_id').loc[t.index]
    t[['video','video_theme','cohort']]=c[['video','video_theme','cohort']].fillna('')
    tr=t.participant_split.eq('train').to_numpy()
    va=t.participant_split.eq('validation').to_numpy()
    result={file.stem:analyze(file,t,tr,va) for file in a.features}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
