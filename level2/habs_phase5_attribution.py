"""Separate session-level rest information from causal evoked-task variation."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from habs_crossday_baseline import stimulus_predictions
from habs_phase5_ablations import targets
from habs_phase5_protocol import SEEDS
from habs_representation_models import ALPHAS, ridge_path


def normalized(x,a):
    return StandardScaler().fit(x[a]).transform(x)


def causal(x, rows):
    x=x.copy()
    adjusted=np.zeros_like(x)
    order=rows.sort_values(['participant_id','day','window_relative_start_s'])
    for _,group in order.groupby(['participant_id','day']):
        indices=group.index.to_numpy()
        for j in range(1,len(indices)):
            idx=indices[j]
            adjusted[idx]=x[idx]-x[indices[max(0,j-10):j]].mean(axis=0)
    return adjusted


def fit_predict(name,base,rest,rows,fold,seed):
    get=lambda key:np.flatnonzero(rows.participant_id.isin(fold[key]))
    a,b,c=(get(key) for key in ('fit','inner','outer'))
    prior,mean=stimulus_predictions(rows.iloc[a],rows)
    y=targets(rows,a,fold['fold'])
    if name=='rest_only':
        x=normalized(rest,a)
    elif name=='rest_residualized_task':
        r=normalized(rest,a)
        x=normalized(base,a)
        model=Ridge(alpha=1000.).fit(r[a],x[a])
        x=x-model.predict(r)
    elif name=='causal_evoked':
        x=normalized(causal(base,rows),a)
        part=rows.iloc[a]
        averages=pd.Series(y[a]).groupby([part.participant_id.to_numpy(),part.day.to_numpy()]).transform('mean')
        y[a]-=averages.to_numpy()
    else:
        raise ValueError('Unknown attribution case')
    if x.shape[1]>24:
        basis=PCA(n_components=24,svd_solver='randomized',random_state=seed)
        x=basis.fit(x[a]).transform(x)
    w,intercept=ridge_path(x[a].astype('float64'),y[a])
    correction=x@w+intercept
    score=np.abs(rows.target.to_numpy()[b,None]-np.clip(prior[b,None]+correction[b],1,9))
    macro=pd.DataFrame(score).groupby(rows.iloc[b].participant_id.to_numpy()).mean().mean()
    i=int(macro.idxmin())
    chosen=correction[c,i]
    table=pd.DataFrame(dict(row_id=rows.iloc[c].row_id,prior=prior[c],global_mean=mean,
                    direct=np.full(len(c),mean),correction=chosen))
    return table,dict(alpha=float(ALPHAS[i]),inner_macro_mae=float(macro.iloc[i]),scope=name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    r=a.root
    cache=r/'cache'
    rows=pd.read_csv(r/'protocol/source_internal.csv')
    rows['rating_arousal']=rows.target
    protocol=json.loads((r/'protocol/frozen_internal.json').read_text())
    addendum=json.loads((r/'protocol/attribution_addendum.json').read_text())
    slots=np.load(cache/'task_slots.npy')
    if not np.array_equal(slots,rows.slot.to_numpy()):
        raise ValueError('Task cache differs from inference rows')
    x=np.load(cache/'task_mean.npy')
    sess=pd.read_csv(cache/'rest_sessions.csv').reset_index().set_index(['participant_id','day'])
    loc=sess.loc[list(rows[['participant_id','day']].itertuples(index=False,name=None))]['index'].to_numpy()
    rest=np.load(cache/'rest_embeddings.npy')[loc]
    for diagnostic in addendum['arms']:
        for fold in protocol['folds']:
            for seed in SEEDS:
                p=r/'training/attribution'/diagnostic/f"fold_{fold['fold']}_seed_{seed}"
                p.mkdir(parents=True,exist_ok=True)
                tab,meta=fit_predict(diagnostic,x,rest,rows,fold,seed)
                tab.to_csv(p/'outer_predictions.csv',index=False)
                (p/'diagnostic.json').write_text(json.dumps(meta,indent=2))
        print(diagnostic,flush=True)


if __name__=='__main__':
    main()
