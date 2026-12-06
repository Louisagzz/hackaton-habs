"""Refit the V1 rest-normalized linear CDRA recipe within Phase 5 participant folds."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossday_full_linear import workload
from crossday_linear import CORE, STIM, calibrated, source_residuals
from habs_crossday_baseline import stimulus_predictions
from habs_phase5_protocol import SEEDS
from phase4a_models import matrix


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    r=a.root
    protocol=json.loads((r/'protocol/frozen_internal.json').read_text())
    data=r.parent/'habs_architecture_baselines/data'
    source=pd.read_csv(r/'protocol/source_internal.csv').set_index('row_id')
    source['rating_arousal']=source.target
    _,rows=workload(data/'events.csv',data/'manifest.json')
    rows=rows.loc[source.index]
    if set(rows.participant_id)!=set(source.participant_id) or not rows.participant_split.eq('train').all():
        raise ValueError('The V1 refit scope differs')
    design=matrix(rows,modalities=CORE,normalized=True)
    out=r/'training/v1_refit/rest_ridge'
    out.mkdir(parents=True,exist_ok=True)
    for fold in protocol['folds']:
        fit=source.loc[source.participant_id.isin(fold['fit'])]
        held=source.loc[source.participant_id.isin(fold['outer'])]
        stimulus,mean=stimulus_predictions(fit,source[STIM])
        st=pd.Series(stimulus,index=source.index)
        xform=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler())
        model=Ridge(alpha=100.).fit(xform.fit_transform(design.loc[fit.index]),source_residuals(fit))
        x=pd.DataFrame(xform.transform(design),index=source.index)
        pop=pd.Series(model.predict(x.to_numpy()),index=x.index)
        eligible=[q for q in protocol['queries'] if q['name']=='day_1_2_k10' and q['pid'] in fold['inner']]
        if not eligible:
            raise ValueError('V1 method lacks inner calibration panels')
        grid={}
        for alpha in (10.,100.):
            errors=[]
            for panel in eligible:
                ids=panel['calibration']['10']['previous']
                cal=source.loc[ids]
                query=source.loc[panel['query']]
                prior=st.loc[query.index].to_numpy()
                off=(cal.target-st.loc[cal.index]).sum()/(len(ids)+5)
                delta=calibrated(cal,query,st.loc[cal.index].to_numpy(),x,pop,alpha=alpha)
                actual=query.target.to_numpy()
                prediction=np.clip(prior+off+pop.loc[query.index].to_numpy()+delta,1,9)
                errors.append(np.abs(actual-prediction).mean())
            grid[alpha]=float(np.mean(errors))
        alpha=min(grid,key=grid.get)
        table=pd.DataFrame(dict(row_id=held.index,prior=st.loc[held.index],global_mean=mean,
                                direct=mean,correction=pop.loc[held.index]))
        for seed in SEEDS:
            folder=out/f"fold_{fold['fold']}_seed_{seed}"
            folder.mkdir(exist_ok=True)
            table.to_csv(folder/'outer_predictions.csv',index=False)
            np.savez_compressed(folder/'scaled_held_features.npz',rows=held.index.to_numpy(),
                                values=x.loc[held.index].to_numpy(),alpha=alpha)
            joblib.dump(dict(transform=xform,physiological_model=model,inner_scores=grid,alpha=alpha),
                        folder/'linear.joblib')
        print(json.dumps(dict(fold=fold['fold'],alpha=alpha,inner_ids=len(eligible),inner_grid=grid)),flush=True)


if __name__=='__main__':
    main()
