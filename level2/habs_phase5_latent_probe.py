"""Probe learned cross-day latents without retraining or allocating a GPU."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
import torch

from habs_embedding_information import centroid, macro_accuracy
from habs_phase5_protocol import SEEDS
from habs_phase5_train import Predictor, order_inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    r=a.root
    rows=pd.read_csv(r/'protocol/source_internal.csv')
    protocol=json.loads((r/'protocol/frozen_internal.json').read_text())
    native=r.parent/'research_phase4/foundation'
    x=np.load(native/'labram_author_embeddings.npy')[rows.slot.to_numpy()]
    zero=torch.zeros(len(x),4)
    rest=torch.zeros_like(torch.tensor(x))
    pid=rows.participant_id.to_numpy()
    day=rows.day.to_numpy()
    coh=rows.cohort.to_numpy()
    theme=rows.video_theme.fillna('unknown').to_numpy()
    ordered=rows.sort_values('window_relative_start_s').groupby(['participant_id','day']).cumcount()
    even=ordered.reindex(rows.index).to_numpy()%2==0
    session=(rows.participant_id+':'+rows.day.astype(str)).to_numpy()
    out=[]
    for name in ('task','past_session_norm','invariant','contrastive','episodic'):
        data=torch.tensor(order_inputs(rows,x) if name=='past_session_norm' else x)
        for fold in protocol['folds']:
            fit=rows.participant_id.isin(fold['fit']).to_numpy()
            held=rows.participant_id.isin(fold['outer']).to_numpy()
            for seed in SEEDS:
                checkpoint=r/'training/crossday'/name/f"fold_{fold['fold']}_seed_{seed}"/'model.pt'
                saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
                model=Predictor(name,200,native).eval()
                model.load_state_dict(saved['model'])
                bundle=saved['feature']
                inputs=((data-bundle['mean'])/bundle['scale']).clamp(-8,8)
                with torch.inference_mode():
                    _,latent=model(inputs,rest,zero)
                z=StandardScaler().fit(latent[fit]).transform(latent)
                f=fit & np.isin(day,[1,2])
                h=held & np.isin(day,[1,2])
                dec=RidgeClassifier(alpha=1000.,class_weight='balanced').fit(z[f],day[f]).predict(z[h])
                day_info=macro_accuracy(day[h],dec,pid[h],2)
                cohort_info=centroid(z,fit,held,coh,pid)
                people=centroid(z,held&(day==1),held&(day>1),pid,pid)
                sessions=centroid(z,held&even,held&~even,session,pid)
                stimuli=centroid(z,fit,held,theme,pid)
                out.append(dict(recipe=name,fold=fold['fold'],seed=seed,day=day_info,
                                cohort=cohort_info,participant=people,session=sessions,stimulus_theme=stimuli))
    result={}
    for name in {x['recipe'] for x in out}:
        records=[x for x in out if x['recipe']==name]
        result[name]={k:float(np.mean([x[k]['participant_macro_accuracy'] for x in records]))
                      for k in ('day','cohort','participant','session','stimulus_theme')}
    (r/'latent_probes.json').write_text(json.dumps(dict(fits=out,means=result),indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
