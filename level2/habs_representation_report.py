"""Score frozen HABS queries and plot frequency, region and representation effects."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from habs_representation_models import SEEDS

PRIMARY=('day_1_2_k10',10,'previous')
REFERENCES=('global_mean','stimulus','ratings_only','cdra_neural_v1')
MODELS=('direct','residual','adjusted','residual_ratings','adjusted_ratings')


def dataset(root, models):
    baseline=root/'habs_architecture_baselines'
    rows=pd.read_csv(baseline/'data/rows.csv').set_index('row_id')
    ref=pd.read_csv(baseline/'results/references.csv')
    source=[]
    preds={}
    for meta_path in sorted(models.glob('*/complete.json')):
        info=json.loads(meta_path.read_text())
        name=info['name']
        all_=pd.read_csv(meta_path.parent/'predictions_2026.csv').set_index('row_id').index
        other=[pd.read_csv(meta_path.parent/f'predictions_{seed}.csv').set_index('row_id').loc[all_]
               for seed in SEEDS]
        shape=(len(ref),len(SEEDS))
        offset=(ref.ratings_only-ref.stimulus).to_numpy()[:,None]
        for mode in ('direct','residual','adjusted'):
            p=np.column_stack([df.loc[ref.row_id,mode].to_numpy() for df in other])
            if p.shape!=shape or not np.isfinite(p).all():
                raise ValueError('Prediction matrix differs from the fixed query rows')
            preds[name,mode]=p
            if mode!='direct':
                preds[name,mode+'_ratings']=p+offset
        for d in info['scores']:
            source.append(dict(representation=name,dimension=info['features'],**d))
    return rows,ref,preds,source


def sample_weights(n):
    return np.random.default_rng(2026).multinomial(n,np.full(n,1./n),size=5000)/n


def interval(delta,weights):
    return np.quantile(weights @ delta,[.025,.975]).tolist()


def participants(errors,pid):
    return pd.DataFrame(errors).groupby(pid).mean()


def alignment(rows, target, prior, prediction, names):
    rng=np.random.default_rng(2026)
    observed, null=[],[]
    sorted_rows=rows.assign(slot=np.arange(len(rows))).sort_values('window_relative_start_s')
    for _,g in sorted_rows.groupby(['participant_id','day'],sort=True):
        idx=g.slot.to_numpy()
        component=prediction[idx]
        score=np.clip(prior[idx,None]+component,1,9)
        observed.append(np.abs(target[idx,None]-score).mean(axis=0))
        shifts=rng.integers(1,len(idx),size=999)
        offsets=(np.arange(len(idx))[None,:]+shifts[:,None])%len(idx)
        perm=np.clip(prior[idx][None,:,None]+component[offsets],1,9)
        null.append(np.abs(perm-target[idx][None,:,None]).mean(axis=1))
    null=np.stack(null).mean(axis=0)
    observed=np.stack(observed).mean(axis=0)
    answer=[]
    for i,name in enumerate(names):
        answer.append(dict(representation=name,actual=float(observed[i]),
            null_median=float(np.median(null[:,i])),
            difference=float(observed[i]-np.median(null[:,i])),
            empirical_p_lower=float((1+(null[:,i]<=observed[i]).sum())/1000)))
    order=np.argsort([r['empirical_p_lower'] for r in answer])
    adjusted=np.maximum.accumulate([answer[j]['empirical_p_lower']*(len(order)-k)
                                    for k,j in enumerate(order)]).clip(0,1)
    for j,value in zip(order,adjusted):
        answer[j]['holm_p']=float(value)
    return answer


def aggregate(rows,ref,preds):
    data=[]
    primary=None
    doses=[]
    for k,g in ref.groupby(['panel','dose','arm']):
        p=g.index.to_numpy()
        meta=rows.loc[g.row_id]
        y=meta.target.to_numpy()
        pid=meta.participant_id.to_numpy()
        if not np.isfinite(y).all() or len(set(pid))<1:
            raise ValueError('Unmatched query outcomes')
        combined={('reference',m):g[m].to_numpy() for m in REFERENCES}
        combined.update({key:array[p].mean(axis=1) for key,array in preds.items()})
        keys=list(combined)
        raw=np.column_stack([combined[key] for key in keys])
        by_id=participants(np.abs(y[:,None]-np.clip(raw,1,9)),pid)
        n=len(by_id)
        weights=sample_weights(n)
        st=by_id.iloc[:,keys.index(('reference','stimulus'))].to_numpy()
        rated=by_id.iloc[:,keys.index(('reference','ratings_only'))].to_numpy()
        digest=hashlib.sha256(','.join(map(str,sorted(g.row_id))).encode()).hexdigest()
        full_data=by_id.iloc[:,keys.index(('spectral_all','adjusted_ratings'))].to_numpy()
        primary_delta=[]
        for i,key in enumerate(keys):
            result=by_id.iloc[:,i].to_numpy()
            ds,dr=result-st,result-rated
            record=dict(panel=k[0],dose=int(k[1]),arm=k[2],representation=key[0],mode=key[1],
                        participants=n,queries=len(y),query_sha256=digest,macro_mae=float(result.mean()),
                        delta_stimulus=float(ds.mean()),ci_stimulus=interval(ds,weights),
                        delta_ratings=float(dr.mean()),ci_ratings=interval(dr,weights))
            if key in preds:
                seed=participants(np.abs(y[:,None]-np.clip(preds[key][p],1,9)),pid)
                record['seed_macro_mae']=dict(zip(map(str,SEEDS),seed.mean(axis=0).to_list()))
            if key[1]=='adjusted_ratings':
                effect=result-full_data
                record['delta_full_spectrum']=float(effect.mean())
                record['ci_full_spectrum']=interval(effect,weights)
            if k==PRIMARY and key[1]=='adjusted_ratings':
                primary_delta.append((key,ds,dr))
                record['adjusted_minus_residual']=float((result-by_id.iloc[:,keys.index((key[0],'residual_ratings'))]).mean())
                record['adjusted_minus_residual_ci']=interval(
                    result-by_id.iloc[:,keys.index((key[0],'residual_ratings'))].to_numpy(),weights)
            data.append(record)
        if k==PRIMARY:
            candidates=[(key,ds,dr) for key,ds,dr in primary_delta
                        if key[0]!='spectral_alignment_shuffled']
            family=np.column_stack([delta for _,ds,dr in candidates for delta in (ds,dr)])
            truth=family.mean(axis=0)
            centered=weights@family-truth
            scale=centered.std(axis=0).clip(1e-10)
            factor=np.quantile(np.max(np.abs(centered/scale),axis=1),.95)
            map_effect={}
            for j,(key,_,_) in enumerate(candidates):
                map_effect[key[0]]={f'{ref_name}_simultaneous_ci':
                    [float(truth[2*j+i]-factor*scale[2*j+i]),float(truth[2*j+i]+factor*scale[2*j+i])]
                    for i,ref_name in enumerate(('stimulus','ratings'))}
            omissions=[(j,key) for j,key in enumerate(keys)
                       if key[0].startswith('without_') and key[1]=='adjusted_ratings']
            omission_family=by_id.iloc[:,[j for j,_ in omissions]].to_numpy()-full_data[:,None]
            omission_mean=omission_family.mean(axis=0)
            boot_error=weights@omission_family-omission_mean
            scale=boot_error.std(axis=0).clip(1e-10)
            multiplier=np.quantile(np.abs(boot_error/scale).max(axis=1),.95)
            omission_ci={key[0]:[float(omission_mean[i]-multiplier*scale[i]),
                                 float(omission_mean[i]+multiplier*scale[i])]
                        for i,(_,key) in enumerate(omissions)}
            for record in data:
                if (record['panel'],record['dose'],record['arm'])==PRIMARY and record['mode']=='adjusted_ratings':
                    record.update(map_effect.get(record['representation'],{}))
                    if record['representation'] in omission_ci:
                        record['omission_simultaneous_ci']=omission_ci[record['representation']]
            names=[key[0] for key,_,_ in primary_delta]
            correction=np.column_stack([combined[name,'adjusted']-g.stimulus.to_numpy() for name in names])
            primary=dict(participants=n,queries=len(y),query_sha256=digest,
                         primary_family_size=family.shape[1],
                         alignment=alignment(meta,y,g.ratings_only.to_numpy(),correction,names))
    return data,primary


def clean(name):
    lookup={'band_logcov_regional':'Band-specific log covariance','dwpli_regional':'Regional lagged connectivity',
            'embeddings_internal':'Frozen TSMMF','labram_author_embeddings':'Author LaBraM',
            'spectral_all':'All-channel spectrum','spectral_alignment_shuffled':'Shifted spectral control'}
    return lookup.get(name,name.replace('_',' '))


def figures(results,out):
    main=[d for d in results if (d['panel'],d['dose'],d['arm'])==PRIMARY]
    kinds=('spectral_all','band_logcov_regional','dwpli_regional','embeddings_internal',
           'labram_author_embeddings','spectral_alignment_shuffled')
    table=pd.DataFrame(main)
    tab=table.loc[table.representation.isin(kinds)]
    fig,ax=plt.subplots(figsize=(9.8,5.0),layout='constrained')
    for pos,(name,rows) in enumerate(tab.groupby('representation',sort=False)):
        for j,(mode,color) in enumerate([('direct','#b87742'),('residual','#5b8798'),
                                         ('adjusted_ratings','#264f78')]):
            d=rows.loc[rows['mode'].eq(mode)].iloc[0]
            y=pos+(j-1)*.21
            low,high=d.ci_ratings
            ax.errorbar(d.delta_ratings,y,xerr=[[d.delta_ratings-low],[high-d.delta_ratings]],
                fmt='o',color=color,capsize=2,label=mode.replace('_',' ') if pos==0 else None)
    ax.axvline(0,ls='--',color='#46525b')
    ax.set_yticks(range(tab.representation.nunique()),[clean(k) for k in tab.representation.unique()])
    ax.invert_yaxis()
    ax.set_xlabel('Paired ΔMAE versus ratings only (negative favors physiology)')
    ax.set_title('HABS representation comparisons · 16 participants, 626 queries')
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.15)
    fig.savefig(out/'representation_effects.png',dpi=190,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    selections=table.loc[table['mode'].eq('adjusted_ratings') & table.representation.str.startswith('without_')]
    fig,ax=plt.subplots(figsize=(8.5,5.2),layout='constrained')
    points=selections.delta_full_spectrum.to_numpy()
    lo,hi=np.array(selections.omission_simultaneous_ci.tolist()).T
    ax.errorbar(points,range(len(points)),xerr=[points-lo,hi-points],fmt='o',color='#264f78',capsize=3)
    ax.axvline(0,ls='--',color='#46525b')
    ax.set_yticks(range(len(points)),[clean(k) for k in selections.representation])
    ax.set_xlabel('Paired ΔMAE versus full-spectrum physiology plus ratings')
    ax.set_title('Frequency-band and electrode-region omissions\nSimultaneous 95% participant-bootstrap intervals')
    ax.spines[['top','right']].set_visible(False)
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.15)
    fig.savefig(out/'spectral_ablations.png',dpi=190,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    root=Path(__file__).resolve().parents[1]/'reports'
    rows, ref, p, source=dataset(root,a.out/'models')
    result,main=aggregate(rows,ref,p)
    pd.DataFrame(result).to_csv(a.out/'matched_results.csv',index=False)
    pd.DataFrame(source).to_csv(a.out/'nested_source_scores.csv',index=False)
    (a.out/'evaluation.json').write_text(json.dumps(dict(primary=main,results=result,
                                  grouped_source_results=source),indent=2,allow_nan=False))
    figures(result,a.out)


if __name__=='__main__':
    main()
