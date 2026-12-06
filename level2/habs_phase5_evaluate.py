"""Evaluate nested held-participant predictions on the frozen HABS query panels."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from crossday_full_design import sha256
from habs_phase5_protocol import SEEDS

PRIMARY=('day_1_2_k10',10,'previous')
MODES=('direct','residual','ratings_residual','fewshot_residual')


def read_predictions(root, rows, protocol):
    outcome={}
    meta=[]
    for track in sorted((root/'training').iterdir()):
        for recipe in sorted(track.iterdir()):
            if not recipe.is_dir():
                continue
            result=[]
            for seed in SEEDS:
                parts=[]
                for fold in protocol['folds']:
                    target=recipe/f"fold_{fold['fold']}_seed_{seed}"
                    path=target/'outer_predictions.csv'
                    if not path.is_file():
                        raise ValueError(f'Incomplete nested fold, {path.parent}')
                    p=pd.read_csv(path).set_index('row_id')
                    expected=rows.index[rows.participant_id.isin(fold['outer'])]
                    if set(expected)!=set(p.index) or not p.index.is_unique:
                        raise ValueError('Outer predictions do not match their participant fold')
                    if track.name not in ('ablations','attribution','v1_refit'):
                        state=json.loads((target/'complete.json').read_text())
                        if sha256(target/'model.pt')!=state['checkpoint_sha256'] or sha256(path)!=state['rows_sha256']:
                            raise ValueError('A fit artifact differs from its training provenance')
                        meta.append(dict(track=track.name,recipe=recipe.name,seed=seed,fold=fold['fold'],**{
                            k:v for k,v in state.items() if k not in ('recipe',)}))
                    parts.append(p)
                result.append(pd.concat(parts).loc[rows.index])
            key=track.name+'/'+recipe.name
            outcome[key]={m:np.column_stack([p[m] for p in result]) for m in ('prior','global_mean','direct','correction')}
            if track.name=='v1_refit':
                matrices=[]
                for fold in protocol['folds']:
                    from_file=np.load(recipe/f"fold_{fold['fold']}_seed_{SEEDS[0]}"/'scaled_held_features.npz')
                    table=pd.DataFrame(from_file['values'],index=from_file['rows'])
                    table['alpha']=float(from_file['alpha'])
                    matrices.append(table)
                ordered=pd.concat(matrices).loc[rows.index]
                outcome[key]['features']=ordered.drop(columns='alpha').to_numpy()
                outcome[key]['alpha']=ordered.alpha.to_numpy()
    prior=next(iter(outcome.values()))['prior']
    if not all(np.allclose(v['prior'],prior,atol=1e-10) for v in outcome.values()) or not np.allclose(prior[:,0],prior[:,1]):
        raise ValueError('Fold-local stimulus reference differs across models')
    return outcome,meta


def weights(n):
    return np.random.default_rng(2026).multinomial(n,np.full(n,1/n),size=5000)/n


def interval(paired, draw):
    return np.quantile(draw@paired,[.025,.975]).tolist()


def s_rho(y,p):
    flat=y.copy()
    if len(np.unique(y))<2 or len(np.unique(p))<2:
        return np.nan
    return float(np.corrcoef(rankdata(flat),rankdata(p))[0,1])


def panel_predictions(rows,p,panel,cal,dose,arm,neural):
    q=np.array([p[i] for i in panel['query']])
    cal=np.array([p[i] for i in cal],dtype=int)
    ratings=rows.target.to_numpy()
    prior=next(iter(neural.values()))['prior'][:,0]
    if len(cal)!=dose or set(cal)&set(q):
        raise ValueError('Frozen calibration identities differ')
    offset=float((ratings[cal]-prior[cal]).sum()/(dose+5))
    global_mean=next(iter(neural.values()))['global_mean'][:,0]
    predictions={('reference','global'):np.tile(global_mean[q,None],(1,2)),
                 ('reference','stimulus'):np.tile(prior[q,None],(1,2)),
                 ('reference','ratings'):np.tile(prior[q,None]+offset,(1,2))}
    for name,v in neural.items():
        correction=v['correction']
        if not name.startswith(('ablations/','attribution/','v1_refit/')):
            predictions[name,'direct']=v['direct'][q]
        predictions[name,'residual']=prior[q,None]+correction[q]
        predictions[name,'ratings_residual']=prior[q,None]+offset+correction[q]
        if name.startswith(('ablations/','attribution/')):
            continue
        if name.startswith('v1_refit/'):
            if len(cal)>0:
                profile=v['features'][cal]
                center=profile.mean(axis=0)
                response=ratings[cal]-prior[cal]-correction[cal,0]
                adapter=Ridge(alpha=v['alpha'][cal[0]],fit_intercept=False).fit(
                    profile-center,response-response.mean())
                changes=adapter.predict(v['features'][q]-center)
            else:
                changes=np.zeros(len(q))
            predictions[name,'fewshot_residual']=prior[q,None]+offset+correction[q]+changes[:,None]
            continue
        cal_fit=correction[cal]
        delta=ratings[cal,None]-prior[cal,None]-offset-cal_fit
        slope=(cal_fit*delta).sum(axis=0)/(30+np.square(cal_fit).sum(axis=0))
        predictions[name,'fewshot_residual']=prior[q,None]+offset+correction[q]*(1+slope.clip(-1,1))
    return q,predictions


def aggregate(root,rows,protocol,neural,meta):
    idx={i:j for j,i in enumerate(rows.index)}
    cells=defaultdict(list)
    for p in protocol['queries']:
        for dose,arms in p['calibration'].items():
            for arm,cal in arms.items():
                q,pred=panel_predictions(rows,idx,p,cal,int(dose),arm,neural)
                cells[p['name'],int(dose),arm].append((p['pid'],q,pred))
    summaries=[]
    shuffle=[]
    for panel,samples in sorted(cells.items()):
        keys=list(samples[0][2])
        pred=np.concatenate([np.stack([s[2][k] for k in keys],axis=1) for s in samples],axis=0)
        q=np.concatenate([s[1] for s in samples])
        target=rows.target.to_numpy()[q]
        groups=rows.participant_id.to_numpy()[q]
        yhat=np.clip(pred.mean(axis=-1),1,9)
        differences=target[:,None]-yhat
        abs_error=np.abs(differences)
        by_id=pd.DataFrame(abs_error).groupby(groups).mean()
        n=len(by_id)
        draw=weights(n)
        st,rt=(by_id.iloc[:,keys.index(('reference',x))].to_numpy() for x in ('stimulus','ratings'))
        digest=hashlib.sha256(','.join(map(str,sorted(rows.index[q]))).encode()).hexdigest()
        entries={}
        for j,key in enumerate(keys):
            delta=by_id.iloc[:,j].to_numpy()
            ds,dr=delta-st,delta-rt
            ranks=[s_rho(target[groups==p],yhat[groups==p,j]) for p in by_id.index]
            x=np.abs(target[:,None]-np.clip(pred[:,j],1,9))
            seed_mae=pd.DataFrame(x).groupby(groups).mean().mean().tolist()
            effect=float(dr.mean()/dr.std(ddof=1)) if n>1 and dr.std(ddof=1)>0 else None
            record=dict(panel=panel[0],dose=panel[1],arm=panel[2],method=key[0],mode=key[1],
                        participants=n,queries=len(q),query_sha256=digest,mae=float(delta.mean()),
                        rmse=float(np.sqrt(np.mean(differences[:,j]**2))),
                        within_id_spearman=float(np.nanmean(ranks)) if np.isfinite(ranks).any() else None,
                        seed_mae=dict(zip(map(str,SEEDS),seed_mae)),
                        delta_stimulus=float(ds.mean()),delta_ratings=float(dr.mean()),
                        std_paired_effect_ratings=effect,rating_ci95=interval(dr,draw),stimulus_ci95=interval(ds,draw))
            entries[key]=record
            summaries.append(record)
        if panel==PRIMARY:
            family=[k for k in keys if not k[0].startswith(('reference','ablations/','attribution/'))
                    and k[0]!='crossday/frozen_tsmmf' and k[1]=='ratings_residual']
            offsets=np.column_stack([by_id.iloc[:,keys.index(k)].to_numpy()-base for k in family for base in (st,rt)])
            truth=offsets.mean(axis=0)
            d=draw@offsets-truth
            scale=d.std(axis=0).clip(1.e-10)
            mult=np.quantile(np.max(np.abs(d/scale),axis=1),.95)
            for i,key in enumerate(family):
                for j,name in enumerate(('stimulus','ratings')):
                    point=2*i+j
                    entries[key][name+'_simultaneous_ci']=[float(truth[point]-mult*scale[point]),float(truth[point]+mult*scale[point])]
            follow=[(k[0],'fewshot_residual') for k in family]
            fdraw=np.column_stack([by_id.iloc[:,keys.index(k)].to_numpy()-ref for k in follow for ref in (st,rt)])
            mean=fdraw.mean(axis=0)
            boot=draw@fdraw-mean
            scale=boot.std(axis=0).clip(1.e-10)
            quant=np.quantile(np.max(np.abs(boot/scale),axis=1),.95)
            for i,key in enumerate(follow):
                for j,name in enumerate(('stimulus','ratings')):
                    v=2*i+j
                    entries[key][name+'_simultaneous_ci']=[float(mean[v]-quant*scale[v]),float(mean[v]+quant*scale[v])]
            rng=np.random.default_rng(2026)
            prior_idx=keys.index(('reference','ratings'))
            for key in family:
                ix=keys.index(key)
                baseline=pred[:,prior_idx].mean(axis=1)
                correction=pred[:,ix].mean(axis=1)-baseline
                observed=float(by_id.iloc[:,ix].mean())
                null=[]
                for pid in by_id.index:
                    rr=np.where(groups==pid)[0]
                    rr=rr[np.argsort(rows.iloc[q[rr]].window_relative_start_s.to_numpy())]
                    shifts=rng.integers(1,len(rr),size=999)
                    ordered=rr[(np.arange(len(rr))[None,:]+shifts[:,None])%len(rr)]
                    perm=np.clip(baseline[rr][None,:]+correction[ordered],1,9)
                    null.append(np.abs(target[rr][None,:]-perm).mean(axis=1))
                dist=np.mean(null,axis=0)
                shuffle.append(dict(method=key[0],observed=observed,null_median=float(np.median(dist)),
                                    p_lower=float((1+(dist<=observed).sum())/1000)))
            order=np.argsort([x['p_lower'] for x in shuffle])
            h=np.maximum.accumulate([shuffle[j]['p_lower']*(len(order)-i) for i,j in enumerate(order)]).clip(0,1)
            for i,v in zip(order,h):
                shuffle[i]['holm_p']=float(v)
            # Compare rest conditioning and dense transfer with their task-only controls.
            component=[]
            for left,right in [('rest/rest_concat','rest/task'),('rest/quality','rest/task'),
                               ('rest/film','rest/task'),('transfer/last_two','transfer/mean'),
                               ('transfer/lora','transfer/mean'),('transfer/patch_attention_full','transfer/mean'),
                               ('crossday/episodic','crossday/task'),('crossday/invariant','crossday/task'),
                               ('crossday/contrastive','crossday/task'),('crossday/past_session_norm','crossday/task')]:
                l,r=(left,'ratings_residual'),(right,'ratings_residual')
                vector=by_id.iloc[:,keys.index(l)].to_numpy()-by_id.iloc[:,keys.index(r)].to_numpy()
                entries[l].update(comparator=right,delta_comparator=float(vector.mean()),
                                  comparator_ci95=interval(vector,draw))
                component.append((l,vector))
            vector=np.column_stack([x for _,x in component])
            mean=vector.mean(axis=0)
            boot=draw@vector-mean
            sd=boot.std(axis=0).clip(1.e-10)
            limit=np.quantile(np.max(np.abs(boot/sd),axis=1),.95)
            for i,(key,_) in enumerate(component):
                entries[key]['comparator_simultaneous_ci']=[float(mean[i]-limit*sd[i]),float(mean[i]+limit*sd[i])]
            # Matched, participant-paired central omission versus size controls.
            ablation=[k for k in keys if k[1]=='ratings_residual' and k[0].startswith('ablations/')]
            for k in ablation:
                dimensions=k[0].rsplit('pca',1)[-1]
                base=by_id.iloc[:,keys.index((f'ablations/all_pca{dimensions}','ratings_residual'))].to_numpy()
                delta=by_id.iloc[:,keys.index(k)].to_numpy()-base
                entries[k]['delta_full_spectrum']=float(delta.mean())
                entries[k]['ci_full_spectrum']=interval(delta,draw)
    pd.DataFrame(summaries).to_csv(root/'matched_development_results.csv',index=False)
    pd.DataFrame(meta).to_csv(root/'training_provenance.csv',index=False)
    (root/'evaluation.json').write_text(json.dumps(dict(primary=PRIMARY,results=summaries,trial_alignment=shuffle),indent=2,allow_nan=False))


def reliability(rows):
    d=rows.reset_index()
    matched={}
    for col in ('video','video_theme'):
        g=d.loc[d.day.isin([1,2])].groupby(['participant_id',col,'day']).target.mean().unstack()
        if len(g.columns)<2:
            matched[col]={'pairs':0}
            continue
        repeat=g.dropna().reset_index()
        per=[]
        for _,part in repeat.groupby('participant_id'):
            per.append(dict(abs_diff=float(np.abs(part[1]-part[2]).mean()),rho=s_rho(part[1].to_numpy(),part[2].to_numpy())))
        df=pd.DataFrame(per)
        matched[col]=dict(pairs=len(repeat),participants=len(df),
                          mean_abs_day_difference=float(df.abs_diff.mean()) if len(df) else None,
                          participants_with_rank_information=int(df.rho.notna().sum()) if len(df) else 0,
                          mean_within_id_rank_correlation=float(df.rho.mean()) if len(df) and df.rho.notna().any() else None)
    return matched


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    root=a.root
    protocol=json.loads((root/'protocol/frozen_internal.json').read_text())
    rows=pd.read_csv(root/'protocol/source_internal.csv').set_index('row_id')
    models,meta=read_predictions(root,rows,protocol)
    aggregate(root,rows,protocol,models,meta)
    (root/'rating_reliability.json').write_text(json.dumps(reliability(rows),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
