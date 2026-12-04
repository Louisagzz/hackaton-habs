"""Test resting-state covariance alignment against matched unaligned EEG covariance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import gcd
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import resample_poly

from crossday_full_design import frozen_covariates
from crossday_linear import STIM
from habs_architecture_data import FS, LABELS, bdf_samples, digital_window
from habs_architecture_score import paired_limits
from habs_generalization import fit_family, folded_residuals
from pilot import REST_WINDOW, audit_header
from signals import sample_window


def correlation(x):
    normalized=x-x.mean(axis=-1,keepdims=True)
    normalized=normalized/np.sqrt(np.square(normalized).sum(axis=-1,keepdims=True)).clip(1.e-6)
    result=normalized @ np.swapaxes(normalized,-2,-1)
    return .9*result+.1*np.eye(result.shape[-1])


def matrix_function(matrix, function):
    eig, vec=np.linalg.eigh(matrix)
    return (vec*function(eig.clip(1.e-7))[...,None,:])@np.swapaxes(vec,-2,-1)


def reference(selection, channels):
    path=LABELS.parent/selection['metadata_path']
    doc=json.loads(path.read_text())
    segment=doc['dataset_export']['segments']['resting-state']
    emotion=doc['dataset_export']['segments']['emotion-video']
    if segment['metadata_time_origin_s']+segment['duration_s']>emotion['metadata_time_origin_s']:
        raise ValueError('Rest occurs after the query block begins')
    bdf=path.parent/segment['file']
    mapping=json.loads((path.parent/segment['record_map']).read_text())
    with pyedflib.EdfReader(str(bdf)) as reader:
        _, header=audit_header(reader,bdf,mapping,segment,{})
        by_name={c['name']:c for c in header if c['modality']=='EEG'}
        disk,offsets,counts=bdf_samples(bdf,reader)
        result=np.zeros((len(channels),int((REST_WINDOW[1]-REST_WINDOW[0])*FS)))
        good=0
        for j,name in enumerate(channels):
            c=by_name.get(name)
            if c is None or not c['header_ok'] or c['map_unit']!='uV':
                continue
            i=c['index']
            start,end=sample_window(*REST_WINDOW,c['fs'],[c['valid']])
            samples=digital_window(disk,offsets,counts,i,np.arange(start,end))
            low,high=reader.getDigitalMinimum(i),reader.getDigitalMaximum(i)
            if (((samples<=low)|(samples>=high)).mean()>.01 or
                    (np.diff(samples)==0).mean()>=.99 or samples.std()==0):
                continue
            div=gcd(FS,int(c['fs']))
            sig=resample_poly(samples.astype(np.float32),FS//div,int(c['fs'])//div,padtype='line')
            result[j]=sig
            good+=1
    covariance=correlation(result)
    missing=np.diag(covariance)<.2
    covariance[missing,missing]=1.
    return (selection['participant_id'],selection['day']),matrix_function(covariance,lambda q:q**-.5),good


def calculate(x, rest):
    cov=correlation(x.astype(np.float64))
    aligned=rest@cov@rest
    ind=np.triu_indices(x.shape[1])
    return tuple(matrix_function(t,np.log)[:,ind[0],ind[1]].astype(np.float32) for t in (cov,aligned))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    root=Path(__file__).resolve().parents[2]/'reports/habs_architecture_baselines'
    source=root/'data'
    manifest=json.loads((source/'manifest.json').read_text())
    selections=manifest['participants']
    if {x['split'] for x in selections}!={'train','validation'} or len(selections)!=226:
        raise ValueError('Unexpected participant scope')
    rows=pd.read_csv(source/'rows.csv').set_index('row_id')
    covariates=frozen_covariates().set_index('row_id').loc[rows.index]
    rows[STIM]=covariates[STIM]
    rows['rating_arousal']=rows.target
    channels=json.loads((source/'complete.json').read_text())['channels']
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(reference,selections,[channels]*len(selections)))
    matrices={k:v for k,v,_ in records}
    signal=np.load(source/'wave.npy',mmap_mode='r')
    if not np.load(source/'available.npy').all():
        raise ValueError('The matched covariance benchmark requires complete channel observations')
    raw,aligned=[],[]
    for start_idx in range(0,len(rows),128):
        selected=rows.iloc[start_idx:start_idx+128]
        rest=np.stack([matrices[(q.participant_id,q.day)] for q in selected.itertuples()])
        a,b=calculate(signal[start_idx:start_idx+len(selected),0:len(channels)],rest)
        raw.append(a)
        aligned.append(b)
    fit=rows.participant_split.eq('train')
    folds=list(folded_residuals(rows.loc[fit]))
    models={}
    metrics={}
    for name, family in [('unaligned_logcov',raw),('rest_aligned_logcov',aligned)]:
        prediction, detail=fit_family(np.concatenate(family),rows,folds,out,name)
        models.update(prediction)
        metrics[name]=detail
    table=pd.read_csv(root/'results/references.csv')
    summaries=[]
    for (panel,dose,arm),group in table.groupby(['panel','dose','arm']):
        indices=rows.loc[group.row_id]
        y=indices.target.to_numpy()
        baseline=group.ratings_only.to_numpy()
        prior=np.abs(y-np.clip(baseline,1,9))
        for name,prediction in models.items():
            error=np.abs(y-np.clip(baseline+prediction[indices.slot.to_numpy()],1,9))
            by_id=pd.DataFrame(dict(error=error,baseline=prior)).groupby(indices.participant_id.to_numpy()).mean()
            d=by_id.error-by_id.baseline
            rng=np.random.default_rng(2026)
            weights=rng.multinomial(len(d),np.full(len(d),1/len(d)),size=4000)/len(d)
            summaries.append(dict(panel=panel,dose=int(dose),arm=arm,model=name,
                                  mae=float(by_id.error.mean()),delta_ratings=float(d.mean()),
                                  ci95=paired_limits(d,weights),ids=len(d),queries=len(group)))
    report=dict(sessions=len(records),complete_rest_sessions=sum(good==len(channels) for _,_,good in records),
                rest_channel_observations=sum(good for _,_,good in records),channels=len(channels),
                elapsed_s=perf_counter()-start,source_fit=metrics,summary=summaries)
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.DataFrame(summaries).to_csv(out/'matched_results.csv',index=False)
    print(json.dumps({k:v for k,v in report.items() if k!='summary'}),flush=True)


if __name__=='__main__':
    main()
