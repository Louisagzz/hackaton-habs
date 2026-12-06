"""One bounded theme-held-out analysis from the authorized Level 1 caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SENSORY

TARGETS = ['rating_arousal', 'rating_valence']
KEY = ['participant_id', 'video']
BASE = ['participant_id', 'day', 'start_marker', 'video', 'event_uid', 'window_valid',
        'rest_baseline_prevideo', 'available_eeg', 'available_resp', 'available_gsr']
EEG = [f'eeg__{ch}__logpower_{b}' for ch in ['Fp1','Fp2','F3','F4','C3','C4','P3','P4']
       for b in ['delta','theta','alpha','beta','gamma_low']]
RESP = ['resp__std','resp__iqr','resp__robust_amplitude','resp__trend_AU_s']
GSR = ['gsr__tonic_median','gsr__tonic_iqr','gsr__trend_uS_s',
       'gsr__candidate_peak_count','gsr__candidate_peak_prominence_mean']
ALPHAS = [0.1,1,10,100,1000]
MODELS = ['B0','S','P','S+P']


def unique_index(table, key):
    out = table.set_index(key)
    if not out.index.is_unique:
        raise ValueError(f'Nonunique key {key}')
    return out


def development(root):
    p=root/'reports/research/crossday_private'
    m=json.loads((p/'full_waveform_manifest_internal.json').read_text())
    assignments=pd.read_csv(root/'reports/eda/splits_internal/participant.csv',usecols=['participant_id','split'])
    allowed={(r['participant_id'],int(r['day'])) for r in m['participants'] if r['split'] in {'train','validation'}}
    ids={role:{r['participant_id'] for r in m['participants'] if r['split']==role} for role in ['train','validation']}
    assert len(allowed)==226 and tuple(map(len,ids.values()))==(87,21)
    reserved=set(assignments.loc[assignments.split.eq('test'),'participant_id'])
    assert len(reserved)==74 and not reserved.intersection(set.union(*ids.values())) and not ids['train']&ids['validation']

    def select(path, columns):
        chunks=pd.read_csv(path,usecols=columns,chunksize=6000,na_values=['TESTSUBJECT'])
        return pd.concat(chunk[[k in allowed for k in zip(chunk.participant_id,chunk.day)]] for chunk in chunks)
    effects=select(p/'full_extraction/event_features_internal.csv',BASE+EEG+RESP+GSR)
    labels=select(root/'data/labels_train.csv',KEY+['day','start_marker','end_marker']+TARGETS)
    label_keys=KEY+['day','start_marker']
    assert effects.event_uid.is_unique
    labels=labels.drop_duplicates(label_keys,keep=False)
    ends=unique_index(pd.read_csv(root/'data/markers.csv'),'Start Marker')['End Marker']
    labels=labels[labels.start_marker.map(ends).eq(labels.end_marker)]
    labels=labels[labels[TARGETS].apply(lambda col: col.between(1,9)).all(axis=1)]
    events=effects[effects.window_valid.eq(True)&effects.rest_baseline_prevideo.eq(True)]
    return events,labels,ids


def sensory(path,catalog):
    d=pd.read_csv(path)
    d['join']=d.video.str.casefold()
    d=unique_index(d,'join')
    d=d.join(catalog[['canonical','theme']],how='left')
    if d.canonical.isna().any():
        raise ValueError('Unmapped sensory rows')
    valid=d[SENSORY].replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
    qc=dict(decoded_files=len(d),complete_six_features=int(valid.sum()),
            files_without_audio_features=int(d[['loud_mean','loud_peak']].isna().any(axis=1).sum()),
            decode_errors=int(d['error'].notna().sum()) if 'error' in d else 0,
            fps_available=int(d.fps.notna().sum()),duration_available=int(d.file_s.notna().sum()))
    return unique_index(d.loc[valid],'canonical')[SENSORY+['theme']],qc


def donors(events, block, needs_gsr=False):
    flags=events.available_eeg.eq(True)&events.available_resp.eq(True)
    if needs_gsr:
        flags &= events.available_gsr.eq(True)
    values=events.loc[flags,KEY+block].replace([np.inf,-np.inf],np.nan).dropna(subset=block)
    return values.groupby(KEY,as_index=False)[block].mean()


def assemble(d,target,s,voters=5,n_donors=None):
    if n_donors:
        # Stable ordering independent of the sensory features and rating outcomes.
        d=d.assign(order=d.participant_id.map(lambda v:hashlib.sha256(('2026:'+v).encode()).hexdigest()))
        d=d.sort_values('order').groupby('video').head(n_donors).drop(columns='order')
    donors=d.groupby('video').participant_id.nunique().rename('donors')
    physiology=d.drop(columns='participant_id').groupby('video').mean()
    target=target.groupby(KEY,as_index=False)[TARGETS].mean()
    raters=target.groupby('video').participant_id.nunique().rename('raters')
    rating=target.groupby('video')[TARGETS].mean()
    frame=s.join([physiology,donors,rating,raters],how='inner')
    return frame[(frame.donors>=voters)&(frame.raters>=5)]


def outer_assignments(d):
    folds=np.full(len(d),-1)
    for k,(fit,test) in enumerate(GroupKFold(5).split(d,groups=d.theme)):
        assert set(d.theme.iloc[fit]).isdisjoint(d.theme.iloc[test])
        folds[test]=k
    assert min(folds)==0
    return dict(zip(d.theme,folds))


def predict(x,y,groups,folds):
    pred=np.full((len(y),len(MODELS)),np.nan)
    for k in sorted(set(folds)):
        train,test=np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
        assert not set(groups[train]).intersection(groups[test])
        pred[test,0]=y[train].mean()
        inner=list(GroupKFold(3).split(train,groups=groups[train]))
        for col,data in enumerate(x,1):
            def model(a):
                return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=a))
            loss=[]
            for a in ALPHAS:
                sample=[np.abs(y[train[v]]-np.clip(model(a).fit(data[train[t]],y[train[t]]).predict(data[train[v]]),1,9))
                        for t,v in inner]
                loss.append(np.concatenate(sample).mean())
            pred[test,col]=model(ALPHAS[int(np.argmin(loss))]).fit(data[train],y[train]).predict(data[test]).clip(1,9)
    assert np.isfinite(pred).all()
    return pred


def stats(y, pred):
    error=y[...,None]-pred
    mse=np.mean(error**2,axis=-2)
    variance=np.var(y,axis=-1)[...,None]
    return np.stack((np.mean(abs(error),axis=-2),mse**.5,1-mse/variance),axis=-2)


def evaluation(d,block,folds,n_boot=4000):
    columns=[SENSORY,block,SENSORY+block]
    x=[d[cols].to_numpy() for cols in columns]
    groups=d.theme.to_numpy()
    assignments=d.theme.map(folds)
    if assignments.isna().any():
        raise ValueError('Sensitivity contains a theme outside the frozen map')
    rng=np.random.default_rng(2026)
    themed=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    indices=[np.concatenate([themed[i] for i in r]) for r in rng.integers(len(themed),size=(n_boot,len(themed)))]
    result={'videos':len(d),'themes':len(themed),'viewers':{
        k:[int(d[k].min()),float(d[k].median()),int(d[k].max())] for k in ('donors','raters')},'targets':{}}
    contrasts=[]
    points=[]
    for target in TARGETS:
        y=d[target].to_numpy()
        predictions=predict(x,y,groups,assignments.to_numpy())
        point=stats(y,predictions)
        boot=np.stack([stats(y[i],predictions[i]) for i in indices])
        # Every bootstrap draw repeats identical videos across model comparisons.
        differences=boot[:,:,3]-boot[:,:,1]
        point_delta=point[:,3]-point[:,1]
        record=result['targets'][target]={}
        for j,key in enumerate(MODELS):
            record[key]={'mae':float(point[0,j]),'rmse':float(point[1,j]),'r2':float(point[2,j]),
                         'spearman':float(spearmanr(y,predictions[:,j]).statistic)}
        record['combined_minus_sensory']={
            m:{'delta':float(point_delta[i]),'paired_95':np.quantile(differences[:,i],[.025,.975]).tolist()}
            for i,m in enumerate(['mae','rmse','r2'])
        }
        contrasts.extend([differences[:,0],differences[:,2]])
        points.extend([point_delta[0],point_delta[2]])
    draw=np.column_stack(contrasts)-points
    sd=draw.std(axis=0).clip(1e-12)
    factor=np.quantile(np.max(abs(draw/sd),axis=1),.95)
    intervals=np.column_stack((np.array(points)-factor*sd,np.array(points)+factor*sd))
    for i,target in enumerate(TARGETS):
        for j,metric in enumerate(['mae','r2']):
            result['targets'][target]['combined_minus_sensory'][metric]['simultaneous_95']=intervals[2*i+j].tolist()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    os.umask(0o077)
    private=a.output/'private'
    events,labels,ids=development(a.workspace)
    catalog=pd.read_csv(a.workspace/'data/videos/videos.csv',usecols=['video','path'])
    catalog['join']=catalog.video.str.casefold()
    catalog['canonical']=catalog.video
    catalog['theme']=catalog.path.map(lambda p:PurePosixPath(p).parent.name)
    catalog=unique_index(catalog,'join')
    full,qc= sensory(private/'sensory_10.25_internal.csv',catalog)
    short,qs= sensory(private/'sensory_8_internal.csv',catalog)
    simultaneous_assets=full.index.intersection(short.index)
    core=donors(events,EEG+RESP)
    joint=assemble(core,labels,full)
    fold=outer_assignments(joint)
    shared_window=joint.index.intersection(simultaneous_assets)
    report={'sensory':{'opening_10.25_s':qc,'opening_8_s':qs,'catalog_assets':len(catalog),
                      'dev_rated_videos':labels.video.nunique(),'development_rating_ids':labels.participant_id.nunique()},
            'scope':{'development_ids':108,'reserved_ids_reopened':0,'raw_target':True},'panels':{}}
    compact=pd.read_csv(private/'compact_internal.csv')
    bounds=compact.drop(columns='trial_marker_duration')
    compact_cols=[c for c in bounds.columns if c.startswith('eeg_')]
    merged=events.merge(bounds,on='event_uid',how='inner',validate='one_to_one')
    need=EEG+RESP+GSR+compact_cols
    multi=donors(merged,need,needs_gsr=True)
    paired=assemble(multi,labels,full).loc[lambda t:t.index.isin(joint.index)]
    subset10=joint[joint.donors>=10].index
    disjoint=assemble(core[core.participant_id.isin(ids['train'])],
                      labels[labels.participant_id.isin(ids['validation'])],full)
    disjoint=disjoint[disjoint.index.isin(joint.index)]
    jobs=[
        ('primary_shared',joint,EEG+RESP),
        ('shared_opening_10.25_s',joint.loc[shared_window],EEG+RESP),
        ('shared_opening_8_s',assemble(core,labels,short).loc[shared_window],EEG+RESP),
        ('shared_verified_gsr',paired,EEG+RESP+GSR),
        ('shared_compact_gsr',paired,compact_cols+RESP+GSR),
        ('distinct_train_donors_validation_raters',disjoint,EEG+RESP),
        ('fixed_5_donors',assemble(core,labels,full,n_donors=5).loc[subset10],EEG+RESP),
        ('fixed_10_donors',assemble(core,labels,full,n_donors=10).loc[subset10],EEG+RESP),
    ]
    for name,panel,block in jobs:
        print(f'{name}: {len(panel)} videos from {panel.theme.nunique()} themes',flush=True)
        if panel.theme.nunique()<5:
            report['panels'][name]={'videos':len(panel),'themes':panel.theme.nunique(),'status':'insufficient themes'}
        else:
            report['panels'][name]=evaluation(panel,block,fold)
    (a.output/'level1_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    rows=[]
    for name,panel in report['panels'].items():
        for target,values in panel.get('targets',{}).items():
            for model in MODELS:
                rows.append(dict(panel=name,target=target,model=model,videos=panel['videos'],
                                 themes=panel['themes'],**values[model]))
    pd.DataFrame(rows).to_csv(a.output/'matched_comparisons.csv',index=False)


if __name__=='__main__':
    main()
