"""Focused Phase5 sensitivity analyses. Descriptive outcomes only; no BDF reads."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from full_dataset import ROOT,write,save
from deep_stats import cluster_interval

BASE=ROOT/'reports/phase5'


def run():
    labels=pd.read_csv(ROOT/'data/labels_train.csv',na_values=['TESTSUBJECT']).reset_index(names='row_id')
    raw=pd.read_csv(ROOT/'data/labels_train.csv',dtype='string');l=labels.loc[~raw.eq('TESTSUBJECT').any(axis=1)].copy()
    pairs=l[l.rating_valence.between(1,9)&l.rating_arousal.between(1,9)].copy()
    joins=pd.read_csv(ROOT/'reports/eda/annotation_event_joins_internal.csv',usecols=['row_id','join_reason','metadata_session_present'])
    pairs=pairs.merge(joins,on='row_id',validate='one_to_one');pairs['matched']=pairs.join_reason.eq('matched_full')
    results={};d=l.dropna(subset=['self_reported_emotion_1','expected_emotion_label','default_emotion_label']).copy()
    d['mismatch']=d.expected_emotion_label.ne(d.self_reported_emotion_1).astype(float)
    d['source']=d.expected_emotion_source
    d['changed']=d.expected_emotion_label.ne(d.default_emotion_label)
    results['disagreement_macro_ID']=d.groupby('participant_id').mismatch.mean().mean()
    results['disagreement_macro_video']=d.groupby('video').mismatch.mean().mean()
    save(BASE,'expectation_source',d.groupby('source').agg(n=('video','size'),IDs=('participant_id','nunique'),mismatch=('mismatch','mean'),changed=('changed','mean')).reset_index())
    # Category overlap in VA cannot establish category truth or train a model.
    results['expected_within_subjective_ranks']={'first_only':int((d.expected_emotion_label==d.self_reported_emotion_1).sum()),
        'any_rank':int(sum(e in [a,b,c] for e,a,b,c in d[['expected_emotion_label','self_reported_emotion_1','self_reported_emotion_2','self_reported_emotion_3']].itertuples(index=False,name=None))),'paired_rows':len(d)}
    # Reweight both observed groups onto the same cohort×video cells, without pretending missing signals are recovered.
    standard={}
    for target in ['valence','arousal']:
        field='rating_'+target
        cells=pairs.groupby(['cohort','video','matched']).agg(mean=(field,'mean'),n=('row_id','size'),IDs=('participant_id','nunique')).reset_index()
        wide=cells.pivot(index=['cohort','video'],columns='matched',values=['mean','IDs','n']).dropna()
        supported=wide[(wide['IDs'][True]>=5)&(wide['IDs'][False]>=5)]
        weights=(supported['n'][True]+supported['n'][False]);weights=weights/weights.sum()
        standard[target]={'shared_cells_ge5_IDs_each':len(supported),'matched_standardized_mean':float(np.sum(weights*supported['mean'][True])),
            'unmatched_standardized_mean':float(np.sum(weights*supported['mean'][False])),
            'retained_rows':int((supported['n'][True]+supported['n'][False]).sum()),'total_rating_rows':len(pairs)}
    results['selection_standardized_on_overlap']=standard
    # Exact representational resolution, not an invented continuous response precision.
    slider=[]
    for cohort,g in pairs.groupby('cohort'):
        for target in ['valence','arousal']:
            x=g['rating_'+target].to_numpy(float)
            slider.append({'cohort':cohort,'target':target,'n':len(x),'on_0016_grid_fraction':np.isclose((x-1)/.016,np.rint((x-1)/.016),atol=1e-6).mean()})
    save(BASE,'rating_grid_audit',pd.DataFrame(slider))
    # Count genuine pre-video rest opportunities from declared interval geometry.
    sessions=pd.read_csv(BASE/'sessions_internal.csv');pre=0;nonpre=0
    for name in sessions.metadata_path:
        e=json.loads((ROOT/'data'/name).read_text())['dataset_export'];s=e['segments']
        if 'resting-state' in s and 'emotion-video' in s:
            pre+=s['resting-state']['metadata_time_origin_s']+s['resting-state']['duration_s']<=s['emotion-video']['metadata_time_origin_s']
            nonpre+=s['resting-state']['metadata_time_origin_s']+s['resting-state']['duration_s']>s['emotion-video']['metadata_time_origin_s']
    results['rest_prevideo_geometry']={'before':int(pre),'not_before':int(nonpre),'paired_declared_sessions':int(pre+nonpre)}
    results['unknown_cohort_sessions']=int(sessions.cohort.isna().sum())
    c=pd.read_csv(BASE/'channels_internal.csv')
    results['effective_sampling_rate_declarations']={m:{'n':len(g),'min':g.effective_fs.min(),'median':g.effective_fs.median(),'max':g.effective_fs.max()} for m,g in c.groupby('modality')}
    # Metadata/annotation agreement uses exact identified media keys, not a label-recovery heuristic.
    ev=pd.read_csv(ROOT/'reports/eda/metadata_events_internal.csv',usecols=['participant_id','day','start_marker','event_video','metadata_valence','metadata_arousal'])
    ev=ev.rename(columns={'event_video':'video'});key=['participant_id','day','start_marker','video']
    ev=ev[~ev.duplicated(key,keep=False)];merged=pairs[pairs.matched].merge(ev,on=key,how='left',validate='many_to_one')
    results['metadata_annotation_value_concordance']={}
    for target in ['valence','arousal']:
        a=pd.to_numeric(merged['metadata_'+target],errors='coerce');b=merged['rating_'+target];valid=a.notna()&b.notna()
        results['metadata_annotation_value_concordance'][target]={'matched_pairs':len(merged),'metadata_value_available':int(valid.sum()),'agreement_at_1e_6':int(np.isclose(a[valid],b[valid],atol=1e-6,rtol=0).sum()),'median_absolute_difference':float((a[valid]-b[valid]).abs().median()) if valid.any() else None}
    # Within-session order slopes after participant-session centering: still confounded with randomized blocks/stimuli.
    order=[]
    for cohort,g in pairs.dropna(subset=['video_presentation_order','day']).groupby('cohort'):
        g=g.copy();g['session']=g.participant_id+':'+g.day.astype(str)
        for target in ['valence','arousal']:
            x=g.video_presentation_order-g.groupby('session').video_presentation_order.transform('mean');y=g['rating_'+target]-g.groupby('session')['rating_'+target].transform('mean')
            order.append({'cohort':cohort,'target':target,'n':len(g),'IDs':g.participant_id.nunique(),'centered_order_correlation':x.corr(y),'slope_per_order':(x@y)/(x@x)})
    save(BASE,'within_session_order',pd.DataFrame(order))
    write(BASE/'sensitivity_results.json',results)
    # Remove degenerate low-cluster uncertainty from the private result as well as suppressing it in team outputs.
    p=BASE/'descriptive_results.json';current=json.loads(p.read_text())
    for target,r in current['repeats'].items():
        if r['IDs']<5:
            r['team_suppressed']=True
            for key in ['change','absolute_change']:
                if r.get(key):r[key].update(lo=None,hi=None,uncertainty_status='insufficient_independent_IDs')
    write(p,current)
    print(json.dumps(results,indent=2,default=str))


if __name__=='__main__':run()
