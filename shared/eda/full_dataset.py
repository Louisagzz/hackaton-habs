"""Phase 5: exhaustive local metadata/map inventory and release-wide descriptive research.

No BDF reads, network, model evaluation or alteration of frozen research results.
Released non-sentinel annotation outcomes are used for descriptive audits only.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from deep_stats import cluster_interval,between_fraction,crossed_descriptive,CrossedREML,entropy

REVISION='3fea05994e17494a4da6b1d50ad7b7e8d4cdb096'
EMOTIONS=['anger','fear','disgust','sadness','joy','surprise','excitement','relaxation','guilt','sensuality','curiosity','neutral']
FIELDS=['default_emotion_label','expected_emotion_label','self_reported_emotion_1','self_reported_emotion_2','self_reported_emotion_3','final_emotion_label']
ROOT=Path(__file__).resolve().parents[2]


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def write(path,obj):path.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+'\n');path.chmod(0o600)

def save(out,name,frame):frame.to_csv(out/(name+'.csv'),index=False)


def structure(data,out,people):
    sessions=[];segments=[];events=[];channels=[];issues=[];hashes={};alltypes=Counter();time_sources=Counter()
    cohort=people.set_index('participant_id').cohort.to_dict();maprefs={}
    metadata=sorted((data/'PREPROCESSED').rglob('*_metadata.json'));maps=sorted((data/'PREPROCESSED').rglob('*.record_map'))
    for p in metadata:
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
        d=json.loads(p.read_text());e=d['dataset_export'];pid=e['participant_id'];day=int(re.search(r'\d+',str(e['day']))[0])
        base={'participant_id':pid,'day':day,'cohort':cohort.get(pid),'protocol':e.get('protocol')}
        tasks=e['segments'];sessions.append({**base,'metadata_path':str(p.relative_to(data)),**{t:t in tasks for t in ('emotion-video','resting-state','artefact')}})
        for task,s in tasks.items():
            mapping=str((p.parent/s['record_map']).relative_to(data));maprefs[mapping]={**base,'task':task,'n_samples':s['n_samples']}
            segments.append({**base,'task':task,'file':str((p.parent/s['file']).relative_to(data)),'record_map':mapping,
                'duration_s':s['duration_s'],'n_samples':s['n_samples'],'metadata_origin_s':s['metadata_time_origin_s'],
                'alignment_residual_s':s.get('alignment_max_residual_s'),'partial_indices':len(s.get('partial_event_indices',[]))})
        media=sorted([x for x in d['events'] if x.get('media_file')],key=lambda x:x['onset_s'])
        for x in d['events']:alltypes[str(x.get('trial_type'))]+=1
        for i,x in enumerate(media):
            time_sources[(str(x.get('onset_source')),str(x.get('duration_source')))]+=1
            s=tasks.get('emotion-video');relative=x['onset_s']-s['metadata_time_origin_s'] if s else np.nan
            potential=bool(s and relative+1>=0 and relative+9<=s['duration_s'] and x.get('duration_s',0)>=9)
            if i+1<len(media):potential &= x['onset_s']+9<=media[i+1]['onset_s']
            events.append({**base,'start_marker':x['marker_id'],'video':Path(x['media_file']).name,'relative_onset_s':relative,
                'duration_s':x.get('duration_s'),'metadata_candidate_1_9s':potential,'onset_source':x.get('onset_source'),'duration_source':x.get('duration_source')})
    configurations=[]
    for p in maps:
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads(p.read_text());name=str(p.relative_to(data))
        ref=maprefs.get(name,{})
        if not ref:issues.append({'file':name,'issue':'unreferenced_record_map'})
        if ref and d.get('TotalSamples')!=ref['n_samples']:issues.append({'file':name,'issue':'declared_sample_count_mismatch'})
        if d.get('event_storage')!=['TAL']:issues.append({'file':name,'issue':'nonstandard_event_storage'})
        used=[];config=[]
        for stream in d.get('stream_map',{}).values():
            for spec in stream.values():
                correction=spec.get('correction',{});modality=correction.get('RecordType','').upper()
                # Excluded eye/gaze/pupil streams are not inspected for measurements or distributions.
                if modality not in ('EEG','GSR','ECG','RESPIRATION'):continue
                indices=spec.get('channel_indices')
                if indices is None:
                    ranges=spec.get('channel_ranges',[]);indices=list(range(ranges[0],ranges[1]+1)) if len(ranges)==2 else []
                descriptors=correction.get('Channels',[])
                if len(indices)!=len(descriptors):issues.append({'file':name,'issue':'channel_descriptor_count_mismatch','modality':modality})
                used.extend(indices);config.append((modality,len(descriptors),correction.get('SamplingFrequency'),tuple(sorted({x.get('units','MISSING') for x in descriptors}))))
                for index,desc in zip(indices,descriptors):
                    channels.append({**ref,'record_map':name,'index':index,'modality':modality,'channel':desc.get('name'),
                        'unit':desc.get('units'),'nominal_fs':correction.get('SamplingFrequency'),'effective_fs':correction.get('EffectiveSamplingFrequency'),
                        'total_samples':d.get('TotalSamples'),'schema':d.get('record_map_schema_version')})
                    if not desc.get('units') or not correction.get('SamplingFrequency'):issues.append({'file':name,'issue':'missing_channel_unit_or_rate','modality':modality})
        if len(used)!=len(set(used)):issues.append({'file':name,'issue':'duplicate_allowed_channel_index'})
        configurations.append({**ref,'record_map':name,'configuration':str(sorted(config))})
    for name in set(maprefs)-{str(p.relative_to(data)) for p in maps}:issues.append({'file':name,'issue':'missing_declared_record_map'})
    frames=[pd.DataFrame(v) for v in (sessions,segments,events,channels,configurations)]
    for name,frame in zip(('sessions_internal','segments_internal','events_internal','channels_internal','configurations_internal'),frames):save(out,name,frame)
    save(out,'map_anomalies_internal',pd.DataFrame(issues,columns=['file','issue','modality']))
    s,g,e,c,cfg=frames
    declarations=c.groupby(['cohort','task','modality']).agg(record_maps=('record_map','nunique'),channels=('channel','size'),nominal_fs_min=('nominal_fs','min'),nominal_fs_max=('nominal_fs','max')).reset_index()
    save(out,'modality_declarations',declarations)
    save(out,'channel_units',c.groupby(['modality','unit','nominal_fs'],dropna=False).agg(channel_rows=('channel','size'),record_maps=('record_map','nunique')).reset_index())
    save(out,'segment_coverage',g.groupby(['cohort','task']).agg(segments=('file','size'),IDs=('participant_id','nunique'),hours=('duration_s',lambda x:x.sum()/3600),median_seconds=('duration_s','median'),declared_samples=('n_samples','sum')).reset_index())
    save(out,'rest_coverage',s.groupby('cohort').agg(sessions=('participant_id','size'),IDs=('participant_id','nunique'),emotion=('emotion-video','sum'),rest=('resting-state','sum'),artefact=('artefact','sum')).reset_index())
    save(out,'configuration_counts',cfg.groupby(['cohort','task','configuration']).size().rename('record_maps').reset_index())
    return {'jsons':len(metadata),'maps':len(maps),'channels_inspected':len(c),'anomaly_counts':dict(Counter(x['issue'] for x in issues)),
        'segments':len(g),'total_segment_hours':g.duration_s.sum()/3600,'metadata_media_events':len(e),'metadata_candidate_windows':int(e.metadata_candidate_1_9s.sum()),
        'sessions_with_rest_and_emotion':int((s['emotion-video']&s['resting-state']).sum()),'record_map_configurations':int(cfg.configuration.nunique()),
        'all_event_types':dict(alltypes),'timing_sources':{str(k):v for k,v in time_sources.items()},
        'participant_IDs':int(s.participant_id.nunique()),'session_days':s.day.value_counts().to_dict(),
        'multiple_session_IDs':int(s.groupby('participant_id').size().gt(1).sum()),'input_hashes':hashes},frames


def run(data,out,bootstrap=1200,reml_bootstrap=100):
    os.umask(0o077);out.mkdir(parents=True,exist_ok=True);out.chmod(0o700)
    assert (data/'dataset_revision.txt').read_text().strip()==REVISION
    raw=pd.read_csv(data/'labels_train.csv',dtype='string');labels=pd.read_csv(data/'labels_train.csv',na_values=['TESTSUBJECT']).reset_index(names='row_id')
    people=pd.read_csv(data/'participants_train.csv',na_values=['TESTSUBJECT']);markers=pd.read_csv(data/'markers.csv');catalog=pd.read_csv(data/'videos/videos.csv')
    sentinel=raw.eq('TESTSUBJECT').any(axis=1);released=labels.loc[~sentinel].copy()
    for target in ('valence','arousal','dominance'):released['rating_'+target]=pd.to_numeric(released['rating_'+target],errors='coerce')
    released['session_uid']=released.participant_id.astype(str)+':'+released.day.astype(str)
    pair=released[released.rating_valence.between(1,9)&released.rating_arousal.between(1,9)].copy()
    joins=pd.read_csv(ROOT/'reports/eda/annotation_event_joins_internal.csv',usecols=['row_id','join_reason','metadata_session_present','timing_status','event_matches'])
    released=released.merge(joins,on='row_id',validate='one_to_one');pair=pair.merge(joins,on='row_id',validate='one_to_one')
    population={'raw_rows':len(labels),'sentinel_rows':int(sentinel.sum()),'released_rows':len(released),'released_IDs':released.participant_id.nunique(),
        'rating_pairs':len(pair),'subjective_1':int(released.self_reported_emotion_1.notna().sum()),'stimuli':released.video.nunique(),'themes':released.video_theme.nunique(),
        'final_labels':int(released.final_emotion_label.notna().sum()),'people_rows':len(people),'people_ages':int(people.age.notna().sum()),
        'nonmissing_outlier_flags':int(released.flagged_outliers.notna().sum()),'flag_values':released.flagged_outliers.value_counts(dropna=False).to_dict(),
        'catalog_videos':len(catalog),'unused_catalog_videos':int((~catalog.video.isin(released.video)).sum()),'duplicate_catalog_videos':int(catalog.video.duplicated().sum()),
        'duplicate_marker_starts':int(markers['Start Marker'].duplicated().sum()),'marker_rows':len(markers),
        'original_joins_exactly_one_row_per_annotation':bool(joins.row_id.is_unique and len(joins)==len(labels))}
    inventory,frames=structure(data,out,people);sessions,segments,events,channels,configs=frames
    population['json_session_IDs']=inventory['participant_IDs']
    save(out,'cohort_coverage',released.groupby('cohort').agg(rows=('video','size'),IDs=('participant_id','nunique'),rating_pairs=('rating_valence',lambda x:int(pair.loc[x.index.intersection(pair.index)].shape[0]) if False else x.notna().sum()),
        subjective1=('self_reported_emotion_1','count'),subjective2=('self_reported_emotion_2','count'),subjective3=('self_reported_emotion_3','count'),final=('final_emotion_label','count')).reset_index())
    cohort=released.groupby('cohort').agg(rows=('video','size'),IDs=('participant_id','nunique'),subjective1=('self_reported_emotion_1','count'),subjective2=('self_reported_emotion_2','count'),subjective3=('self_reported_emotion_3','count'),final=('final_emotion_label','count')).reset_index()
    cohort['rating_pairs']=cohort.cohort.map(pair.groupby('cohort').size()).fillna(0).astype(int)
    save(out,'cohort_coverage',cohort)
    demographics=people.dropna(subset=['age']).groupby('cohort').agg(IDs=('participant_id','nunique'),age_mean=('age','mean'),age_sd=('age','std'),age_min=('age','min'),age_max=('age','max')).reset_index()
    save(out,'demographics',demographics)
    save(out,'gender_coverage',people.groupby(['cohort','gender'],dropna=False).agg(IDs=('participant_id','nunique')).reset_index())
    save(out,'protocol_coverage',sessions.groupby(['cohort','protocol']).agg(sessions=('day','size'),IDs=('participant_id','nunique')).reset_index())
    granularity=[]
    for (cohort_id),g in pair.groupby('cohort'):
        for target in ('valence','arousal'):
            x=g['rating_'+target];granularity.append({'cohort':cohort_id,'target':target,'n':len(x),'IDs':g.participant_id.nunique(),'mean':x.mean(),'sd':x.std(),
                'integer_fraction':np.isclose(x,np.rint(x),atol=1e-8).mean(),'unique_values':x.nunique(),'median':x.median(),
                'order_spearman':g[['video_presentation_order','rating_'+target]].corr(method='spearman').iloc[0,1]})
    save(out,'rating_granularity',pd.DataFrame(granularity))
    distribution=[]
    for field in FIELDS:
        for cohort_id,g in released.groupby('cohort'):
            for emotion in EMOTIONS:
                subset=g[g[field].eq(emotion)];distribution.append({'field':field,'cohort':cohort_id,'emotion':emotion,'n':len(subset),'IDs':subset.participant_id.nunique(),'observed':int(g[field].notna().sum()),'cohort_rows':len(g)})
    save(out,'emotion_distributions',pd.DataFrame(distribution))
    d=released.dropna(subset=['expected_emotion_label','default_emotion_label','self_reported_emotion_1']).copy()
    d['disagreement']=d.expected_emotion_label.ne(d.self_reported_emotion_1).astype(float)
    d['default_disagreement']=d.default_emotion_label.ne(d.self_reported_emotion_1).astype(float)
    d['paired_personalization_delta']=d.disagreement-d.default_disagreement
    d['changed_expected']=d.expected_emotion_label.ne(d.default_emotion_label)
    d['any_rank_disagreement']=[not any(pd.notna(r) and e==r for r in (r1,r2,r3)) for e,r1,r2,r3 in d[['expected_emotion_label','self_reported_emotion_1','self_reported_emotion_2','self_reported_emotion_3']].itertuples(index=False,name=None)]
    disagreement={'overall':cluster_interval(d,'disagreement',draws=bootstrap),'crossed':cluster_interval(d,'disagreement',('participant_id','video'),draws=bootstrap),
        'personalization_delta':cluster_interval(d,'paired_personalization_delta',draws=bootstrap),
        'personalization_delta_crossed':cluster_interval(d,'paired_personalization_delta',('participant_id','video'),draws=bootstrap),
        'default_disagreement':float(d.default_disagreement.mean()),'any_rank_disagreement':float(d.any_rank_disagreement.mean()),
        'expected_changed_rows':int(d.changed_expected.sum()),'changed_rows_delta':cluster_interval(d[d.changed_expected],'paired_personalization_delta',draws=bootstrap),
        'accuracy_change_is_not_causal':True}
    strata=[]
    for col in ('cohort','expected_emotion_label','video_theme','expected_emotion_source'):
        for value,g in d.groupby(col):
            r=cluster_interval(g,'disagreement',draws=bootstrap);strata.append({'grouping':col,'group':value,**r})
    save(out,'disagreement_strata',pd.DataFrame(strata))
    confusion=pd.crosstab(d.expected_emotion_label,d.self_reported_emotion_1).reindex(index=EMOTIONS,columns=EMOTIONS,fill_value=0)
    confusion.to_csv(out/'confusion_counts.csv');confusion.div(confusion.sum(axis=1),axis=0).to_csv(out/'confusion_conditional.csv')
    conf_ids=d.groupby(['expected_emotion_label','self_reported_emotion_1']).participant_id.nunique().unstack(fill_value=0).reindex(index=EMOTIONS,columns=EMOTIONS,fill_value=0);conf_ids.to_csv(out/'confusion_ID_support.csv')
    save(out,'disagreement_rating_associations',d.groupby(['cohort','disagreement']).agg(n=('video','size'),IDs=('participant_id','nunique'),valence=('rating_valence','mean'),arousal=('rating_arousal','mean')).reset_index())
    source=[]
    for source_name,g in d.groupby('expected_emotion_source'):
        source.append({'source':source_name,'n':len(g),'IDs':g.participant_id.nunique(),'expected_disagreement':g.disagreement.mean(),'default_disagreement':g.default_disagreement.mean(),
            'paired_delta':g.paired_personalization_delta.mean(),'changed':int(g.changed_expected.sum())})
    save(out,'expectation_source',pd.DataFrame(source))
    label_relations={field:{'n':int(released[[field,'self_reported_emotion_1']].dropna().shape[0]),'entropy_bits':entropy(released[field]),'counts':released[field].value_counts().to_dict()} for field in FIELDS}
    population['label_relations']=label_relations
    population['rank2_without_rank1']=int((released.self_reported_emotion_2.notna()&released.self_reported_emotion_1.isna()).sum())
    population['rank3_without_rank2']=int((released.self_reported_emotion_3.notna()&released.self_reported_emotion_2.isna()).sum())
    population['duplicate_rank_choices']=int(released[['self_reported_emotion_1','self_reported_emotion_2','self_reported_emotion_3']].apply(lambda r:len(r.dropna())!=r.dropna().nunique(),axis=1).sum())
    population['final_equals_first_report']=float(released.dropna(subset=['self_reported_emotion_1']).eval('final_emotion_label == self_reported_emotion_1').mean())
    video=pair.groupby('video').agg(n=('video','size'),IDs=('participant_id','nunique'),cohorts=('cohort','nunique'),valence_mean=('rating_valence','mean'),valence_sd=('rating_valence','std'),arousal_mean=('rating_arousal','mean'),arousal_sd=('rating_arousal','std'),theme=('video_theme','first')).reset_index()
    reports=released.dropna(subset=['self_reported_emotion_1']).groupby('video').agg(subjective_n=('video','size'),subjective_IDs=('participant_id','nunique'),entropy_bits=('self_reported_emotion_1',entropy),neutral_fraction=('self_reported_emotion_1',lambda x:x.eq('neutral').mean())).reset_index()
    video=video.merge(reports,on='video',how='left');save(out,'video_heterogeneity_internal',video)
    save(out,'within_cohort_video_internal',pair.groupby(['cohort','video']).agg(n=('video','size'),IDs=('participant_id','nunique'),valence_sd=('rating_valence','std'),arousal_sd=('rating_arousal','std')).reset_index())
    theme=pair.groupby('video_theme').agg(n=('video','size'),IDs=('participant_id','nunique'),videos=('video','nunique'),valence_mean=('rating_valence','mean'),valence_sd=('rating_valence','std'),arousal_mean=('rating_arousal','mean'),arousal_sd=('rating_arousal','std')).reset_index();save(out,'theme_heterogeneity',theme)
    emotion_va=pair.dropna(subset=['self_reported_emotion_1']).groupby('self_reported_emotion_1').agg(n=('video','size'),IDs=('participant_id','nunique'),valence=('rating_valence','mean'),arousal=('rating_arousal','mean'),valence_sd=('rating_valence','std'),arousal_sd=('rating_arousal','std')).reset_index();save(out,'emotion_rating_structure',emotion_va)
    person=pair.groupby('participant_id').agg(n=('video','size'),cohort=('cohort','first'),valence=('rating_valence','mean'),arousal=('rating_arousal','mean'),valence_sd=('rating_valence','std'),arousal_sd=('rating_arousal','std')).reset_index();save(out,'participant_tendencies_internal',person)
    # Repeated exposure: use different known session days, not a guessed order for unknown days.
    repeat=pair.dropna(subset=['day']).sort_values(['participant_id','video','day','video_presentation_order','start_marker'])
    groups=repeat.groupby(['participant_id','video']);repeated=groups.filter(lambda g:g.day.nunique()>1)
    first=repeated.groupby(['participant_id','video']).first();last=repeated.groupby(['participant_id','video']).last()
    repeat_results={}
    for target in ('valence','arousal'):
        r=pd.DataFrame({'participant_id':first.index.get_level_values(0),'video':first.index.get_level_values(1),
            'first':first['rating_'+target].to_numpy(),'last':last['rating_'+target].to_numpy()})
        r['difference']=r['last']-r['first'];r['absolute_difference']=r.difference.abs()
        repeat_results[target]={'pairs':len(r),'IDs':r.participant_id.nunique(),'spearman':float(stats.spearmanr(r['first'],r['last']).statistic) if len(r)>2 else None,
            'change':cluster_interval(r,'difference',draws=bootstrap) if len(r) else None,
            'absolute_change':cluster_interval(r,'absolute_difference',draws=bootstrap) if len(r) else None}
        save(out,'repeat_'+target+'_internal',r)
    population['repeated_cross_day_video_pairs']=len(first)
    population['same_ID_video_multiple_rows']=int(pair.groupby(['participant_id','video']).size().gt(1).sum())
    # Two halves of each person's theme portfolio; correlation is selection-dependent, not a reliability coefficient.
    half=pair.sort_values(['participant_id','video_theme','video','day','start_marker']).copy();half['half']=half.groupby(['participant_id','video_theme']).cumcount()%2
    portfolios=half.groupby(['participant_id','video_theme','half'])[['rating_valence','rating_arousal']].mean().unstack('half')
    personality={}
    for target in ('valence','arousal'):
        values=portfolios['rating_'+target].dropna();personality[target]={'ID_theme_cells':len(values),'IDs':values.index.get_level_values(0).nunique(),'split_half_theme_correlation':float(values.corr().iloc[0,1])}
    # Selection waterfall with mutually exclusive failure mechanisms, conditional on released rating pairs.
    def reason(r):
        if r.join_reason=='matched_full':return 'fully_matched'
        if r.join_reason=='incomplete_annotation_key':return 'incomplete_key'
        if not r.metadata_session_present:return 'metadata_session_absent'
        if r.join_reason=='no_event_match':return 'event_absent_in_existing_session'
        if r.join_reason=='matched_not_full':return 'partial_or_outside_event'
        return str(r.join_reason)
    pair['selection_reason']=pair.apply(reason,axis=1);pair['matched']=pair.join_reason.eq('matched_full')
    save(out,'selection_failure_counts',pair.groupby(['cohort','selection_reason']).agg(n=('video','size'),IDs=('participant_id','nunique')).reset_index())
    selection={'rating_pair_rows':len(pair),'matched_rows':int(pair.matched.sum()),'unmatched_rows':int((~pair.matched).sum()),'reasons':pair.selection_reason.value_counts().to_dict(),
        'global_join_counts_all_rows':joins.join_reason.value_counts().to_dict(),'cohort_retention':pair.groupby('cohort').matched.mean().to_dict()}
    selrows=[]
    for cohort_id,g in pair.groupby('cohort'):
        for matched,sub in g.groupby('matched'):
            selrows.append({'cohort':cohort_id,'matched':matched,'n':len(sub),'IDs':sub.participant_id.nunique(),'valence_mean':sub.rating_valence.mean(),'arousal_mean':sub.rating_arousal.mean(),'subjective_fraction':sub.self_reported_emotion_1.notna().mean(),'expected_source_personal_fraction':sub.expected_emotion_source.eq('emotinder').mean()})
    save(out,'selection_observable_distributions',pd.DataFrame(selrows))
    for target in ('valence','arousal'):
        a=pair.loc[pair.matched,'rating_'+target];b=pair.loc[~pair.matched,'rating_'+target]
        selection[target]={'matched_mean':a.mean(),'unmatched_mean':b.mean(),'difference':a.mean()-b.mean(),'standardized_difference':(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)}
        contrast=pair.copy();n1=int(contrast.matched.sum());n0=len(contrast)-n1
        contrast['mean_difference_contribution']=np.where(contrast.matched,contrast['rating_'+target]*len(contrast)/n1,-contrast['rating_'+target]*len(contrast)/n0)
        # Ratios in a direct cluster bootstrap are needed for group means; fixed denominators above are NOT used for CI.
    # Associations of demographic/protocol/order are descriptive, not covariates for physiological prediction.
    overlap={};cohorts=sorted(pair.cohort.unique())
    for a in cohorts:
        aa=set(pair.loc[pair.cohort.eq(a),'video'])
        for b in cohorts:
            bb=set(pair.loc[pair.cohort.eq(b),'video']);overlap[(a,b)]=len(aa&bb)/len(aa|bb)
    save(out,'cohort_stimulus_overlap',pd.DataFrame([{'cohort_a':a,'cohort_b':b,'jaccard':v} for (a,b),v in overlap.items()]))
    # Connected bipartite design: a necessary condition for additive ID/video separation.
    pi,pids=pd.factorize(pair.participant_id);vi,vids=pd.factorize(pair.video)
    graph=csr_matrix((np.ones(2*len(pair)),(np.r_[pi,vi+len(pids)],np.r_[vi+len(pids),pi])),shape=(len(pids)+len(vids),)*2)
    population['bipartite_connected_components']=connected_components(graph,directed=False)[0]
    population['video_support_ID_quantiles']=video.IDs.quantile([0,.25,.5,.75,1]).to_dict()
    population['video_cohort_count_distribution']=video.cohorts.value_counts().to_dict()
    population['VA_spearman']=float(pair[['rating_valence','rating_arousal']].corr(method='spearman').iloc[0,1])
    population['VA_distance_from_midpoint_arousal_spearman']=float(stats.spearmanr((pair.rating_valence-5).abs(),pair.rating_arousal).statistic)
    write(out/'structural_inventory_internal.json',inventory)
    write(out/'descriptive_results.json',{'population':population,'disagreement':disagreement,'repeats':repeat_results,'theme_portfolio':personality,'selection':selection})
    # Crossed effects: fixed cohort, random ID/video; theme and session structure are sensitivity models.
    variances={};reml={}
    for target in ('valence','arousal'):
        field='rating_'+target;variances[target]=crossed_descriptive(pair,field)
        model=CrossedREML(pair,['participant_id','video']);fit=model.fit(pair[field]);fit['uncertainty']=model.parametric_intervals(fit,draws=reml_bootstrap)
        reml[target]={'crossed_ID_video':fit}
        thematic=CrossedREML(pair,['participant_id','video_theme','video']);reml[target]['theme_video_nested']=thematic.fit(pair[field])
        known=pair.dropna(subset=['day']);session=CrossedREML(known,['participant_id','session_uid','video']);reml[target]['known_day_ID_session_video']=session.fit(known[field])
        write(out/'variance_results.json',{'descriptive':variances,'REML':reml})
        print('Completed crossed effects:',target,fit['converged'],flush=True)
    inputfiles=[data/'labels_train.csv',data/'participants_train.csv',data/'markers.csv',data/'videos/videos.csv',ROOT/'DATASET.md',ROOT/'docs/Dataset_Paper.pdf',ROOT/'docs/Hackathon_Guidelines.pdf']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputfiles};hashes.update(inventory.pop('input_hashes'))
    write(out/'provenance_internal.json',{'revision':REVISION,'code_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'input_hashes':hashes,'input_count':len(hashes),'python':sys.version,'software':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','matplotlib']},
        'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('deep_stats.py')]},
        'bootstrap_draws':bootstrap,'REML_parametric_draws':reml_bootstrap,'seed':11,'BDF_reads':0,'physiology_models_evaluated':False,
        'descriptive_scope':'All released non-sentinel annotations, including frozen local reserved IDs for descriptive auditing only; not model development or optimization'})
    for p in out.iterdir():
        if p.is_file():p.chmod(0o600)
    print('Deep dataset analysis complete; metadata/maps fully inventoried; no BDF reads.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'data');p.add_argument('--out',type=Path,default=ROOT/'reports/phase5');p.add_argument('--bootstrap',type=int,default=1200);p.add_argument('--reml-bootstrap',type=int,default=100)
    a=p.parse_args();run(a.data,a.out,a.bootstrap,a.reml_bootstrap)
