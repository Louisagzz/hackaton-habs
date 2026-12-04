"""Audit and extract only the downloaded, allowlisted 10-ID signal pilot.

Exploratory onset+1..9 s windows, never assumed full-video responses. No network,
GPU, eye-channel reads or model fitting. Private outputs are owner-only.
"""
import hashlib
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyedflib

from signals import ELECTRODES, BANDS, eeg_features, temporal_logpowers, gsr_features, quality, respiration_features, sample_window, usable, uV_to_uS

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/eda'))
from population import write_json
from download_pilot import validate_manifest

ONSET_TOLERANCE_S=.010
WINDOW=(1.,9.)
REST_WINDOW=(5.,25.)


def mapped_channels(record_map):
    allowed=[]
    for stream in record_map['stream_map'].values():
        for spec in stream.values():
            correction=spec.get('correction',{})
            modality=correction.get('RecordType','').upper()
            if modality not in {'EEG','GSR','RESPIRATION','ECG'}:
                continue
            indices=spec.get('channel_indices')
            if indices is None:
                lo,hi=spec['channel_ranges'];indices=list(range(lo,hi+1))
            if len(indices)!=len(correction['Channels']):
                raise ValueError('record_map_channel_count_mismatch')
            for idx,detail in zip(indices,correction['Channels'],strict=True):
                allowed.append({'index':idx,'name':detail['name'],'map_unit':detail['units'],
                                'modality':modality,'nominal_fs':correction['SamplingFrequency'],
                                'effective_fs':correction.get('EffectiveSamplingFrequency')})
    if len({x['index'] for x in allowed})!=len(allowed):
        raise ValueError('duplicate_allowed_channel_index')
    return allowed


def marker_index(times,texts):
    result={}
    for t,text in zip(times,texts,strict=True):
        value=str(text).strip()
        if re.fullmatch(r'\d+',value):
            result.setdefault(int(value),[]).append(float(t))
    return result


def align_event(event, segment, markers, end_code, next_onset):
    start=markers.get(int(event['marker_id']),[])
    end=markers.get(int(end_code),[]) if end_code is not None else []
    row={'start_matches':len(start),'end_matches':len(end), 'metadata_relative_onset_s':event['onset_s']-segment['metadata_time_origin_s']}
    if len(start)!=1:
        return {**row,'timing_reason':'ambiguous_or_missing_start_marker'}
    row.update(tal_onset_s=start[0],onset_residual_s=start[0]-row['metadata_relative_onset_s'])
    if len(end)!=1:
        return {**row,'timing_reason':'ambiguous_or_missing_end_marker'}
    span=end[0]-start[0]
    row.update(tal_end_s=end[0],tal_marker_interval_s=span,next_start_s=next_onset,
               overlap_next_s=max(0.,end[0]-next_onset) if next_onset is not None else 0.)
    if abs(row['onset_residual_s'])>ONSET_TOLERANCE_S:
        return {**row,'timing_reason':'onset_disagreement'}
    if span<=0:
        return {**row,'timing_reason':'nonpositive_marker_interval'}
    if span<WINDOW[1]:
        return {**row,'timing_reason':'window_exceeds_end_marker'}
    if next_onset is not None and start[0]+WINDOW[1]>next_onset:
        return {**row,'timing_reason':'window_overlaps_next_start'}
    return {**row,'timing_reason':'exploratory_onset_window'}


def audit_header(reader,path,record_map,segment,base):
    with path.open('rb') as stream:
        stream.seek(192);reserved=stream.read(44).decode('ascii',errors='replace').strip()
    continuous=reserved.startswith('BDF+C')
    channels=mapped_channels(record_map)
    rows=[]
    for c in channels:
        idx=c['index'];header=reader.getSignalHeader(idx)
        actual=int(reader.getNSamples()[idx]);fs=reader.getSampleFrequency(idx)
        valid=min(actual,int(record_map['TotalSamples']),int(segment['n_samples']))
        name_ok=c['name'].startswith(reader.getLabel(idx).strip())
        unit_ok=reader.getPhysicalDimension(idx).strip()==c['map_unit']
        range_ok=reader.getDigitalMaximum(idx)>reader.getDigitalMinimum(idx) and reader.getPhysicalMaximum(idx)>reader.getPhysicalMinimum(idx)
        row={**base,**c,'header_label':reader.getLabel(idx).strip(),'header_unit':reader.getPhysicalDimension(idx),
             'header_fs':fs,'storage_samples':actual,'map_samples':int(record_map['TotalSamples']),
             'metadata_samples':int(segment['n_samples']),'valid_samples':valid,'padding_samples':actual-valid,
             'valid_span_minus_metadata_duration_s':(valid-1)/fs-segment['duration_s'],
             'digital_min':reader.getDigitalMinimum(idx),'digital_max':reader.getDigitalMaximum(idx),
             'physical_min':reader.getPhysicalMinimum(idx),'physical_max':reader.getPhysicalMaximum(idx),
             'name_ok':name_ok,'unit_ok':unit_ok,'range_ok':range_ok,'continuous_BDF_C':continuous,
             'reserved_header':reserved,'metadata_map_sample_counts_agree':int(record_map['TotalSamples'])==int(segment['n_samples'])}
        rows.append(row)
        c.update(fs=fs,valid=valid,header_ok=name_ok and unit_ok and range_ok and continuous)
    return rows,channels


def extract_window(reader,channels,start,end,diagnostics,context,temporal_eeg=None):
    features={};availability={m:False for m in ['eeg','gsr','resp']};reasons=[];eeg_n=0
    names={c['name'] for c in channels if c['modality']=='EEG'}
    reasons.extend('EEG:'+name+':missing_channel' for name in ELECTRODES if name not in names)
    for modality in ['GSR','RESPIRATION']:
        if not any(c['modality']==modality for c in channels):reasons.append(modality+':missing_channel')
    for c in channels:
        modality=c['modality'];name=c['name']
        if modality=='ECG' or (modality=='EEG' and name not in ELECTRODES):
            continue
        if not c['header_ok']:
            reasons.append(f'{modality}:{name}:header_mismatch');continue
        try:
            a,b=sample_window(start,end,c['fs'],[c['valid']])
        except ValueError as error:
            reasons.append(f'{modality}:{name}:{error}');continue
        raw=reader.readSignal(c['index'],a,b-a)
        digital=reader.readSignal(c['index'],a,b-a,digital=True)
        q=quality(raw,digital,reader.getDigitalMinimum(c['index']),reader.getDigitalMaximum(c['index']))
        qrow={**context,'channel':name,'modality':modality,'start_sample':a,'end_sample_exclusive':b,
              'sample_count':b-a,**q,'quality_usable':usable(q)}
        if modality=='GSR':
            qrow.update(calibration_clipping_fraction=float(np.mean((raw < -2.14e6)|(raw > 2.00199e6))),converted_std=float(np.nanstd(uV_to_uS(raw))))
        if not usable(q):
            reasons.append(f'{modality}:{name}:nonfinite_flat_or_rails')
            diagnostics.append(qrow);continue
        if modality=='EEG':
            values=eeg_features(raw,c['fs']);prefix=f'eeg__{name}__'
            if temporal_eeg is not None:
                temporal_eeg[name] = temporal_logpowers(raw, c['fs'])
            features.update({prefix+k:v for k,v in values.items()});eeg_n+=1
            qrow['amplitude_review_p99_p01_over_500uV']=q['p99']-q['p01']>500
        elif modality=='GSR':
            values,conversion,status=gsr_features(raw,c['fs']);qrow.update(conversion)
            features.update({'gsr__'+k:v for k,v in values.items()})
            availability['gsr']=bool(values)
            if status!='ok':reasons.append('GSR:'+status)
        elif modality=='RESPIRATION':
            values,status=respiration_features(raw,c['fs'])
            features.update({'resp__'+k:v for k,v in values.items()});availability['resp']=True
            qrow['frequency_status']=status
        diagnostics.append(qrow)
    f3=features.get('eeg__F3__logpower_alpha');f4=features.get('eeg__F4__logpower_alpha')
    if f3 is not None and f4 is not None:
        features['eeg__frontal_alpha_asymmetry']=f4-f3
    availability['eeg']=eeg_n>=7
    return features,availability,sorted(set(reasons)),eeg_n


def audit_ecg(reader,channels,diagnostics,base):
    for c in channels:
        if c['modality']!='ECG' or not c['header_ok']:continue
        try:a,b=sample_window(0.,10.,c['fs'],[c['valid']])
        except ValueError:continue
        x=reader.readSignal(c['index'],a,b-a)
        digital=reader.readSignal(c['index'],a,b-a,digital=True)
        diagnostics.append({**base,'channel':c['name'],'modality':'ECG_AUDIT_ONLY','context':'first_10s_audit',
                            **quality(x,digital,reader.getDigitalMinimum(c['index']),reader.getDigitalMaximum(c['index']))})


def stable_id(values):
    return hashlib.sha256(json.dumps(values,sort_keys=True,default=str).encode()).hexdigest()[:24]


def require_unique(frame,key,reason):
    if frame.duplicated(key).any():raise ValueError(reason)


def run():
    os.umask(0o077)
    data=ROOT/'data';out=ROOT/'reports/phase3';out.mkdir(mode=0o700,parents=True,exist_ok=True);out.chmod(0o700)
    manifest=json.loads((ROOT/'reports/eda/pilot_10_internal.json').read_text());validate_manifest(manifest)
    file_audit=[]
    for item in manifest['files']:
        path=data/item['path'];present=path.is_file();actual=path.stat().st_size if present else None
        cache=data/'.cache/huggingface/download'/Path(item['path']+'.metadata')
        cache_revision=cache.read_text().splitlines()[0] if cache.exists() else 'UNVERIFIED_LOCAL_COPY'
        small_hash=hashlib.sha256(path.read_bytes()).hexdigest() if present and path.suffix!='.bdf' else None
        file_audit.append({'path':item['path'],'present':present,'expected_bytes':item['size'],'actual_bytes':actual,'size_ok':actual==item['size'],
                           'download_cache_revision':cache_revision,'small_input_sha256':small_hash})
    pd.DataFrame(file_audit).to_csv(out/'files_internal.csv',index=False)
    if not all(x['size_ok'] for x in file_audit):
        raise ValueError('Missing or mismatched allowlisted files; no repairs/downloads attempted')
    markers_lookup=pd.read_csv(data/'markers.csv')
    if markers_lookup['Start Marker'].duplicated().any():raise ValueError('ambiguous_marker_lookup')
    ends=dict(zip(markers_lookup['Start Marker'],markers_lookup['End Marker']))
    headers=[];diagnostics=[];timings=[];events_features=[];session_records=[];annotation_audits=[]
    for selection in manifest['participants']:
        meta_path=data/selection['metadata_path'];meta=json.loads(meta_path.read_text());export=meta['dataset_export']
        pid=export['participant_id'];day=int(re.search(r'\d+',str(export['day']))[0])
        if pid!=selection['participant_id'] or day!=selection['day']:raise ValueError('pilot_metadata_identity_mismatch')
        base={'participant_id':pid,'day':day,'cohort':selection['cohort']}
        segments=export['segments'];rest=segments['resting-state'];emotion=segments['emotion-video']
        rest_is_prevideo=rest['metadata_time_origin_s']+rest['duration_s']<=emotion['metadata_time_origin_s']
        rest_values={};rest_availability={m:False for m in ['eeg','gsr','resp']}
        for task in ['resting-state','emotion-video']:
            segment=segments[task];path=meta_path.parent/segment['file']
            record_map=json.loads((meta_path.parent/segment['record_map']).read_text())
            if str(path.relative_to(data)) not in {x['path'] for x in manifest['files']}:raise ValueError('file_not_allowlisted')
            with pyedflib.EdfReader(str(path)) as reader:
                rows,channels=audit_header(reader,path,record_map,segment,{**base,'task':task})
                headers.extend(rows);audit_ecg(reader,channels,diagnostics,{**base,'task':task})
                tal_times,tal_durations,tal_text=reader.readAnnotations()
                markers=marker_index(tal_times,tal_text)
                annotation_audits.append({**base,'task':task,'TAL_annotations':len(tal_times),
                    'unspecified_TAL_duration':int(np.sum(np.asarray(tal_durations)<0)),
                    'nonnumeric_TAL_descriptions':sum(not re.fullmatch(r'\d+',str(text).strip()) for text in tal_text),
                    'status_channel_headers':[label for label in reader.getSignalLabels() if re.search('status|trigger|event|marker',label,re.I)]})
                if task=='resting-state':
                    if rest_is_prevideo:
                        rest_values,rest_availability,rest_reasons,rest_eeg_n=extract_window(reader,channels,*REST_WINDOW,diagnostics,{**base,'task':task,'context':'rest_baseline_5_25s'})
                    else:
                        rest_reasons=['rest_not_prevideo'];rest_eeg_n=0
                    # Long rest-only respiration diagnostic; never a trial predictor.
                    resp=[c for c in channels if c['modality']=='RESPIRATION' and c['header_ok']]
                    if resp:
                        c=resp[0]
                        try:
                            a,b=sample_window(5.,65.,c['fs'],[c['valid']]);x=reader.readSignal(c['index'],a,b-a)
                            f,status=respiration_features(x,c['fs'])
                            diagnostics.append({**base,'task':task,'context':'rest_60s_frequency_audit','modality':'RESPIRATION_FREQUENCY_AUDIT',**f,'frequency_status':status})
                        except ValueError:pass
                    session_records.append({**base,'rest_prevideo':rest_is_prevideo,'rest_available_eeg':rest_availability['eeg'],
                                            'rest_available_gsr':rest_availability['gsr'],'rest_available_resp':rest_availability['resp'],
                                            'rest_eeg_channels':rest_eeg_n,'rest_reasons':';'.join(rest_reasons),
                                            'rest_window_start_s':REST_WINDOW[0],'rest_window_end_s':REST_WINDOW[1]})
                    continue
                media=sorted([e for e in meta['events'] if e.get('media_file')],key=lambda e:e['onset_s'])
                for idx,event in enumerate(media):
                    event_id=stable_id([manifest['revision'],pid,day,event['marker_id'],Path(event['media_file']).name])
                    next_event=media[idx+1] if idx+1<len(media) else None
                    next_start=markers.get(int(next_event['marker_id']),[]) if next_event else []
                    next_onset=next_start[0] if len(next_start)==1 else None
                    timing=align_event(event,segment,markers,ends.get(event['marker_id']),next_onset)
                    context={**base,'task':task,'context':'onset_1_9s','event_uid':event_id}
                    timings.append({**base,'event_uid':event_id,'start_marker':event['marker_id'],'video':Path(event['media_file']).name,
                                    'metadata_duration_s':event.get('duration_s'),**timing})
                    features={};available={m:False for m in ['eeg','gsr','resp']};reasons=[];eeg_n=0
                    window_start=timing.get('tal_onset_s',np.nan)+WINDOW[0]
                    window_end=timing.get('tal_onset_s',np.nan)+WINDOW[1]
                    window_valid=timing['timing_reason']=='exploratory_onset_window'
                    if window_valid:
                        start=timing['tal_onset_s']+WINDOW[0];end=timing['tal_onset_s']+WINDOW[1]
                        # Validate every selected channel's real sample bound independently.
                        bounds=[c for c in channels if c['modality'] in {'EEG','GSR','RESPIRATION'} and (c['modality']!='EEG' or c['name'] in ELECTRODES)]
                        try:
                            for c in bounds:sample_window(start,end,c['fs'],[c['valid']])
                        except ValueError as error:
                            window_valid=False;reasons.append(str(error))
                        if window_valid:
                            features,available,reasons,eeg_n=extract_window(reader,channels,start,end,diagnostics,context)
                    else:reasons.append(timing['timing_reason'])
                    normalized={}
                    for name,value in features.items():
                        if name in rest_values and ('logpower_' in name or 'frontal_alpha_asymmetry' in name or name.startswith(('gsr__','resp__'))):
                            if 'candidate_peak' not in name:
                                normalized['norm__'+name]=value-rest_values[name]
                    events_features.append({**base,'event_uid':event_id,'start_marker':event['marker_id'],'video':Path(event['media_file']).name,
                                            'window_valid':window_valid,'timing_reason':timing['timing_reason'],'quality_reasons':';'.join(reasons),
                                            **{'available_'+m:v for m,v in available.items()},'available_eeg_channels':eeg_n,
                                            **{'rest_available_'+m:v for m,v in rest_availability.items()},
                                            'rest_baseline_prevideo':rest_is_prevideo,
                                            'dataset_revision':manifest['revision'],'session_uid':stable_id([pid,day]),
                                            'source_bdf':str(path.relative_to(data)),'source_record_map':str(path.with_suffix('.record_map').relative_to(data)),
                                            'source_metadata':str(meta_path.relative_to(data)),
                                            'window_relative_start_s':window_start,'window_relative_end_s':window_end,
                                            **features,**normalized})
    # Only now load targets; physiological construction above has no label-table access.
    labels=pd.read_csv(data/'labels_train.csv',na_values=['TESTSUBJECT']).reset_index(names='annotation_row_id')
    chosen={(str(x['participant_id']),float(x['day'])) for x in manifest['participants']}
    selected=labels[[ (str(p),float(d)) in chosen if pd.notna(d) else False for p,d in labels[['participant_id','day']].itertuples(index=False,name=None)]].copy()
    key=['participant_id','day','start_marker','video']
    features=pd.DataFrame(events_features)
    require_unique(features,key,'duplicate_event_identity')
    require_unique(selected,key,'duplicate_annotation_identity')
    # Explicit column selection prevents derived/expected targets entering the interface.
    selected=selected[['annotation_row_id','cohort','participant_id','day','start_marker','end_marker','video','rating_arousal','rating_valence','self_reported_emotion_1']]
    table=selected.merge(features.drop(columns='cohort'),on=key,how='left',validate='one_to_one',indicator=True)
    table['exclusion_reason']=np.where(table._merge.eq('left_only'),'unmatched_event',np.where(table.window_valid.eq(True),'','invalid_window'))
    table['end_code_matches_lookup']=table.start_marker.map(ends).eq(table.end_marker)
    table.loc[~table.end_code_matches_lookup,'exclusion_reason']='end_marker_lookup_mismatch'
    table.loc[~table.end_code_matches_lookup,'window_valid']=False
    for name in ['window_valid','rest_baseline_prevideo']+['available_'+m for m in ['eeg','gsr','resp']]+['rest_available_'+m for m in ['eeg','gsr','resp']]:
        table[name]=table[name].eq(True)
    table['available_eeg_channels']=table.available_eeg_channels.fillna(0).astype(int)
    table['dataset_revision']=manifest['revision']
    table['session_uid']=[stable_id([p,int(d)]) for p,d in table[['participant_id','day']].itertuples(index=False,name=None)]
    table['trial_uid']=[stable_id([manifest['revision'],p,d,int(a),int(z),v]) for p,d,a,z,v in table[['participant_id','day','start_marker','end_marker','video']].itertuples(index=False,name=None)]
    if not table.trial_uid.is_unique:raise ValueError('duplicate_trial_uid')
    for scheme in ['participant','video','joint']:
        split=pd.read_csv(ROOT/f'reports/eda/splits_internal/{scheme}.csv').set_index('row_id').split
        table['split_'+scheme]=table.annotation_row_id.map(split)
        if table['split_'+scheme].isna().any():raise ValueError('missing_frozen_split')
    catalog=pd.read_csv(data/'videos/videos.csv')[['video','video_theme']].rename(columns={'video_theme':'theme'})
    table=table.merge(catalog,on='video',how='left',validate='many_to_one')
    table=table.rename(columns={'rating_arousal':'target_arousal','rating_valence':'target_valence','self_reported_emotion_1':'target_subjective_1'})
    table['eligible_arousal']=table.window_valid.eq(True)&table.target_arousal.notna()
    table['eligible_valence']=table.window_valid.eq(True)&table.target_valence.notna()
    for m in ['eeg','gsr','resp']:
        table['eligible_'+m]=table.eligible_arousal & table['available_'+m].eq(True)
    from baselines import columns_for,readiness
    schema=columns_for(['eeg','gsr','resp'])+columns_for(['eeg','gsr','resp'],True)
    schema+=['gsr__candidate_peak_count','gsr__candidate_peak_prominence_mean','resp__dominant_frequency_hz']
    missing=[name for name in schema if name not in table]
    table=pd.concat([table,pd.DataFrame(np.nan,index=table.index,columns=missing)],axis=1)
    table=table.drop(columns='_merge')
    table.to_csv(out/'trial_features_internal.csv',index=False)
    readiness(table).to_csv(out/'baseline_readiness_internal.csv',index=False)
    table.groupby('cohort').agg(annotation_rows=('trial_uid','size'),window_eligible=('eligible_arousal','sum'),eeg=('eligible_eeg','sum'),gsr=('eligible_gsr','sum'),resp=('eligible_resp','sum')).reset_index().to_csv(out/'availability_by_cohort.csv',index=False)
    features.to_csv(out/'event_features_target_blind_internal.csv',index=False)
    headers=pd.DataFrame(headers);diagnostics=pd.DataFrame(diagnostics);timings=pd.DataFrame(timings)
    headers.to_csv(out/'headers_internal.csv',index=False);diagnostics.to_csv(out/'waveform_quality_internal.csv',index=False)
    timings.to_csv(out/'timing_internal.csv',index=False);pd.DataFrame(session_records).to_csv(out/'sessions_internal.csv',index=False)
    write_json(out/'TAL_audit_internal.json',annotation_audits)
    catalog_times=pd.read_csv(data/'videos/videos.csv')[['video','duration_s']].rename(columns={'duration_s':'catalog_duration_s'})
    timing_catalog=timings.merge(catalog_times,on='video',how='left',validate='many_to_one')
    timing_catalog.to_csv(out/'timing_catalog_internal.csv',index=False)
    feature_cols=[x for x in table if x.startswith(('eeg__','gsr__','resp__','norm__'))]
    table[feature_cols].describe().T.to_csv(out/'feature_distributions_internal.csv')
    # Compact aggregate diagnostics; no participant-level traces are published.
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    axes[0].hist(timings.onset_residual_s.dropna()*1000,bins=15);axes[0].set(xlabel='TAL − metadata onset (ms)',ylabel='Media events',title='Start marker agreement')
    axes[1].hist(timings.tal_marker_interval_s.dropna(),bins=20);axes[1].axvline(10,color='black',linestyle='--');axes[1].set(xlabel='End − start marker (s)',title='Marker intervals, not proven full videos')
    axes[2].bar(['EEG','GSR','Resp'],[int(table['eligible_'+m].sum()) for m in ['eeg','gsr','resp']]);axes[2].set(ylabel='Arousal-eligible trial rows',title='Actual modality availability')
    fig.tight_layout();fig.savefig(out/'pilot_diagnostics.png',dpi=220);fig.savefig(out/'pilot_diagnostics.pdf');plt.close(fig)
    alpha_cols=[x for x in table if x.startswith('eeg__') and x.endswith('logpower_alpha')]
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    if alpha_cols:axes[0].hist(table[alpha_cols].mean(axis=1).dropna(),bins=20)
    axes[0].set(xlabel='Mean selected-channel log alpha power',ylabel='Trial rows',title='Exploratory EEG feature distribution')
    if 'resp__robust_amplitude' in table:axes[1].hist(table['resp__robust_amplitude'].dropna(),bins=20)
    axes[1].set(xlabel='Respiration p95−p05 (AU)',title='Respiration feature distribution')
    fig.tight_layout();fig.savefig(out/'feature_distributions.png',dpi=220);fig.savefig(out/'feature_distributions.pdf');plt.close(fig)
    gsrd=diagnostics[diagnostics.modality.eq('GSR')]
    summary={'generated_at':datetime.now(ZoneInfo('Europe/Paris')).isoformat(timespec='seconds'),
        'python':sys.version,'code_revision':subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip(),
        'dataset_revision':manifest['revision'],'pilot_files':len(file_audit),'file_bytes':sum(x['size'] for x in manifest['files']),
        'pilot_manifest_sha256':hashlib.sha256((ROOT/'reports/eda/pilot_10_internal.json').read_bytes()).hexdigest(),
        'download_cache_revision_counts':pd.Series([x['download_cache_revision'] for x in file_audit]).value_counts().to_dict(),
        'bdfs':20,'participant_ids':len(manifest['participants']),'sessions':len(session_records),'allowed_header_rows':len(headers),
        'media_events_audited':len(timings),'annotation_trial_rows':len(table),'unmatched_annotation_rows':int(table.exclusion_reason.eq('unmatched_event').sum()),
        'unique_trial_ids':bool(table.trial_uid.is_unique),'target_blind_event_feature_rows':len(features),
        'timing_reasons':timings.timing_reason.value_counts().to_dict(),'valid_windows':int(table.window_valid.eq(True).sum()),
        'eligible_arousal':int(table.eligible_arousal.sum()),'eligible_valence':int(table.eligible_valence.sum()),
        'eligible_subjective':int((table.window_valid.eq(True)&table.target_subjective_1.notna()).sum()),
        'eligible_modality_arousal':{m:int(table['eligible_'+m].sum()) for m in ['eeg','gsr','resp']},
        'excluded_annotation_reasons':table.exclusion_reason.value_counts(dropna=False).to_dict(),
        'feature_columns':len(feature_cols),'eeg_selected':ELECTRODES,'bands_hz':BANDS,'trial_window_s':WINDOW,'rest_window_s':REST_WINDOW,
        'header_name_mismatches':int((~headers.name_ok).sum()),'header_unit_mismatches':int((~headers.unit_ok).sum()),
        'metadata_map_count_mismatches':int((~headers.metadata_map_sample_counts_agree).sum()),
        'noncontinuous_header_rows':int((~headers.continuous_BDF_C).sum()),
        'sampling_frequencies':sorted(headers.header_fs.unique().tolist()),'padding_samples_range':[int(headers.padding_samples.min()),int(headers.padding_samples.max())],
        'valid_span_metadata_error_s_range':[float(headers.valid_span_minus_metadata_duration_s.min()),float(headers.valid_span_minus_metadata_duration_s.max())],
        'onset_residual_s_range':[float(timings.onset_residual_s.min()),float(timings.onset_residual_s.max())],
        'tal_interval_summary':timings.tal_marker_interval_s.describe().to_dict(),'next_trial_overlap_events':int(timings.overlap_next_s.gt(0).sum()),
        'gsr_clipping_diagnostic_rows':int(gsrd.calibration_clipping_fraction.gt(.01).sum()) if 'calibration_clipping_fraction' in gsrd else 0,
        'gsr_diagnostic_rows':len(gsrd),'rest_baselines_prevideo':int(sum(x['rest_prevideo'] for x in session_records)),
        'rest_availability':{m:sum(x['rest_available_'+m] for x in session_records) for m in ['eeg','gsr','resp']},
        'normalization_numeric_columns':sum(x.startswith('norm__') for x in feature_cols),
        'catalog_longer_than_marker_interval_gt1s':int((timing_catalog.catalog_duration_s-timing_catalog.tal_marker_interval_s>1).sum()),
        'catalog_duration_on_pilot_events_range':[float(timing_catalog.catalog_duration_s.min()),float(timing_catalog.catalog_duration_s.max())],
        'inter_marker_gap_s_summary':(timings.next_start_s-timings.tal_end_s).dropna().describe().to_dict(),
        'TAL_annotations':sum(x['TAL_annotations'] for x in annotation_audits),
        'nonnumeric_TAL_descriptions':sum(x['nonnumeric_TAL_descriptions'] for x in annotation_audits),
        'status_channel_header_count':sum(len(x['status_channel_headers']) for x in annotation_audits),
        'end_marker_lookup_mismatch_rows':int((~table.end_code_matches_lookup).sum()),
        'feature_quality_reasons':table.loc[table.window_valid.eq(True),'quality_reasons'].fillna('none').value_counts().to_dict(),
        'software':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','pyedflib','scikit-learn','matplotlib']},
        'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        'baseline_training_performed':False,'heldout_evaluation_performed':False,
        'limitations':['TAL end-marker semantics are not independently verified full stimulus offsets','Acquisition gaps cannot be excluded by BDF+C storage alone',
                       'Short-window respiration rate and stimulus-specific SCR are not validated','Engineering pilot is target-enriched, not confirmatory','No gaze/pupil samples read; ECG audit only']}
    write_json(out/'aggregate_internal.json',summary)
    for path in out.iterdir():
        if path.is_file():path.chmod(0o600)
    print(f'Pilot complete: {len(file_audit)} files; {len(table)} annotation rows; {int(table.eligible_arousal.sum())} onset-window arousal targets; modality eligibility {summary["eligible_modality_arousal"]}.')


if __name__=='__main__':
    run()
