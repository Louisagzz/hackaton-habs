"""Bounded, manifest-driven extraction; immutable historical tables are inputs only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyedflib

from pilot import (audit_header,align_event,extract_window,marker_index,sample_window,
                   ELECTRODES,WINDOW,REST_WINDOW,stable_id,require_unique)
from baselines import columns_for
from download_pilot import validate_manifest,inventory,safe_target
from remote_inventory import REVISION

KEY=['participant_id','day','start_marker','video']


def private_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
    path.chmod(0o600)


def verify_session(data,selection,manifest):
    """Cross-check identity, named maps/BDFs, remote sizes, and map sample limits."""
    allowed={r['path']:r['size'] for r in manifest['files']}
    meta_path=safe_target(data,selection['metadata_path'])
    if selection['metadata_path'] not in allowed:raise ValueError('metadata_not_allowlisted')
    if not meta_path.is_file() or meta_path.stat().st_size!=allowed[selection['metadata_path']]:raise ValueError('metadata_size_mismatch')
    meta=json.loads(meta_path.read_text());export=meta['dataset_export']
    day=int(re.search(r'\d+',str(export['day']))[0])
    if export['source']!='PREPROCESSED' or export['participant_id']!=selection['participant_id'] or day!=selection['day']:
        raise ValueError('metadata_identity_mismatch')
    records={}
    for task in ('resting-state','emotion-video'):
        segment=export['segments'].get(task)
        if segment is None:raise ValueError('required_segment_missing')
        paths={}
        for name in ('file','record_map'):
            rel=str((meta_path.parent/segment[name]).relative_to(Path(data).resolve()))
            if rel not in allowed:raise ValueError('segment_not_allowlisted')
            path=safe_target(data,rel)
            if not path.is_file() or path.stat().st_size!=allowed[rel]:raise ValueError('missing_or_mismatched_allowlisted_file')
            paths[name]=path
        if paths['file'].with_suffix('.record_map')!=paths['record_map']:raise ValueError('record_map_pair_mismatch')
        mapping=json.loads(paths['record_map'].read_text())
        if int(mapping['TotalSamples'])!=int(segment['n_samples']):raise ValueError('metadata_map_sample_counts_disagree')
        records[task]=(segment,paths,mapping)
    if not meta_path.is_file() or meta_path.stat().st_size!=allowed[selection['metadata_path']]:raise ValueError('metadata_size_mismatch')
    return meta,records


def extract_session(data,selection,manifest,ends,max_trials=120,*,temporal_eeg=False):
    meta,records=verify_session(data,selection,manifest)
    rest,_,_=records['resting-state'];emotion,_,_=records['emotion-video']
    before=rest['metadata_time_origin_s']+rest['duration_s']<=emotion['metadata_time_origin_s']
    base={k:selection[k] for k in ('participant_id','day','cohort')}
    baseline={};rest_available={m:False for m in ('eeg','gsr','resp')};diagnostics=[];rows=[]
    rest_frames = {} if temporal_eeg else None
    media=sorted([e for e in meta['events'] if e.get('media_file')],key=lambda e:e['onset_s'])
    if len(media)>max_trials:raise ValueError('session_trial_budget_exceeded')
    for task in ('resting-state','emotion-video'):
        segment,paths,mapping=records[task]
        with pyedflib.EdfReader(str(paths['file'])) as reader:
            _,channels=audit_header(reader,paths['file'],mapping,segment,{**base,'task':task})
            if task=='resting-state':
                if before:baseline,rest_available,_,_=extract_window(reader,channels,*REST_WINDOW,diagnostics,{**base,'context':'rest_baseline_5_25s'}, temporal_eeg=rest_frames)
                continue
            times,_,texts=reader.readAnnotations();markers=marker_index(times,texts)
            for i,event in enumerate(media):
                next_start=markers.get(int(media[i+1]['marker_id']),[]) if i+1<len(media) else []
                timing=align_event(event,segment,markers,ends.get(event['marker_id']),next_start[0] if len(next_start)==1 else None)
                event_uid=stable_id([REVISION,base['participant_id'],int(base['day']),event['marker_id'],Path(event['media_file']).name])
                start=timing.get('tal_onset_s',np.nan)+WINDOW[0];end=timing.get('tal_onset_s',np.nan)+WINDOW[1]
                valid=timing['timing_reason']=='exploratory_onset_window';features={};available={m:False for m in ('eeg','gsr','resp')};reasons=[];eeg_n=0
                trial_frames = {} if temporal_eeg else None
                if valid:
                    try:
                        for c in channels:
                            if c['modality'] in {'EEG','GSR','RESPIRATION'} and (c['modality']!='EEG' or c['name'] in ELECTRODES):sample_window(start,end,c['fs'],[c['valid']])
                    except ValueError as error:valid=False;reasons.append(str(error))
                    if valid:features,available,reasons,eeg_n=extract_window(reader,channels,start,end,diagnostics,{**base,'event_uid':event_uid,'context':'onset_1_9s'}, temporal_eeg=trial_frames)
                else:reasons.append(timing['timing_reason'])
                normalized={'norm__'+k:v-baseline[k] for k,v in features.items() if k in baseline and 'candidate_peak' not in k and ('logpower_' in k or 'frontal_alpha_asymmetry' in k or k.startswith(('gsr__','resp__')))}
                for channel, bands in (trial_frames or {}).items():
                    rest = rest_frames.get(channel, {})
                    for band, frames in bands.items():
                        for frame, value in enumerate(frames):
                            key = f'temporal_eeg__{channel}__{band}__{frame}'
                            features[key] = value
                            if band in rest:
                                normalized['norm__' + key] = value - rest[band].mean()
                rows.append({**base,'event_uid':event_uid,'start_marker':event['marker_id'],'video':Path(event['media_file']).name,
                    'window_valid':valid,'timing_reason':timing['timing_reason'],'quality_reasons':';'.join(sorted(set(reasons))),
                    **{'available_'+m:v for m,v in available.items()},'available_eeg_channels':eeg_n,
                    **{'rest_available_'+m:v for m,v in rest_available.items()},'rest_baseline_prevideo':before,
                    'dataset_revision':REVISION,'session_uid':stable_id([base['participant_id'],int(base['day'])]),
                    'source_bdf':str(paths['file'].relative_to(data)),'source_record_map':str(paths['record_map'].relative_to(data)),
                    'source_metadata':selection['metadata_path'],'window_relative_start_s':start,'window_relative_end_s':end,**features,**normalized})
    return pd.DataFrame(rows),diagnostics


def join_labels(features,data,selections,split_dir,training_ids):
    """Retain excluded annotation rows; expose outcomes only for approved training IDs."""
    chosen={(r['participant_id'],float(r['day'])) for r in selections}
    columns=['cohort','participant_id','day','start_marker','end_marker','video','rating_arousal','rating_valence']
    pieces=[];offset=0
    for chunk in pd.read_csv(data/'labels_train.csv',usecols=columns,na_values=['TESTSUBJECT'],chunksize=4096):
        chunk['annotation_row_id']=np.arange(offset,offset+len(chunk));offset+=len(chunk)
        selected=chunk.loc[[(p,float(d)) in chosen if pd.notna(d) else False for p,d in chunk[['participant_id','day']].itertuples(index=False,name=None)]].copy()
        selected.loc[~selected.participant_id.isin(training_ids),['rating_arousal','rating_valence']]=np.nan
        pieces.append(selected)
    labels=pd.concat(pieces,ignore_index=True)
    require_unique(labels,KEY,'duplicate_annotation_identity');require_unique(features,KEY,'duplicate_event_identity')
    table=labels.merge(features.drop(columns='cohort'),on=KEY,how='left',validate='one_to_one',indicator=True)
    table['exclusion_reason']=np.where(table._merge.eq('left_only'),'unmatched_event',np.where(table.window_valid.eq(True),'','invalid_window'))
    lookup=pd.read_csv(data/'markers.csv');ends=lookup.set_index('Start Marker')['End Marker']
    table['end_code_matches_lookup']=table.start_marker.map(ends).eq(table.end_marker)
    table.loc[~table.end_code_matches_lookup,'exclusion_reason']='end_marker_lookup_mismatch'
    table.loc[~table.end_code_matches_lookup,'window_valid']=False
    for name in ['window_valid','rest_baseline_prevideo']+['available_'+m for m in ('eeg','gsr','resp')]+['rest_available_'+m for m in ('eeg','gsr','resp')]:table[name]=table[name].eq(True)
    table['available_eeg_channels']=table.available_eeg_channels.fillna(0).astype(int)
    table['dataset_revision']=REVISION
    table['session_uid']=[stable_id([p,int(d)]) for p,d in table[['participant_id','day']].itertuples(index=False,name=None)]
    table['trial_uid']=[stable_id([REVISION,p,d,int(a),int(z),v]) for p,d,a,z,v in table[['participant_id','day','start_marker','end_marker','video']].itertuples(index=False,name=None)]
    for scheme in ('participant','video','joint'):
        assignments=pd.read_csv(split_dir/(scheme+'.csv'),usecols=['row_id','split']).set_index('row_id').split
        table['split_'+scheme]=table.annotation_row_id.map(assignments)
        if table['split_'+scheme].isna().any():raise ValueError('missing_frozen_split')
    if not table.loc[table.participant_id.isin(training_ids),'split_participant'].eq('train').all():raise ValueError('training_scope_conflicts_with_frozen_split')
    catalog=pd.read_csv(data/'videos/videos.csv',usecols=['video','video_theme']).rename(columns={'video_theme':'theme'})
    table=table.merge(catalog,on='video',how='left',validate='many_to_one').rename(columns={'rating_arousal':'target_arousal','rating_valence':'target_valence'})
    for target in ('arousal','valence'):
        table['target_'+target]=pd.to_numeric(table['target_'+target],errors='coerce')
        table['eligible_'+target]=table.window_valid&table['target_'+target].between(1,9)
    schema=columns_for(['eeg','gsr','resp'])+columns_for(['eeg','gsr','resp'],True)
    for name in schema:
        if name not in table:table[name]=np.nan
    for modality in ('eeg','gsr','resp'):table['eligible_'+modality]=table.eligible_arousal&table['available_'+modality]
    return table.drop(columns='_merge')


def merge_tables(existing,new):
    """Idempotent union, reject changed signals/QC; never overwrite old target rows."""
    if not existing.trial_uid.is_unique or not new.trial_uid.is_unique:raise ValueError('duplicate_trial_uid')
    old=existing.set_index('trial_uid');fresh=new.set_index('trial_uid');shared=old.index.intersection(fresh.index)
    columns=[c for c in old.columns.intersection(fresh.columns) if c.startswith(('eeg__','gsr__','resp__','norm__','available_','rest_available_')) or c in ['dataset_revision','window_valid','timing_reason','quality_reasons']]
    for c in columns:
        left=old.loc[shared,c];right=fresh.loc[shared,c]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):equal=np.isclose(left,right,rtol=1e-8,atol=1e-9,equal_nan=True).all()
        else:equal=left.fillna('').eq(right.fillna('')).all()
        if not equal:raise ValueError('conflicting_existing_trial:'+c)
    return pd.concat([existing,new.loc[~new.trial_uid.isin(existing.trial_uid)]],ignore_index=True)


def extract_batch(manifest_path,data,out,split_dir,training_ids,existing=None,offset=0,max_sessions=2,max_trials=120):
    os.umask(0o077);data=Path(data).resolve();out=Path(out).resolve();split_dir=Path(split_dir).resolve()
    if out==data or out.is_relative_to(data):raise ValueError('output_inside_read_only_input')
    if offset<0 or not 1<=max_sessions<=50 or not 1<=max_trials<=1000:raise ValueError('invalid_batch_budget')
    manifest_path=Path(manifest_path);manifest=json.loads(manifest_path.read_text());validate_manifest(manifest)
    selections=manifest['participants'][offset:offset+max_sessions]
    if not selections:raise ValueError('empty_batch')
    if len({(r['participant_id'],r['day']) for r in selections})!=len(selections):raise ValueError('duplicate_session_selection')
    out.mkdir(parents=True,exist_ok=True);out.chmod(0o700)
    markers=pd.read_csv(data/'markers.csv')
    if markers['Start Marker'].duplicated().any():raise ValueError('ambiguous_marker_lookup')
    ends=markers.set_index('Start Marker')['End Marker'].to_dict();events=[];diagnostics=[]
    for selection in selections:
        e,d=extract_session(data,selection,manifest,ends,max_trials);events.append(e);diagnostics.extend(d)
    features=pd.concat(events,ignore_index=True)
    new=join_labels(features,data,selections,split_dir,set(training_ids))
    result=merge_tables(pd.read_csv(existing),new) if existing else new
    if not result.trial_uid.is_unique:raise ValueError('duplicate_merged_trial_uid')
    path=out/'trial_features_internal.csv'
    if existing and Path(existing).resolve()==path:raise ValueError('refuse_overwrite_existing_feature_table')
    result.to_csv(path,index=False);features.to_csv(out/'event_features_internal.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'quality_internal.csv',index=False)
    private_json(out/'extraction_provenance_internal.json',{'revision':REVISION,'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'window_s':WINDOW,'rest_window_s':REST_WINDOW,'sessions':len(selections),'session_offset':offset,
        'new_annotation_rows':len(new),'merged_rows':len(result),'eligible_training_arousal':int(new.eligible_arousal.sum()),
        'next_session_offset':offset+len(selections),'manifest_sessions':len(manifest['participants']),
        'complete_manifest':offset==0 and len(selections)==len(manifest['participants']),
        'input_existing_sha256':hashlib.sha256(Path(existing).read_bytes()).hexdigest() if existing else None,
        'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('pilot.py'),Path(__file__).with_name('signals.py')]}})
    for p in out.iterdir():
        if p.is_file():p.chmod(0o600)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','data','out','splits','scope'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--existing',type=Path);parser.add_argument('--session-offset',type=int,default=0)
    parser.add_argument('--max-sessions',type=int,default=2);parser.add_argument('--max-trials',type=int,default=120)
    args=parser.parse_args();ids=json.loads(args.scope.read_text())['training_ids']
    extract_batch(args.manifest,args.data,args.out,args.splits,ids,args.existing,args.session_offset,args.max_sessions,args.max_trials)


if __name__=='__main__':main()
