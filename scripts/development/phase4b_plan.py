"""Label-blind 25-ID recheck and 30/40/50-training-ID coverage proposals. No acquisition."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/eda'))
from download_pilot import inventory,validate_manifest
from remote_inventory import REVISION,REPO

import pandas as pd


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n');path.chmod(0o600)


def plan(data,reports,out,refresh=False):
    os.umask(0o077);out.mkdir(parents=True,exist_ok=True);out.chmod(0o700)
    remote=json.loads((data/'remote_files.json').read_text())
    if refresh:
        from huggingface_hub import HfApi
        info=HfApi().dataset_info(REPO,revision=REVISION,files_metadata=True)
        remote={'repo_id':info.id,'revision':info.sha,'files':[{'path':x.rfilename,'size':x.size} for x in info.siblings]}
    if remote['revision']!=REVISION or (data/'dataset_revision.txt').read_text().strip()!=REVISION:raise ValueError('unpinned_inventory')
    write(out/'remote_metadata_internal.json',remote)
    lookup={x['path']:x['size'] for x in remote['files']}
    frozen=pd.read_csv(reports/'eda/splits_internal/participant.csv',usecols=['participant_id','split'])
    frozen=frozen[frozen.split.ne('excluded')].drop_duplicates()
    if frozen.participant_id.duplicated().any():raise ValueError('ambiguous_frozen_assignment')
    assignments=frozen.set_index('participant_id').split
    manifests={n:json.loads((reports/f'eda/pilot_{n}_internal.json').read_text()) for n in (10,25,50)}
    summaries={}
    for n,m in manifests.items():
        validate_manifest(m)
        if not all(lookup.get(x['path'])==x['size'] for x in m['files']):raise ValueError('remote_path_size_mismatch')
        rows=inventory(m,data);pd.DataFrame(rows).to_csv(out/f'manifest_{n}_files_internal.csv',index=False)
        missing=[{k:r[k] for k in ('path','size')} for r in rows if r['status']=='absent']
        people=pd.DataFrame(m['participants']);people['split']=people.participant_id.map(assignments)
        if people.split.isna().any() or people.participant_id.nunique()!=n:raise ValueError('manifest_scope_mismatch')
        counts=pd.crosstab(people.cohort,people.split).reindex(columns=['train','validation','test'],fill_value=0)
        summaries[str(n)]={'files':len(rows),'total_bytes':m['total_bytes'],'valid_cached':sum(x['status']=='present_size_ok' for x in rows),
            'size_mismatches':sum(x['status']=='size_mismatch' for x in rows),'missing_files':len(missing),'missing_bytes':sum(x['size'] for x in missing),
            'split_counts':people.split.value_counts().to_dict(),'cohort_split_counts':counts.reset_index().to_dict('records')}
        if n==25:
            write(out/'additional_25_allowlist_internal.json',{'revision':REVISION,'repo_id':REPO,'files':missing,'total_bytes':sum(x['size'] for x in missing),'download_authorized':False})
    old=json.loads((reports/'phase35/additional_allowlist_internal.json').read_text())
    new=json.loads((out/'additional_25_allowlist_internal.json').read_text())
    if {(x['path'],x['size']) for x in old['files']}!={(x['path'],x['size']) for x in new['files']}:raise ValueError('missing_25_list_changed')
    # Availability and identity only. No rating/self-report/outcome column is loaded here.
    sessions=pd.read_csv(reports/'eda/metadata_sessions_internal.csv',usecols=['participant_id','day','cohort','metadata_path','has_resting-state','has_emotion-video'])
    segments=pd.read_csv(reports/'eda/metadata_segments_internal.csv',usecols=['participant_id','day','task','bdf_path','map_path'])
    labels=pd.read_csv(data/'labels_train.csv',usecols=['participant_id','day','start_marker','end_marker','video'])
    counts=labels.groupby(['participant_id','day']).size()
    pool=sessions[sessions['has_resting-state']&sessions['has_emotion-video']].copy()
    pool['split']=pool.participant_id.map(assignments)
    pool=pool[pool.split.eq('train')].sort_values(['participant_id','day']).drop_duplicates('participant_id')
    pool['priority']=pool.participant_id.map(lambda p:hashlib.sha256(('phase4b-coverage-v1:'+p).encode()).hexdigest())
    base=pd.DataFrame(manifests[25]['participants']);base['split']=base.participant_id.map(assignments)
    base_train=base[base.split.eq('train')]
    existing=set(base.participant_id);proposals=[]
    for target in (6,8,10):
        chosen=[]
        for cohort in range(1,6):
            need=max(0,target-int((base_train.cohort==cohort).sum()))
            available=pool[pool.cohort.eq(cohort)&~pool.participant_id.isin(existing)].sort_values('priority')
            chosen.extend(available.head(need).to_dict('records'))
        chosen=pd.DataFrame(chosen)
        people=pd.concat([base_train[['participant_id','day','cohort']],chosen[['participant_id','day','cohort']]],ignore_index=True)
        filelist={x['path']:x['size'] for x in manifests[25]['files']}
        for row in chosen.itertuples():
            filelist[row.metadata_path]=lookup[row.metadata_path]
            records=segments[segments.participant_id.eq(row.participant_id)&segments.day.eq(row.day)&segments.task.isin(['resting-state','emotion-video'])]
            if len(records)!=2:raise ValueError('ambiguous_session_records')
            for record in records.itertuples():
                for name in (record.bdf_path,record.map_path):filelist[name]=lookup[name]
        files=[{'path':p,'size':s} for p,s in sorted(filelist.items())]
        proposal={'repo_id':REPO,'revision':REVISION,'participants':pd.concat([base,chosen],ignore_index=True).astype(object).where(lambda x:x.notna(),None).to_dict('records'),'files':files,'total_bytes':sum(x['size'] for x in files),'download_authorized':False}
        states=inventory(proposal,data)
        expected=sum(int(counts.get((r.participant_id,r.day),0)) for r in people.itertuples())
        chosen.to_csv(out/f'supplement_{target*5}_participants_internal.csv',index=False)
        write(out/f'supplement_{target*5}_manifest_internal.json',proposal)
        proposals.append({'target_training_IDs':target*5,'actual_training_IDs':len(people),'additional_training_IDs':len(chosen),
            'training_IDs_by_cohort':people.groupby('cohort').size().to_dict(),'all_manifest_IDs':len(proposal['participants']),
            'expected_training_annotation_trials_before_QC':expected,'missing_files':sum(x['status']=='absent' for x in states),
            'missing_bytes':sum(x['size'] for x in states if x['status']=='absent'),'full_manifest_bytes':proposal['total_bytes'],
            'reserved_IDs_reassigned':False,'new_training_outcomes_used_for_selection':False})
    usage=shutil.disk_usage(data)
    authorization={'revision':REVISION,'manifest_sha256':hashlib.sha256((out/'additional_25_allowlist_internal.json').read_bytes()).hexdigest(),
        'institutional_storage_authorized':False,'quota_verified':False,'approved_bytes':0}
    write(out/'storage_authorization_template_internal.json',authorization)
    summary={'checked_at':datetime.now(ZoneInfo('Europe/Paris')).isoformat(timespec='seconds'),'revision':REVISION,'remote_refreshed':refresh,
        'free_shared_bytes':usage.free,'quota_verified':False,'quota_tools':{x:shutil.which(x) for x in ['quota','lfs','xfs_quota']},
        'manifests':summaries,'supplemental_proposals':proposals,'selection':'keep fixed25; frozen train only; first available day; SHA256 phase4b-coverage-v1 order; no outcomes or rating availability used',
        'annotation_counts_are_QC_upper_bounds':True,'no_acquisition':True}
    write(out/'expansion_summary_internal.json',summary)
    print(json.dumps({'fixed25':summaries['25'],'proposals':proposals,'free_shared_bytes':usage.free,'quota_verified':False},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data');parser.add_argument('--reports',type=Path,default=ROOT/'reports');parser.add_argument('--out',type=Path,default=ROOT/'reports/phase4b');parser.add_argument('--refresh-remote',action='store_true')
    a=parser.parse_args();plan(a.data,a.reports,a.out,a.refresh_remote)
