"""Recheck fixed acquisition; propose additional coverage using metadata only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd
from planning import expansion,ROOT
from phase4a_run import OUT,save_json


def plan():
    os.umask(0o077)
    summary=expansion(OUT)
    remote=json.loads((OUT/'remote_metadata_internal.json').read_text())
    local=json.loads((ROOT/'data/remote_files.json').read_text())
    assert remote['revision']==local['revision']==(ROOT/'data/dataset_revision.txt').read_text().strip()
    lookup={x['path']:x['size'] for x in remote['files']}
    manifest=json.loads((ROOT/'reports/eda/pilot_25_internal.json').read_text())
    assert all(lookup[x['path']]==x['size'] for x in manifest['files'])
    assert sum(x['size'] for x in manifest['files'])==manifest['total_bytes']
    quota={'available':False,'verified':False,'reason':'quota command unavailable; shared free bytes are not a personal allowance'}
    if shutil.which('quota'):
        result=subprocess.run(['quota','-s'],text=True,capture_output=True,timeout=15)
        (OUT/'quota_output_internal.txt').write_text(result.stdout+result.stderr)
        quota={'available':True,'verified':False,'exit_code':result.returncode,'reason':'raw output requires applicable filesystem/account interpretation'}
    summary.update(remote_revision_verified=True,remote_manifest_sizes_verified=True,quota=quota)
    save_json('expansion_summary_internal.json',summary)
    # No label tables/candidate rating counts: only identity, day, cohort and record availability.
    frozen=pd.read_csv(ROOT/'reports/eda/splits_internal/participant.csv',usecols=['participant_id','split'])
    assignments=frozen[frozen.split.ne('excluded')].drop_duplicates()
    assert not assignments.participant_id.duplicated().any()
    assignment=assignments.set_index('participant_id').split
    sessions=pd.read_csv(ROOT/'reports/eda/metadata_sessions_internal.csv')
    segments=pd.read_csv(ROOT/'reports/eda/metadata_segments_internal.csv')
    existing=pd.DataFrame(manifest['participants'])
    existing['frozen_split']=existing.participant_id.map(assignment)
    counts=existing[existing.frozen_split.eq('train')].groupby('cohort').participant_id.nunique().to_dict()
    candidates=sessions[sessions['has_resting-state'] & sessions['has_emotion-video']].copy()
    candidates['split']=candidates.participant_id.map(assignment)
    candidates=candidates[candidates.split.eq('train') & ~candidates.participant_id.isin(existing.participant_id)]
    # The first available day is fixed before any new features or outcomes are inspected.
    candidates=candidates.sort_values(['participant_id','day']).drop_duplicates('participant_id')
    candidates['priority']=candidates.participant_id.map(lambda p:hashlib.sha256(('phase4a-coverage-v1:'+p).encode()).hexdigest())
    chosen=[]
    for cohort in range(1,6):
        pool=candidates[candidates.cohort.eq(cohort)].sort_values('priority')
        chosen.extend(pool.head(max(0,5-counts.get(cohort,0))).to_dict('records'))
    chosen=pd.DataFrame(chosen)
    assert chosen.split.eq('train').all()
    chosen.to_csv(OUT/'coverage_candidates_internal.csv',index=False)
    filelist={}
    for row in chosen.itertuples():
        filelist[row.metadata_path]=lookup[row.metadata_path]
        records=segments[segments.participant_id.eq(row.participant_id)&segments.day.eq(row.day)&segments.task.isin(['resting-state','emotion-video'])]
        assert len(records)==2
        for record in records.itertuples():
            for path in (record.bdf_path,record.map_path):filelist[path]=lookup[path]
    additional=[{'path':p,'size':s} for p,s in sorted(filelist.items()) if not (ROOT/'data'/p).exists()]
    save_json('coverage_allowlist_internal.json',{'repo_id':manifest['repo_id'],'revision':manifest['revision'],'files':additional,
        'total_bytes':sum(x['size'] for x in additional),'download_authorized':False,
        'selection':'Proposal only: minimum 5 frozen-training IDs per cohort; existing 25 retained; sha256 phase4a-coverage-v1 priority; first eligible metadata day; no target/performance access'})
    save_json('coverage_summary.json',{'target_training_IDs_per_cohort':5,'additional_IDs':len(chosen),
        'additional_IDs_by_cohort':chosen.groupby('cohort').size().to_dict(),
        'additional_absent_files':len(additional),'additional_absent_bytes':sum(x['size'] for x in additional),
        'reserved_IDs_moved':False,'representative_benchmark':False,'minimum_is_engineering_goal_not_power_analysis':True})
    print('Fixed expansion:',summary['actual_missing_files'],summary['actual_missing_bytes'],'bytes; quota unverified.')
    print('Additional label-blind proposal:',len(chosen),'training IDs; not acquired.')


if __name__=='__main__':plan()
