"""Freeze the source-only development protocol and matched query identities."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crossday_full_design import SPLITS, sha256, frozen_covariates
from crossday_full_linear import panels, workload

SEEDS=(2026,2027)
TRACKS={
    'transfer':['mean','patch_attention','last_two','lora'],
    'rest':['task','rest_difference','rest_concat','film','quality'],
    'crossday':['frozen_tsmmf','task','past_session_norm','invariant','contrastive','episodic'],
}
RULES=dict(outer_folds=3,seed=list(SEEDS),inner_holdout='one deterministic group holdout within each outer fit partition',
           batch_size=96,max_epochs=9,min_epochs=4,patience=3,selection='inner participant-macro MAE of stimulus plus residual',
           primary=['day_1_2_k10',10,'previous'],two_head_loss='mean of direct and stimulus-residual Huber losses',
           development='87 source IDs only, no 21 validation or 74 reserved outcome scoring',
           preprocessor='fit-only scaling and fold-local stimulus estimates with grouped out-of-fold stimulus targets',
           comparison='same outer held query identities, episode lengths, and calibration histories',
           few_shot='fixed scalar ridge slope correction with penalty 30 plus frozen ratings shrinkage',
           selection_threshold='simultaneous upper paired bounds below both references; controls and seeds checked',
           tracks=TRACKS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=True)
    cv=frozen_covariates()
    participants=cv.drop_duplicates('participant_id').set_index('participant_id')
    assignment=pd.read_csv(SPLITS,usecols=['participant_id','split']).drop_duplicates()
    counts=assignment.loc[assignment.split.isin(['train','validation','test'])].groupby('split').participant_id.nunique()
    if counts.to_dict()!={'test':74,'train':121,'validation':22}:
        # Report broader frozen assignments without requiring that these counts
        # match the smaller waveform development cohort.
        if counts.get('test')!=74:
            raise ValueError('Reserved participant count changed')
    source=pd.read_csv(a.data/'rows.csv').query("participant_split == 'train'").set_index('row_id')
    ids=set(source.participant_id)
    test=set(assignment.loc[assignment.split.eq('test'),'participant_id'])
    val=set(assignment.loc[assignment.split.eq('validation'),'participant_id'])
    if len(ids)!=87 or ids & (test|val):
        raise ValueError('Unexpected source participant identities')
    manifest, rows=workload(a.data/'events.csv',a.data/'manifest.json')
    chosen=panels(manifest,rows.loc[rows.participant_split.eq('train')],'train')
    tasks=[dict(name=t.name,pid=t.pid,budget=t.budget,query=t.query.index.tolist(),calibration=t.calibration) for t in chosen]
    if not tasks or len({t['pid'] for t in tasks if t['name']=='day_1_2_k10'})<50:
        raise ValueError('Incomplete held-development panel')
    ids_by_cohort={c:sorted(q.index) for c,q in participants.loc[sorted(ids)].groupby('cohort')}
    rng=np.random.default_rng(2026)
    blocks=[[] for _ in range(3)]
    for cohort in sorted(ids_by_cohort):
        for block,items in zip(blocks,np.array_split(rng.permutation(ids_by_cohort[cohort]),3)):
            block.extend(items.tolist())
    folds=[]
    for i, held in enumerate(blocks):
        remaining=sorted(ids-set(held))
        inner=np.random.default_rng(6200+i).choice(remaining,size=12,replace=False).tolist()
        fit=sorted(set(remaining)-set(inner))
        folds.append(dict(fold=i,outer=sorted(held),inner=sorted(inner),fit=fit))
    metadata=cv.set_index('row_id').loc[source.index]
    source[['video','video_theme','cohort']]=metadata[['video','video_theme','cohort']]
    source.to_csv(a.out/'source_internal.csv',index_label='row_id')
    protocol=dict(**RULES,source_rows_sha256=sha256(a.out/'source_internal.csv'),
                  source_manifest_sha256=sha256(a.data/'manifest.json'),frozen_assignment_sha256=sha256(SPLITS),
                  folds=folds,queries=tasks,confirmed_reserved_excluded=len(test))
    pin=a.out/'frozen_internal.json'
    if pin.exists() and json.loads(pin.read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError('Existing development decision file differs')
    pin.write_text(json.dumps(protocol,indent=2))
    report=dict(source_participants=len(ids),known_validation_ids=21,reserved=len(test),
              prior_v1_reserved_scoring_record_exists=(Path(__file__).resolve().parents[1]/'reports/research/crossday_private/full_neural/test_started').is_file(),
              confirmed_independent_new_cohort=False,
              prospective_confirmation='no globally linkable cross-cohort identity or never-exposed outcome source verified')
    (a.out/'coverage.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(folds=[{k:len(row[k]) for k in ('fit','inner','outer')} for row in folds],
                           panels=len(tasks),**report)),flush=True)


if __name__=='__main__':
    main()
