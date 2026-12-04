"""Lightweight tests and private real-pilot contract checks; no model evaluation."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np
import pandas as pd

from baselines import RECIPES,columns_for,readiness
from pilot import ROOT


def main():
    os.umask(0o077)
    out=ROOT/'reports/phase3'
    r=json.loads((out/'aggregate_internal.json').read_text())
    table=pd.read_csv(out/'trial_features_internal.csv')
    event=pd.read_csv(out/'event_features_target_blind_internal.csv')
    headers=pd.read_csv(out/'headers_internal.csv')
    q=pd.read_csv(out/'waveform_quality_internal.csv')
    files=pd.read_csv(out/'files_internal.csv')
    assert len(files)==50 and files.size_ok.all()
    assert table.trial_uid.is_unique and len(table)==r['annotation_trial_rows']
    assert event.event_uid.is_unique
    assert not any(c.startswith('target_') or c in ['rating_arousal','rating_valence','self_reported_emotion_1','final_emotion_label','expected_emotion_label'] for c in event)
    assert not any(c in table for c in ['final_emotion_label','expected_emotion_label','default_emotion_label','flagged_outliers'])
    numeric=[c for c in table if c.startswith(('eeg__','gsr__','resp__','norm__'))]
    assert not np.isinf(table[numeric].to_numpy(dtype=float)).any()
    assert not any('ecg' in c.lower() or 'gaze' in c.lower() or 'pupil' in c.lower() for c in numeric)
    assert set(headers.modality)<={'EEG','GSR','RESPIRATION','ECG'}
    bounds=q[q.end_sample_exclusive.notna()].merge(headers[['participant_id','day','task','name','valid_samples']],left_on=['participant_id','day','task','channel'],right_on=['participant_id','day','task','name'],validate='many_to_one')
    assert bounds.start_sample.ge(0).all() and bounds.end_sample_exclusive.le(bounds.valid_samples).all()
    assert (bounds.end_sample_exclusive-bounds.start_sample).eq(bounds.sample_count).all()
    original=pd.read_csv(ROOT/'data/labels_train.csv',na_values=['TESTSUBJECT'])
    source=original.loc[table.annotation_row_id]
    for field,old in [('target_arousal','rating_arousal'),('target_valence','rating_valence')]:
        assert np.array_equal(table[field].to_numpy(),source[old].to_numpy(),equal_nan=True)
    for field in ['participant_id','video','start_marker','end_marker','day','cohort']:
        assert np.array_equal(table[field].to_numpy(),source[field].to_numpy())
    overlaps={}
    for scheme in ['participant','video','joint']:
        frozen=pd.read_csv(ROOT/f'reports/eda/splits_internal/{scheme}.csv').set_index('row_id').split
        assert table['split_'+scheme].equals(table.annotation_row_id.map(frozen).rename('split_'+scheme))
        groups=['participant_id'] if scheme=='participant' else ['video'] if scheme=='video' else ['participant_id','video']
        for field in groups:
            for a,b in [('train','validation'),('train','test'),('validation','test')]:
                overlap=set(table.loc[table['split_'+scheme].eq(a),field]) & set(table.loc[table['split_'+scheme].eq(b),field])
                assert not overlap;overlaps[f'{scheme}:{field}:{a}:{b}']=0
    assert not table.target_arousal.astype(str).str.contains('TESTSUBJECT').any()
    assert table.loc[table.eligible_arousal,'event_uid'].notna().all()
    assert table.loc[table.eligible_arousal,'event_uid'].is_unique
    assert table.loc[table.eligible_arousal,'window_valid'].all()
    for recipe,modalities in RECIPES.items():
        names=columns_for(modalities,recipe.endswith('restnorm'))
        assert not any('target' in name or 'emotion_label' in name for name in names)
    readiness(table).to_csv(out/'baseline_readiness_internal.csv',index=False)
    # Source hashes must reflect precisely the scripts that created these results.
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value for name,value in r['source_hashes'].items())
    assert stat.S_IMODE(out.stat().st_mode)==0o700
    assert all(stat.S_IMODE(p.stat().st_mode)&0o077==0 for p in out.iterdir() if p.is_file())
    tests={}
    for folder in ['scripts/features','scripts/eda','scripts/validation']:
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s',folder,'-p','test_*.py'],cwd=ROOT,capture_output=True,text=True)
        tests[folder]={'exit_code':result.returncode,'summary':result.stderr.strip()}
        if result.returncode:raise AssertionError(f'Test failure in {folder}: {result.stderr}')
    for p in (ROOT/'scripts/features').glob('*.py'):compile(p.read_text(),str(p),'exec')
    diff=subprocess.run(['git','diff','--check','--','.gitignore','scripts'],cwd=ROOT,capture_output=True,text=True)
    assert diff.returncode==0
    guard=subprocess.run(['git','diff','HEAD','--name-only','--','process.py','requirements.txt','.github'],cwd=ROOT,capture_output=True,text=True)
    assert not guard.stdout.strip()
    index=subprocess.run(['git','ls-files','--stage','-z'],cwd=ROOT,capture_output=True,check=True).stdout
    prior=json.loads((ROOT/'reports/eda/phase2b_checks.json').read_text())
    index_unchanged=hashlib.sha256(index).hexdigest()==prior['index_entry_signature_sha256']
    assert index_unchanged
    result={'status':'PASS','tests':tests,'real_trials':len(table),'unique_joined_eligible_arousal':int(table.eligible_arousal.sum()),
            'sample_bound_audits':len(bounds),'prohibited_group_overlaps':overlaps,'source_hashes_current':True,
            'targets_verified_against_original_rows':True,'owner_only_output_permissions':True,
            'index_unchanged_since_phase2b':index_unchanged,'syntax_and_source_diff':'PASS','submission_and_workflow_unchanged':True,
            'unresolved_or_failed_validations':{'unmatched_annotation_events':r['unmatched_annotation_rows'],
                'short_marker_window_exclusions':r['timing_reasons'].get('window_exceeds_end_marker',0),
                'GSR_unavailable_on_otherwise_eligible_trials':r['eligible_arousal']-r['eligible_modality_arousal']['gsr'],
                'full_stimulus_offset_semantics':'UNRESOLVED','rating_period_semantics':'UNRESOLVED',
                'stimulus_attributed_SCR':'NOT_VALIDATED','short_window_respiration_rate':'NOT_VALIDATED',
                'ECG_scaling':'UNRESOLVED','acquisition_discontinuity_absence':'NOT_ESTABLISHED'},
            'real_baseline_fit':False,'real_heldout_evaluation':False}
    (out/'checks_internal.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: 25 synthetic tests, real joins/sample bounds/splits, source hashes, permissions and unchanged index. No held-out evaluation.')


if __name__=='__main__':main()
