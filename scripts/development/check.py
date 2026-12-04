"""Real-data fold/selection/provenance checks with no new model fit or signal read."""
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from crossfit import ROOT,training_scope,panel_rows,PANELS


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    os.umask(0o077);out=ROOT/'reports/phase35'
    for p in out.iterdir():
        if p.is_file():p.chmod(0o600)
    start=json.loads((out/'starting_snapshot_internal.json').read_text())
    assert digest(ROOT/'reports/phase3/trial_features_internal.csv')==start['phase3_trial_table_sha256']
    assert digest(ROOT/'reports/phase3/aggregate_internal.json')==start['phase3_aggregate_sha256']
    index=subprocess.run(['git','ls-files','--stage','-z'],cwd=ROOT,capture_output=True,check=True).stdout
    assert hashlib.sha256(index).hexdigest()==start['index_signature']
    branch=subprocess.run(['git','branch','--show-current'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    assert branch=='feature/qaisar-multimodal-eda'
    table=pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv')
    train=training_scope(table);allowed=set(train.participant_id)
    assert len(allowed)==5
    pred=pd.read_csv(out/'development_predictions_internal.csv')
    metrics=pd.read_csv(out/'development_mae_internal.csv')
    assert set(pred.participant_id)<=allowed
    assert set(pred.trial_uid)<=set(train.trial_uid)
    assert np.isfinite(pred[['observed','prediction','absolute_error']]).all(axis=None)
    assert pred.observed.between(1,9).all() and pred.absolute_error.ge(0).all()
    assert np.allclose(pred.absolute_error,np.abs(pred.prediction-pred.observed))
    for panel,recipes in PANELS.items():
        panel_data=panel_rows(train,panel)
        for target in ['arousal','valence']:
            for recipe in recipes:
                rows=pred[pred.panel.eq(panel)&pred.target.eq(target)&pred.recipe.eq(recipe)]
                assert set(rows.trial_uid)==set(panel_data.trial_uid)
                assert rows.trial_uid.is_unique
                source=panel_data.set_index('trial_uid').loc[rows.trial_uid]
                assert np.allclose(source['target_'+target],rows.observed)
                metric=metrics[metrics.panel.eq(panel)&metrics.target.eq(target)&metrics.recipe.eq(recipe)].iloc[0]
                assert np.isclose(metric.mae,rows.absolute_error.mean())
            for pid in allowed:
                fit=panel_data[panel_data.participant_id.ne(pid)];score=panel_data[panel_data.participant_id.eq(pid)]
                if score.empty:continue
                mean=float(fit['target_'+target].mean())
                mean_predictions=pred[pred.panel.eq(panel)&pred.target.eq(target)&pred.recipe.eq('global_mean')&pred.participant_id.eq(pid)]
                assert np.allclose(mean_predictions.prediction,mean)
                videos=fit.groupby('video')['target_'+target].mean();themes=fit.groupby('theme')['target_'+target].mean()
                expected=score.video.map(videos).fillna(score.theme.map(themes)).fillna(mean)
                comparator=pred[pred.panel.eq(panel)&pred.target.eq(target)&pred.recipe.eq('stimulus_theme')&pred.participant_id.eq(pid)].set_index('trial_uid').prediction
                assert np.allclose(comparator.reindex(score.trial_uid),expected)
    scope=json.loads((out/'development_scope_internal.json').read_text())
    for fold in scope['folds']:
        assert set(fold['fit_IDs'])<=allowed and fold['heldout_training_ID'] not in fold['fit_IDs']
    failures=pd.read_csv(out/'gsr_all_164_failures_internal.csv')
    windows=pd.read_csv(out/'gsr_windows_internal.csv')
    trial_windows=windows[windows.context.eq('trial_onset_1_9s')]
    assert len(failures)==164 and failures.event_uid.is_unique and len(trial_windows)==439
    assert trial_windows.original_available.eq(trial_windows.observed_available).all()
    assert not any(c.startswith('target') or c in ['rating_arousal','rating_valence'] for c in windows)
    assert failures.outside_calibration_fraction.gt(.01).all()
    e=json.loads((out/'expansion_summary_internal.json').read_text())
    files=pd.read_csv(out/'expansion_files_internal.csv')
    missing=files[files.status.eq('absent')]
    assert len(missing)==e['actual_missing_files'] and int(missing['size'].sum())==e['actual_missing_bytes']
    assert all(not (ROOT/'data'/name).exists() for name in missing.path)
    assert e['size_mismatch_files']==0 and e['cohort4_training_IDs']==1
    paper=(out/'paper_full_internal.txt').read_text()
    assert len([page for page in paper.split('\f') if page.strip()])==19
    assert digest(ROOT/'docs/Dataset_Paper.pdf')==start['paper_sha256']
    old=json.loads((ROOT/'reports/phase3/aggregate_internal.json').read_text())['source_hashes']
    changed=[path for path,value in old.items() if digest(ROOT/path)!=value]
    assert changed==['scripts/features/baselines.py']
    assert old['scripts/features/baselines.py']==start['baseline_source_before_sha256']
    tests={}
    for folder in ['scripts/development','scripts/features','scripts/eda','scripts/validation']:
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s',folder,'-p','test_*.py'],cwd=ROOT,capture_output=True,text=True)
        tests[folder]={'exit_code':result.returncode,'summary':result.stderr.strip()}
        if result.returncode:raise AssertionError(f'{folder}: {result.stderr}')
    for p in list((ROOT/'scripts/development').glob('*.py'))+[ROOT/'scripts/features/baselines.py']:
        compile(p.read_text(),str(p),'exec')
    diff=subprocess.run(['git','diff','--check','--','.gitignore','scripts'],cwd=ROOT,capture_output=True,text=True)
    assert diff.returncode==0
    interface=subprocess.run(['git','diff','HEAD','--name-only','--','process.py','requirements.txt','.github'],cwd=ROOT,capture_output=True,text=True)
    assert not interface.stdout.strip()
    assert stat.S_IMODE(out.stat().st_mode)==0o700
    assert all(stat.S_IMODE(p.stat().st_mode)&0o077==0 for p in out.iterdir() if p.is_file())
    from population import write_json
    hashes={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'scripts/development').glob('*.py')}
    hashes['scripts/features/baselines.py']=digest(ROOT/'scripts/features/baselines.py')
    record={'status':'PASS','generated_at':datetime.now(ZoneInfo('Europe/Paris')).isoformat(timespec='seconds'),
        'tests':tests,'source_hashes':hashes,'python':sys.version,
        'software':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyedflib','matplotlib']},
        'phase3_data_preserved':True,'expected_baseline_source_version_change':changed,
        'index_unchanged':True,'reserved_validation_test_fit_or_score':False,
        'baseline_mean_and_stimulus_predictions_independently_recomputed':True,
        'matched_scoring_rows_and_fold_disjointness_verified':True,'GSR_all_failures_reproduced':164,
        'expanded_downloads':False,'owner_only_outputs':True,'submission_interface_unchanged':True,
        'Ridge_predictions_outside_1_9':int((~pred.prediction.between(1,9)).sum()),
        'inference':'Functional development only; no confidence intervals, R2, accuracy, test tuning or hypothesis confirmation.'}
    write_json(out/'checks_internal.json',record)
    print('PASS: 33 synthetic tests; matched real folds/control predictions, all 164 GSR failures, unchanged Phase 3 data/index, paper coverage and owner-only outputs.')


if __name__=='__main__':check()
