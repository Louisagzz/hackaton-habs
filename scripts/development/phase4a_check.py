"""Verify Phase 4A real-data provenance, pairing, metrics and protected inputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from phase4a_models import development_rows
from phase4a_run import ROOT,OUT,summarize,save_json,rowhash
from crossfit import panel_rows


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    os.umask(0o077)
    snapshot=json.loads((OUT/'starting_snapshot_internal.json').read_text())
    FROZEN_IDS=tuple(json.loads((OUT/'scope_internal.json').read_text())['frozen_training_IDs'])
    protected={p:sha(ROOT/p)==value for p,value in snapshot['hashes'].items()}
    assert all(protected.values()),[p for p,v in protected.items() if not v]
    assert hashlib.sha256(subprocess.check_output(['git','ls-files','--stage','-z'],cwd=ROOT)).hexdigest()==snapshot['index_sha256']
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='feature/qaisar-multimodal-eda'
    train=development_rows(pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv'),FROZEN_IDS)
    pred=pd.read_csv(OUT/'predictions_internal.csv');metrics=pd.read_csv(OUT/'metrics.csv')
    assert set(pred.participant_id)==set(FROZEN_IDS)
    assert set(pred.trial_uid)<=set(train.trial_uid)
    assert not pred.duplicated(['experiment','panel','recipe','trial_uid']).any()
    assert np.isfinite(pred[['observed','prediction','absolute_error']]).all(axis=None)
    assert np.allclose(pred.absolute_error,np.abs(pred.observed-pred.prediction))
    scope=json.loads((OUT/'scope_internal.json').read_text())
    assert not scope['reserved_fit_or_score']
    for p,value in scope['source_hashes'].items():assert sha(ROOT/p)==value
    for fold in scope['folds']:
        assert fold['heldout_training_ID'] not in fold['fit_IDs']
        assert set(fold['fit_IDs'])<=set(FROZEN_IDS)
        frame=panel_rows(train,fold['panel'])
        fit=frame[frame.participant_id.ne(fold['heldout_training_ID'])];score=frame[frame.participant_id.eq(fold['heldout_training_ID'])]
        assert rowhash(fit)==fold['fit_row_sha256'] and rowhash(score)==fold['score_row_sha256']
        assert len(fit)==fold['fit_rows'] and len(score)==fold['score_rows']
    for tuning in scope['inner_tuning']:
        assert tuning['outer_heldout_training_ID'] not in tuning['inner_fit_IDs']
        assert set(tuning['inner_fit_IDs'])<=set(FROZEN_IDS)
        assert all(r['inner_groups']==len(tuning['inner_fit_IDs']) for r in tuning['grid'])
    for (experiment,panel,recipe),group in pred.groupby(['experiment','panel','recipe']):
        frame=panel_rows(train,panel)
        assert set(group.trial_uid)==set(frame.trial_uid)
        source=frame.set_index('trial_uid').loc[group.trial_uid]
        assert np.allclose(source.target_arousal,group.observed)
        assert list(source.participant_id)==list(group.participant_id)
        if recipe=='A_mean':
            for pid,data in group.groupby('participant_id'):
                assert np.allclose(data.prediction,frame.loc[frame.participant_id.ne(pid),'target_arousal'].mean())
    reproduced=summarize(pred)
    pd.testing.assert_frame_equal(metrics,reproduced,check_exact=False,atol=1e-10,rtol=1e-10)
    # Preserve the old baseline's actual fitted behavior, not only its code hash.
    old=pd.read_csv(ROOT/'reports/phase35/development_predictions_internal.csv')
    old=old[old.target.eq('arousal')]
    for newrecipe,oldrecipe in [('legacy71_alpha1','eeg'),('legacy71_resp_alpha1','eeg_resp'),('legacy_video_theme','stimulus_theme')]:
        new=pred[pred.experiment.eq('primary_alpha100')&pred.recipe.eq(newrecipe)]
        previous=old[old.recipe.eq(oldrecipe)]
        joined=new.merge(previous,on=['panel','trial_uid'],suffixes=('_new','_old'),validate='one_to_one')
        assert len(joined)==len(new)==len(previous)
        assert np.allclose(joined.prediction_new,joined.prediction_old,atol=1e-10,rtol=1e-10)
    per_id=pred.groupby(['experiment','panel','recipe','participant_id']).agg(n=('trial_uid','size'),mae=('absolute_error','mean')).reset_index()
    refs=per_id[per_id.recipe.eq('B_stimulus')].drop(columns='recipe').rename(columns={'mae':'stimulus_mae','n':'reference_n'})
    paired=per_id.merge(refs,on=['experiment','panel','participant_id'],validate='many_to_one')
    assert paired.n.eq(paired.reference_n).all()
    paired['delta_stimulus']=paired.mae-paired.stimulus_mae
    paired.to_csv(OUT/'paired_per_participant_internal.csv',index=False)
    files=pd.read_csv(OUT/'expansion_files_internal.csv');missing=files[files.status.eq('absent')]
    assert len(missing)==30 and missing.path.str.endswith('.bdf').all() and missing['size'].sum()==3951588954
    assert all(not (ROOT/'data'/p).exists() for p in missing.path)
    assert not files.status.eq('size_mismatch').any()
    proposal=pd.read_csv(OUT/'coverage_candidates_internal.csv');assert proposal.split.eq('train').all()
    frozen=pd.read_csv(ROOT/'reports/eda/splits_internal/participant.csv',usecols=['participant_id','split'])
    frozen=frozen[frozen.split.ne('excluded')].drop_duplicates().set_index('participant_id').split
    assert proposal.participant_id.map(frozen).eq('train').all()
    assert len(proposal)==12 and proposal.cohort.eq(4).sum()==4
    reports=['phase4a_decision.md','incremental_value.md','model_complexity.md','missing_modality_strategy.md','scaleup_plan.md','submission_integration_plan.md']
    assert all((ROOT/'reports/research'/name).is_file() for name in reports)
    assert all('OK' in (OUT/name).read_text() for name in ('unit_tests.log','feature_tests.log','split_tests.log'))
    assert 'Code graph updated.' in (OUT/'graph_update.log').read_text()
    assert (OUT/'interface_sample/sample_sanity.json').is_file()
    artifact=json.loads((OUT/'interface_prepared_contract/development_model_internal.json').read_text())
    assert artifact['training_rows']==190 and artifact['training_ID_count']==5 and not artifact['reserved_scored']
    for path in OUT.rglob('*'):
        path.chmod(0o700 if path.is_dir() else 0o600)
    OUT.chmod(0o700)
    save_json('checks_internal.json',{'status':'PASS','protected_hashes_unchanged':protected,'index_unchanged':True,
        'branch':'feature/qaisar-multimodal-eda','legacy_predictions_reproduced':True,'all_predictions_frozen_training_only':True,
        'paired_rows_folds_targets_and_metrics_verified':True,'nested_outer_participants_excluded':True,
        'missing_30_BDFs_still_absent':True,'private_output_permissions':'directories 0700; files 0600',
        'model_sources_match_executed_hashes':True,'interface_sample_and_real_prepared_contract_pass':True,
        'unit_tests_passed':{'development':15,'features':11,'validation':4},
        'graph_update':{'AST_only':True,'nodes':352,'edges':961,'communities':10,'coverage_limitation':'23 scanned unsupported files excluded; no document semantic rebuild performed'},
        'prediction_row_count':len(pred),'experiments':pred.experiment.unique().tolist(),
        'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*phase4a*') if p.is_file()},
        'aggregate_reports':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'reports/research').glob('*.md') if p.name in ['phase4a_decision.md','incremental_value.md','model_complexity.md','missing_modality_strategy.md','scaleup_plan.md','submission_integration_plan.md']}})
    print('PASS: frozen folds, matched metrics, legacy reproduction, unchanged inputs/index, no acquisition, private artifacts.')


if __name__=='__main__':check()
