"""Fixed-alpha engineering crossfits using ONLY frozen training participants.

Reserved validation/test rows are neither fitted nor scored. Panels fix the
same held-out rows for all compared recipes; no scientific inference or tuning.
"""
import hashlib
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/features'))
sys.path.insert(0,str(ROOT/'scripts/eda'))
from baselines import TrainingOnlyBaseline,columns_for,BASELINE_API_VERSION
from population import write_json

ALPHA=1.
PANELS={
    'eeg_resp_matched':['global_mean','stimulus_theme','eeg','resp','eeg_resp','eeg_resp_restnorm'],
    'complete_fusion_matched':['global_mean','stimulus_theme','eeg','resp','eeg_resp','gsr','eeg_gsr','fusion','eeg_resp_restnorm','fusion_restnorm'],
}


def training_scope(table):
    result=table[table.split_participant.eq('train')].copy()
    if result.empty or not result.split_participant.eq('train').all():raise ValueError('no_frozen_training_scope')
    return result


def panel_rows(training,panel):
    if not training.split_participant.eq('train').all():raise ValueError('reserved_rows_in_development')
    valid=training.eligible_arousal.eq(True)&training.eligible_valence.eq(True)
    for modality in ['eeg','resp']+(['gsr'] if panel=='complete_fusion_matched' else []):
        valid &= training['available_'+modality].eq(True)&training['rest_available_'+modality].eq(True)
    valid &= training.rest_baseline_prevideo.eq(True)
    return training.loc[valid].copy()


def fit_predict(training,heldout,recipe,target):
    if set(training.participant_id)&set(heldout.participant_id):raise ValueError('crossfit_participant_overlap')
    if not training.split_participant.eq('train').all() or not heldout.split_participant.eq('train').all():
        raise ValueError('reserved_participants_must_not_be_fit_or_scored')
    model=TrainingOnlyBaseline(recipe,alpha=ALPHA,target=target).fit(training,scheme='participant')
    if model.training_trial_ids!=set(training.trial_uid):raise ValueError('unmatched_training_panel_rows')
    # Remove outcomes before prediction, making accidental target access fail.
    x=heldout.drop(columns=[c for c in heldout if c.startswith('target_')])
    prediction=model.predict(x)
    if not np.isfinite(prediction).all():raise ValueError('nonfinite_predictions')
    return np.asarray(prediction,dtype=float)


def run():
    os.umask(0o077);out=ROOT/'reports/phase35'
    table=pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv')
    training=training_scope(table)
    ids=sorted(training.participant_id.unique())
    assert len(ids)==5
    results=[];folds=[]
    panel_counts={}
    for panel,recipes in PANELS.items():
        frame=panel_rows(training,panel)
        panel_counts[panel]={'rows':len(frame),'eligible_IDs':frame.participant_id.nunique(),
            'cohort_rows':frame.groupby('cohort').size().to_dict(),'recipes':recipes,
            'row_uid_sha256':hashlib.sha256('\n'.join(sorted(frame.trial_uid)).encode()).hexdigest()}
        for pid in ids:
            fit=frame[frame.participant_id.ne(pid)];score=frame[frame.participant_id.eq(pid)]
            fold={'panel':panel,'heldout_training_ID':pid,'fit_IDs':sorted(fit.participant_id.unique()),
                  'fit_rows':len(fit),'score_rows':len(score),'status':'executed' if len(score) else 'no_eligible_holdout_rows'}
            folds.append(fold)
            if score.empty:continue
            if fit.participant_id.nunique()<2:raise ValueError('insufficient_groups_for_functional_crossfit')
            for target in ['arousal','valence']:
                y=score['target_'+target].to_numpy()
                for recipe in recipes:
                    prediction=fit_predict(fit,score,recipe,target)
                    for row,pred,actual in zip(score.itertuples(),prediction,y,strict=True):
                        results.append({'panel':panel,'target':target,'recipe':recipe,'trial_uid':row.trial_uid,
                            'participant_id':row.participant_id,'cohort':row.cohort,'observed':actual,'prediction':pred,
                            'absolute_error':abs(pred-actual),'fit_ID_count':fit.participant_id.nunique()})
    predictions=pd.DataFrame(results)
    if not set(predictions.participant_id)<=set(ids):raise ValueError('reserved_participant_prediction')
    assert not predictions.duplicated(['panel','target','recipe','trial_uid']).any()
    predictions.to_csv(out/'development_predictions_internal.csv',index=False)
    per_id=predictions.groupby(['panel','target','recipe','participant_id','cohort']).agg(n=('trial_uid','size'),mae=('absolute_error','mean')).reset_index()
    per_id.to_csv(out/'development_per_participant_internal.csv',index=False)
    per_cohort=predictions.groupby(['panel','target','recipe','cohort']).agg(n=('trial_uid','size'),IDs=('participant_id','nunique'),mae=('absolute_error','mean')).reset_index()
    per_cohort.to_csv(out/'development_per_cohort_internal.csv',index=False)
    summary=[]
    for (panel,target),group in predictions.groupby(['panel','target'],sort=False):
        reference=group[group.recipe.eq('global_mean')].set_index('trial_uid')
        stimulus=group[group.recipe.eq('stimulus_theme')].set_index('trial_uid')
        for recipe,rows in group.groupby('recipe',sort=False):
            rows=rows.set_index('trial_uid')
            if set(rows.index)!=set(reference.index):raise ValueError('unmatched_comparison_rows')
            mae=float(rows.absolute_error.mean())
            summary.append({'panel':panel,'target':target,'recipe':recipe,'n':len(rows),'IDs':rows.participant_id.nunique(),
                'mae':mae,'participant_macro_mae':float(rows.groupby('participant_id').absolute_error.mean().mean()),
                'delta_mae_vs_global':float((rows.absolute_error-reference.absolute_error.reindex(rows.index)).mean()),
                'delta_mae_vs_stimulus':float((rows.absolute_error-stimulus.absolute_error.reindex(rows.index)).mean()),
                'predictions_outside_1_9':int((~rows.prediction.between(1,9)).sum()),
                'prediction_min':float(rows.prediction.min()),'prediction_max':float(rows.prediction.max())})
    metrics=pd.DataFrame(summary);metrics.to_csv(out/'development_mae_internal.csv',index=False)
    write_json(out/'development_scope_internal.json',{'baseline_api_version':BASELINE_API_VERSION,'alpha':ALPHA,
        'outer_training_IDs':ids,'outer_training_ID_count':len(ids),'panels':panel_counts,'folds':folds,
        'raw_outer_training_rows':len(training),'eligible_both_targets_before_GSR':int((training.eligible_arousal & training.eligible_valence).sum()),
        'outer_training_exclusions':training.exclusion_reason.fillna('eligible').value_counts().to_dict(),
        'reserved_validation_test_fitted':False,'reserved_validation_test_scored':False,
        'tuning':False,'confidence_intervals':False,'R2_or_accuracy':False,
        'metrics':summary,'interpretation':'Functional engineering LOPO only; five original training IDs, four complete-case IDs. No scientific validation or between-panel modality contribution claim.'})
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for i,target in enumerate(['arousal','valence']):
        for j,panel in enumerate(PANELS):
            data=metrics[metrics.target.eq(target)&metrics.panel.eq(panel)]
            axes[i,j].barh(data.recipe,data.mae)
            axes[i,j].set(xlabel='Cross-fit MAE (no confidence intervals)',title=f'{target}: {panel}\nn={int(data.n.iloc[0])}, IDs={int(data.IDs.iloc[0])}')
    fig.suptitle('Reserved-training-ID engineering diagnostics only; not final performance')
    fig.tight_layout();fig.savefig(out/'development_mae.png',dpi=200);fig.savefig(out/'development_mae.pdf');plt.close(fig)
    print('Development crossfits complete: 190-row/5-ID EEG-resp panel; 121-row/4-ID complete panel; reserved validation/test neither fitted nor scored.')


if __name__=='__main__':run()
