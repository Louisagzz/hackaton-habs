"""CPU-only Phase 4A matched development experiments. No BDF or network reads."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from phase4a_models import (AdditiveRidge,GSRFallback,development_rows,matrix,nested_alpha,
                           without_targets,PRIMARY_ALPHA,ALPHAS,VERSION)
from crossfit import ROOT,panel_rows
from baselines import TrainingOnlyBaseline,columns_for

OUT=ROOT/'reports/phase4a'
PRIMARY={
    'A_mean':{},'B_stimulus':{'stimulus':True},
    'C_eeg':{'modalities':('eeg',)},'D_resp':{'modalities':('resp',)},
    'E_eeg_resp':{'modalities':('eeg','resp')},
    'F_stimulus_eeg':{'stimulus':True,'modalities':('eeg',)},
    'G_stimulus_resp':{'stimulus':True,'modalities':('resp',)},
    'H_stimulus_eeg_resp':{'stimulus':True,'modalities':('eeg','resp')},
    'original71':{'modalities':('eeg',),'family':'original'},
    'original71_resp':{'modalities':('eeg','resp'),'family':'original'},
}


def save_json(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False)+'\n')


def rowhash(frame):
    return hashlib.sha256('\n'.join(sorted(frame.trial_uid)).encode()).hexdigest()


def summarize(predictions):
    rows=[]
    for (experiment,panel),group in predictions.groupby(['experiment','panel'],sort=False):
        baseline=group[group.recipe.eq('B_stimulus')].set_index('trial_uid')
        mean=group[group.recipe.eq('A_mean')].set_index('trial_uid')
        for recipe,data in group.groupby('recipe',sort=False):
            data=data.set_index('trial_uid')
            if set(data.index)!=set(baseline.index) or not data.index.is_unique:
                raise ValueError('unmatched_rows')
            delta=data.absolute_error-baseline.absolute_error.reindex(data.index)
            dm=data.absolute_error-mean.absolute_error.reindex(data.index)
            fold_delta=delta.groupby(data.participant_id).mean()
            rows.append({'experiment':experiment,'panel':panel,'recipe':recipe,'n':len(data),'IDs':data.participant_id.nunique(),
                'mae':data.absolute_error.mean(),'macro_mae':data.groupby('participant_id').absolute_error.mean().mean(),
                'delta_stimulus':delta.mean(),'macro_delta_stimulus':fold_delta.mean(),
                'delta_mean':dm.mean(),'macro_delta_mean':dm.groupby(data.participant_id).mean().mean(),
                'folds_better_stimulus':int(fold_delta.lt(-1e-10).sum()),'fold_delta_min':fold_delta.min(),'fold_delta_max':fold_delta.max(),
                'outside_1_9':int((~data.prediction.between(1,9)).sum()),'prediction_min':data.prediction.min(),'prediction_max':data.prediction.max()})
    return pd.DataFrame(rows)


def audit(panel):
    distributions=[];folds=[];offsets=[]
    for family in ('original','regional','differences','asymmetry','aggregates','compact'):
        values=matrix(panel,family,('eeg',))
        for name in values:
            x=values[name].dropna()
            distributions.append({'family':family,'feature':name,'n':len(x),'missing':int(values[name].isna().sum()),
                **{str(q):float(x.quantile(q)) for q in (0,.01,.25,.5,.75,.99,1)}})
        means=values.groupby(panel.participant_id).mean()
        for pid in means.index:
            offsets.append({'family':family,'participant_id':pid,'mean_absolute_offset_in_pooled_sd':float(((means.loc[pid]-values.mean()).abs()/values.std().replace(0,np.nan)).mean())})
        for pid in sorted(panel.participant_id.unique()):
            train=values.loc[panel.participant_id.ne(pid)];held=values.loc[panel.participant_id.eq(pid)]
            imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(train)
            scaler=StandardScaler().fit(imputer.transform(train))
            fit=scaler.transform(imputer.transform(train));test=scaler.transform(imputer.transform(held))
            singular=np.linalg.svd(fit,compute_uv=False);tol=max(fit.shape)*np.finfo(float).eps*singular[0]
            rank=int((singular>tol).sum());nonzero=singular[singular>tol]
            corr=pd.DataFrame(fit).corr().to_numpy();upper=np.triu(np.ones(corr.shape,dtype=bool),1)
            smax=float(singular[0]**2);smin=float(singular[-1]**2) if rank==fit.shape[1] else 0.
            folds.append({'family':family,'heldout_training_ID':pid,'training_groups':panel.loc[panel.participant_id.ne(pid),'participant_id'].nunique(),
                'training_rows':len(train),'features':fit.shape[1],'rank':rank,'rank_deficient':rank<fit.shape[1],
                'nonzero_singular_condition':float(nonzero[0]/nonzero[-1]),
                'regularized_condition_alpha1':(smax+1)/(smin+1),'regularized_condition_alpha100':(smax+100)/(smin+100),
                'pairs_abs_correlation_gt095':int((np.abs(corr[upper])>.95).sum()),
                'heldout_max_abs_z':float(np.max(np.abs(test))),
                'heldout_fraction_abs_z_gt5':float(np.mean(np.abs(test)>5)),
                'heldout_fraction_abs_z_gt10':float(np.mean(np.abs(test)>10))})
    pd.DataFrame(distributions).to_csv(OUT/'feature_distributions_internal.csv',index=False)
    pd.DataFrame(offsets).to_csv(OUT/'subject_offsets_internal.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'conditioning_internal.csv',index=False)
    # Inspect powers directly on training rows only. No new signal extraction.
    power=panel[[c for c in panel if c.startswith('eeg__') and '__power_' in c]]
    power.describe(percentiles=[.01,.5,.99]).T.to_csv(OUT/'power_distributions_internal.csv')
    z=matrix(panel,'compact',('eeg',))
    bycohort=z.groupby(panel.cohort).mean();bycohort.to_csv(OUT/'cohort_feature_means_internal.csv')
    protocols={p:json.loads((ROOT/'data'/p).read_text())['dataset_export']['protocol'] for p in panel.source_metadata.unique()}
    support=panel[['cohort','participant_id','source_metadata','available_gsr']].copy()
    support['protocol']=support.source_metadata.map(protocols)
    support.groupby(['cohort','protocol','available_gsr']).agg(rows=('participant_id','size'),IDs=('participant_id','nunique')).reset_index().to_csv(OUT/'coverage_by_cohort_protocol.csv',index=False)
    return folds


def run():
    scope_path=Path(os.environ['HABS_DEVELOPMENT_SCOPE'])
    FROZEN_IDS=tuple(json.loads(scope_path.read_text())['training_ids'])
    os.umask(0o077);OUT.mkdir(exist_ok=True)
    train=development_rows(pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv'),FROZEN_IDS)
    predictions=[];folds=[];tuning=[];panels={}
    def record(experiment,panel,recipe,fit,score,model,alpha):
        assert set(fit.participant_id).isdisjoint(score.participant_id)
        pred=np.asarray(model.predict(without_targets(score)),dtype=float)
        assert np.isfinite(pred).all()
        for row,p in zip(score.itertuples(),pred,strict=True):
            predictions.append({'experiment':experiment,'panel':panel,'recipe':recipe,'alpha':alpha,
                'trial_uid':row.trial_uid,'participant_id':row.participant_id,'cohort':row.cohort,
                'observed':row.target_arousal,'prediction':p,'absolute_error':abs(p-row.target_arousal)})
    for panel in ('eeg_resp_matched','complete_fusion_matched'):
        frame=panel_rows(train,panel)
        panels[panel]={'rows':len(frame),'IDs':sorted(frame.participant_id.unique()),'cohort_rows':frame.groupby('cohort').size().to_dict(),'row_uid_sha256':rowhash(frame)}
        specs=dict(PRIMARY)
        if panel=='complete_fusion_matched':
            specs['I_stimulus_full']={'stimulus':True,'modalities':('eeg','resp','gsr')}
        for key in ('C_eeg','D_resp','E_eeg_resp','F_stimulus_eeg','G_stimulus_resp','H_stimulus_eeg_resp','I_stimulus_full'):
            if key in specs:specs['J_'+key+'_restnorm']={**specs[key],'normalized':True}
        for pid in FROZEN_IDS:
            fit=frame.loc[frame.participant_id.ne(pid)];score=frame.loc[frame.participant_id.eq(pid)]
            folds.append({'panel':panel,'heldout_training_ID':pid,'fit_IDs':sorted(fit.participant_id.unique()),'fit_rows':len(fit),'score_rows':len(score),
                'fit_row_sha256':rowhash(fit),'score_row_sha256':rowhash(score),'status':'executed' if len(score) else 'no_eligible_holdout_rows'})
            if score.empty:continue
            for recipe,spec in specs.items():
                model=AdditiveRidge(**spec,alpha=PRIMARY_ALPHA).fit(fit)
                record('primary_alpha100',panel,recipe,fit,score,model,PRIMARY_ALPHA)
            for recipe,legacy in [('legacy_video_theme','stimulus_theme'),('legacy71_alpha1','eeg'),('legacy71_resp_alpha1','eeg_resp')]:
                record('primary_alpha100',panel,recipe,fit,score,TrainingOnlyBaseline(legacy,alpha=1).fit(fit),1)
            # Sensitivity: no family is promoted after observing these results.
            for alpha in ALPHAS:
                experiment='sensitivity_'+str(alpha)
                for recipe,spec in [('A_mean',{}),('B_stimulus',{'stimulus':True})]+[(f'eeg_{f}',{'family':f,'modalities':('eeg',)}) for f in ('original','regional','differences','asymmetry','aggregates','compact')]+[('H_stimulus_eeg_resp',PRIMARY['H_stimulus_eeg_resp'])]:
                    record(experiment,panel,recipe,fit,score,AdditiveRidge(**spec,alpha=alpha).fit(fit),alpha)
            for recipe in ('A_mean','B_stimulus','C_eeg','D_resp','E_eeg_resp','F_stimulus_eeg','G_stimulus_resp','H_stimulus_eeg_resp'):
                if recipe=='A_mean':alpha=PRIMARY_ALPHA;inner=[]
                else:alpha,inner=nested_alpha(fit,PRIMARY[recipe])
                tuning.append({'panel':panel,'outer_heldout_training_ID':pid,'recipe':recipe,'chosen_alpha':alpha,'inner_fit_IDs':sorted(fit.participant_id.unique()),'grid':inner})
                record('nested_alpha',panel,recipe,fit,score,AdditiveRidge(**PRIMARY[recipe],alpha=alpha).fit(fit),alpha)
            if panel=='eeg_resp_matched':
                for recipe,spec in [('A_mean',{}),('B_stimulus',{'stimulus':True}),('E_eeg_resp',PRIMARY['E_eeg_resp']),('H_stimulus_eeg_resp',PRIMARY['H_stimulus_eeg_resp'])]:
                    record('fallback',panel,recipe,fit,score,AdditiveRidge(**spec).fit(fit),PRIMARY_ALPHA)
                record('fallback',panel,'fallback_stimulus_full',fit,score,GSRFallback().fit(fit),PRIMARY_ALPHA)
                record('fallback',panel,'fallback_physiology',fit,score,GSRFallback(stimulus=False).fit(fit),PRIMARY_ALPHA)
                record('fallback',panel,'routed_without_gsr_values',fit,score,GSRFallback(use_gsr=False).fit(fit),PRIMARY_ALPHA)
                class MaskMean:
                    def predict(self, rows):
                        means=fit.groupby('available_gsr').target_arousal.mean()
                        return rows.available_gsr.map(means).fillna(fit.target_arousal.mean()).to_numpy()
                record('fallback',panel,'availability_only_mean',fit,score,MaskMean(),PRIMARY_ALPHA)
    pred=pd.DataFrame(predictions)
    assert set(pred.participant_id)==set(FROZEN_IDS)
    pred.to_csv(OUT/'predictions_internal.csv',index=False)
    metrics=summarize(pred);metrics.to_csv(OUT/'metrics.csv',index=False)
    pred.groupby(['experiment','panel','recipe','participant_id']).agg(n=('trial_uid','size'),mae=('absolute_error','mean')).reset_index().to_csv(OUT/'per_participant_internal.csv',index=False)
    diagnostics=audit(panel_rows(train,'eeg_resp_matched'))
    save_json('scope_internal.json',{'version':VERSION,'primary_alpha':PRIMARY_ALPHA,'alpha_grid':ALPHAS,'frozen_training_IDs':FROZEN_IDS,
        'training_annotation_rows':len(train),'panels':panels,'folds':folds,'inner_tuning':tuning,
        'reserved_fit_or_score':False,'target':'arousal','valence_scored':False,
        'software':{p:importlib.metadata.version(p) for p in ('numpy','pandas','scipy','scikit-learn','pyedflib')},
        'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('phase4a*.py')}})
    for p in OUT.iterdir():
        if p.is_file():p.chmod(0o600)
    print(metrics.loc[metrics.experiment.isin(['primary_alpha100','fallback','nested_alpha']),['experiment','panel','recipe','n','IDs','mae','macro_mae','delta_stimulus','delta_mean','folds_better_stimulus','outside_1_9']].to_string(index=False))


if __name__=='__main__':run()
