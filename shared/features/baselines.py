"""Training-only baseline recipes. This module performs no evaluation on import.

Fit accepts only rows explicitly assigned to training in a frozen split scheme.
Predict exists for later approved evaluation, but the pilot does not call it on
real held-out targets. No annotation-derived covariate enters physiology models.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signals import ELECTRODES,BANDS

BASELINE_API_VERSION='phase35-v1'

RECIPES={'global_mean':[],'stimulus_theme':[], 'eeg':['eeg'],'gsr':['gsr'],'resp':['resp'],
         'eeg_gsr':['eeg','gsr'],'fusion':['eeg','gsr','resp'],
         'fusion_restnorm':['eeg','gsr','resp'],'eeg_resp':['eeg','resp'],
         'eeg_resp_restnorm':['eeg','resp']}


def columns_for(modalities, normalized=False):
    names=[]
    for modality in modalities:
        if modality=='eeg':
            names.extend(f'eeg__{electrode}__logpower_{band}' for electrode in ELECTRODES for band in BANDS)
            names.append('eeg__frontal_alpha_asymmetry')
        elif modality=='gsr':
            names.extend('gsr__'+name for name in ['tonic_median','tonic_iqr','trend_uS_s'])
        elif modality=='resp':
            names.extend('resp__'+name for name in ['std','iqr','robust_amplitude','trend_AU_s'])
        else:raise ValueError('unrecognized_modality')
    return ['norm__'+name for name in names] if normalized else names


def training_rows(table,recipe,scheme='participant',target='arousal'):
    if recipe not in RECIPES:raise ValueError('unknown_recipe')
    if scheme not in ['participant','video','joint']:raise ValueError('unknown_split_scheme')
    if target not in ['arousal','valence']:raise ValueError('unknown_regression_target')
    # Caller must supply the training partition explicitly, not a full dataset.
    if not table['split_'+scheme].eq('train').all():raise ValueError('nontraining_rows_supplied')
    target_column='target_'+target
    valid=table['eligible_'+target].eq(True)&table[target_column].notna()
    for modality in RECIPES[recipe]:
        valid &= table['available_'+modality].eq(True)
        if recipe.endswith('restnorm'):
            valid &= table['rest_available_'+modality].eq(True)&table.rest_baseline_prevideo.eq(True)
    selected=table.loc[valid]
    if selected.empty:raise ValueError('no_eligible_training_rows_for_recipe')
    names=columns_for(RECIPES[recipe],recipe.endswith('restnorm'))
    if names:
        matrix=selected.reindex(columns=names)
        if not matrix.notna().any(axis=None):raise ValueError('no_numeric_training_features')
        if np.isinf(matrix.to_numpy(dtype=float)).any():raise ValueError('infinite_training_features')
        for modality in RECIPES[recipe]:
            observed=selected.reindex(columns=columns_for([modality],recipe.endswith('restnorm'))).notna().any(axis=1)
            if not observed.all():raise ValueError('requested_modality_has_no_numeric_features')
    return selected,names


class TrainingOnlyBaseline:
    def __init__(self,recipe,alpha=1.,target='arousal'):
        if recipe not in RECIPES:raise ValueError('unknown_recipe')
        if target not in ['arousal','valence']:raise ValueError('unknown_regression_target')
        self.recipe=recipe;self.alpha=alpha;self.target=target

    def fit(self,training_table,scheme='participant'):
        selected,self.names=training_rows(training_table,self.recipe,scheme,self.target)
        target_column='target_'+self.target
        self.training_trial_ids=set(selected.trial_uid)
        self.mean=float(selected[target_column].mean())
        self.video_means=selected.groupby('video')[target_column].mean().to_dict()
        self.theme_means=selected.groupby('theme')[target_column].mean().to_dict()
        if self.names:
            self.pipeline=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=self.alpha))
            self.pipeline.fit(selected.reindex(columns=self.names),selected[target_column])
        self.fitted=True
        return self

    def predict(self,table):
        if not getattr(self,'fitted',False):raise ValueError('baseline_not_fitted')
        if self.recipe=='global_mean':return np.full(len(table),self.mean)
        if self.recipe=='stimulus_theme':
            # Unseen video -> training-only theme -> training global mean.
            return table.video.map(self.video_means).fillna(table.theme.map(self.theme_means)).fillna(self.mean).to_numpy()
        return self.pipeline.predict(table.reindex(columns=self.names))


def readiness(table):
    rows=[]
    for scheme in ['participant','video','joint']:
        train=table[table['split_'+scheme].eq('train')]
        for recipe in RECIPES:
            try:
                selected,names=training_rows(train,recipe,scheme)
                row={'scheme':scheme,'recipe':recipe,'training_rows':len(selected),'numeric_columns':len(names),'status':'constructible_not_fitted'}
            except ValueError as error:
                row={'scheme':scheme,'recipe':recipe,'training_rows':0,'numeric_columns':0,'status':str(error)}
            rows.append(row)
    return pd.DataFrame(rows)
