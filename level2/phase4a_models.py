"""Prespecified Phase 4A models. Explicit covariates; no filesystem/network access."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shared'/'features'))
from baselines import columns_for
from signals import BANDS, ELECTRODES

VERSION = 'phase4a-v1'
ALPHAS = (0.1, 1., 10., 100., 1000.)
PRIMARY_ALPHA = 100.
FRONTAL = ('Fp1','Fp2','F3','F4','F7','F8','Fz')
POSTERIOR = ('P3','P4','Pz','O1','O2')


def development_rows(table, allowed_ids):
    """Discard reserved rows before accessing targets/features; verify frozen scope."""
    train = table.loc[table.split_participant.eq('train')].copy()
    if set(train.participant_id) != set(allowed_ids):
        raise ValueError('frozen_training_IDs_changed')
    if not train.trial_uid.is_unique:
        raise ValueError('duplicate_trial_uid')
    return train


def assert_training(frame, allowed_ids=None, target='arousal'):
    if frame.empty or not frame.split_participant.eq('train').all():
        raise ValueError('nontraining_or_empty_rows')
    if allowed_ids is not None and not set(frame.participant_id) <= set(allowed_ids):
        raise ValueError('outside_frozen_training_IDs')
    y = pd.to_numeric(frame['target_'+target], errors='coerce')
    if not y.between(1,9).all():
        raise ValueError('invalid_training_targets')


def matrix(frame, family='compact', modalities=('eeg',), normalized=False):
    """Target-blind row-local logpower summaries; imputation is fitted later.

    Means of log powers are logs of geometric means, not log arithmetic powers.
    Regional means require half the selected region's channels, rounded up.
    """
    prefix = 'norm__' if normalized else ''
    out = pd.DataFrame(index=frame.index)
    if 'eeg' in modalities:
        regions = {}
        for region, electrodes in [('front',FRONTAL),('post',POSTERIOR),('global',ELECTRODES)]:
            for band in BANDS:
                cols = [prefix+f'eeg__{c}__logpower_{band}' for c in electrodes]
                values = frame.reindex(columns=cols).astype(float)
                regions[region+'_'+band] = values.mean(axis=1).where(values.notna().sum(axis=1) >= (len(cols)+1)//2)
        if family == 'original':
            out = frame.reindex(columns=columns_for(['eeg'],normalized)).astype(float).copy()
        elif family == 'regional':
            out = pd.DataFrame({k:v for k,v in regions.items() if not k.startswith('global')},index=frame.index)
        elif family == 'differences':
            out = pd.DataFrame({f'front_minus_post_{b}':regions['front_'+b]-regions['post_'+b] for b in BANDS},index=frame.index)
        elif family == 'asymmetry':
            out['alpha_asymmetry'] = frame.reindex(columns=[prefix+'eeg__frontal_alpha_asymmetry']).iloc[:,0]
        elif family in ('aggregates','compact'):
            out = pd.DataFrame({k:v for k,v in regions.items() if k.startswith('global')},index=frame.index)
            if family == 'compact':
                for b in ('alpha','beta'):
                    out['front_minus_post_'+b] = regions['front_'+b]-regions['post_'+b]
                out['alpha_asymmetry'] = frame.reindex(columns=[prefix+'eeg__frontal_alpha_asymmetry']).iloc[:,0]
        else:
            raise ValueError('unknown_eeg_family')
    for modality in ('resp','gsr'):
        if modality in modalities:
            cols = columns_for([modality],normalized)
            out = pd.concat([out,frame.reindex(columns=cols).astype(float)],axis=1)
    if np.isinf(out.to_numpy(dtype=float)).any():
        raise ValueError('infinite_features')
    return out


class AdditiveRidge:
    """Joint ridge on fold-learned video/theme dummies and scaled physiology.

    Categories are not standardized. Unseen categories have zero coefficients;
    the fitted intercept and any seen theme remain. No target encodings.
    """
    def __init__(self, modalities=(), stimulus=False, family='compact', normalized=False, alpha=PRIMARY_ALPHA, target='arousal', allowed_ids=None):
        self.modalities=tuple(modalities);self.stimulus=stimulus
        self.family=family;self.normalized=normalized;self.alpha=alpha
        self.target=target;self.allowed_ids=allowed_ids

    def fit(self, frame):
        assert_training(frame,self.allowed_ids,self.target)
        self.fit_ids=set(frame.participant_id);self.fit_trials=set(frame.trial_uid)
        self.numeric=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler())
        numeric=matrix(frame,self.family,self.modalities,self.normalized)
        for modality in self.modalities:
            if not matrix(frame,self.family,(modality,),self.normalized).notna().any(axis=1).all():
                raise ValueError('requested_modality_has_no_numeric_features')
        self.names=list(numeric)
        if self.names and not numeric.notna().any(axis=None):
            raise ValueError('no_numeric_features')
        blocks=[]
        if self.names:blocks.append(self.numeric.fit_transform(numeric))
        if self.stimulus:
            self.encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            blocks.append(self.encoder.fit_transform(frame[['video','theme']].fillna('__missing__').astype(str)))
        y=pd.to_numeric(frame['target_'+self.target],errors='raise')
        self.mean=float(y.mean())
        self.dimension=sum(b.shape[1] for b in blocks)
        if blocks:
            self.regressor=Ridge(alpha=self.alpha,solver='svd').fit(np.column_stack(blocks),y)
        return self

    def predict(self, frame):
        blocks=[]
        if self.names:blocks.append(self.numeric.transform(matrix(frame,self.family,self.modalities,self.normalized)))
        if self.stimulus:blocks.append(self.encoder.transform(frame[['video','theme']].fillna('__missing__').astype(str)))
        return self.regressor.predict(np.column_stack(blocks)) if blocks else np.full(len(frame),self.mean)


class GSRFallback:
    """Fold-trained available-modality experts. No GSR imputation for absent rows."""
    def __init__(self, stimulus=True, alpha=PRIMARY_ALPHA, use_gsr=True, target='arousal', allowed_ids=None):
        self.stimulus=stimulus;self.alpha=alpha;self.use_gsr=use_gsr
        self.target=target;self.allowed_ids=allowed_ids

    def fit(self, frame):
        assert_training(frame,self.allowed_ids,self.target)
        self.core=AdditiveRidge(('eeg','resp'),self.stimulus,alpha=self.alpha,target=self.target,allowed_ids=self.allowed_ids).fit(frame)
        valid=frame.loc[frame.available_gsr.eq(True)]
        self.full=None
        # A single participant cannot support an expert's development diagnostics.
        if valid.participant_id.nunique() >= 2:
            modalities=('eeg','resp','gsr') if self.use_gsr else ('eeg','resp')
            self.full=AdditiveRidge(modalities,self.stimulus,alpha=self.alpha,target=self.target,allowed_ids=self.allowed_ids).fit(valid)
        return self

    def predict(self, frame):
        result=self.core.predict(frame)
        mask=frame.available_gsr.eq(True).to_numpy()
        if self.full is not None and mask.any():result[mask]=self.full.predict(frame.loc[mask])
        return result


def without_targets(frame):
    return frame.drop(columns=[c for c in frame if c.startswith('target_')])


def nested_alpha(frame, spec):
    """Inner LOPO with participant-macro MAE; ties choose stronger penalty."""
    assert_training(frame,spec.get('allowed_ids'),spec.get('target','arousal'))
    records=[]
    for alpha in ALPHAS:
        errors=[]
        for pid in sorted(frame.participant_id.unique()):
            fit=frame.loc[frame.participant_id.ne(pid)];score=frame.loc[frame.participant_id.eq(pid)]
            if fit.participant_id.nunique()<2:raise ValueError('insufficient_inner_groups')
            model=AdditiveRidge(**spec,alpha=alpha).fit(fit)
            errors.append(float(np.mean(np.abs(model.predict(without_targets(score))-pd.to_numeric(score['target_'+spec.get('target','arousal')],errors='raise')))))
        records.append({'alpha':alpha,'inner_macro_mae':float(np.mean(errors)),'inner_groups':len(errors)})
    chosen=min(records,key=lambda r:(r['inner_macro_mae'],-r['alpha']))['alpha']
    return chosen,records
