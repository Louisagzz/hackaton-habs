"""Isolated HABS contract. Supply private run_config.json inside out_dir for real runs.

No config: target-blind public sample sanity. Configured modes: bounded extraction
or fitting a reviewed prepared table. Never performs reserved evaluation.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from phase4a_models import AdditiveRidge,GSRFallback,matrix,development_rows
from phase4a_adapter import sample_sanity,parameters,safe_input
from expansion import extract_batch,private_json
from remote_inventory import REVISION


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_file(path,expected):
    path=Path(path)
    if not expected or digest(path)!=expected:raise ValueError('unreviewed_input_digest')
    return path


def model_parameters(model):
    return {**parameters(model),'target':model.target,'schema':'habs-ridge-v1'}


def predict_parameters(model,frame):
    """Portable JSON inference, also checked against sklearn on synthetic rows."""
    if model['schema']!='habs-ridge-v1':raise ValueError('unknown_model_schema')
    blocks=[]
    if model['feature_names']:
        x=matrix(frame,model['family'],model['modalities'],model['normalized']).reindex(columns=model['feature_names']).to_numpy(float)
        medians=np.asarray(model['imputer_medians']);x=np.where(np.isnan(x),medians,x)
        blocks.append((x-np.asarray(model['scaler_mean']))/np.asarray(model['scaler_scale']))
    if model['stimulus']:
        values=frame[['video','theme']].fillna('__missing__').astype(str)
        for name,categories in zip(('video','theme'),model['categories'],strict=True):
            blocks.append(values[name].to_numpy()[:,None]==np.asarray(categories)[None,:])
    result=np.column_stack(blocks)@np.asarray(model['coefficient'])+model['intercept']
    if not np.isfinite(result).all():raise ValueError('nonfinite_predictions')
    return result



def predict_artifact(artifact,frame):
    """Inference-only routing; caller must supply quality-eligible core rows."""
    if artifact['schema']!='habs-development-model-v1':raise ValueError('unknown_artifact_schema')
    if not (frame.available_eeg.eq(True)&frame.available_resp.eq(True)).all():
        raise ValueError('unavailable_core_modality')
    prediction=predict_parameters(artifact['core'],frame)
    mask=frame.available_gsr.eq(True).to_numpy()
    if artifact['gsr_expert'] is not None and mask.any():
        prediction[mask]=predict_parameters(artifact['gsr_expert'],frame.loc[mask])
    return prediction


def train_prepared(path,out,scope,target='arousal'):
    if target not in ('arousal','valence'):raise ValueError('invalid_target')
    raw=pd.read_csv(path,na_values=['TESTSUBJECT'])
    # The supplied private scope is the current approved development scope, not all split=train IDs.
    train=raw.loc[raw.participant_id.isin(scope['training_ids'])].copy()
    train=development_rows(train,scope['training_ids'])
    if not train.dataset_revision.eq(REVISION).all():raise ValueError('unexpected_revision')
    valid=train['eligible_'+target].eq(True)&pd.to_numeric(train['target_'+target],errors='coerce').between(1,9)
    valid &= train.available_eeg.eq(True)&train.available_resp.eq(True)
    train=train.loc[valid]
    if train.participant_id.nunique()<2:raise ValueError('insufficient_training_groups')
    expert=GSRFallback(target=target,allowed_ids=scope['training_ids']).fit(train)
    stimulus=AdditiveRidge(stimulus=True,target=target,allowed_ids=scope['training_ids']).fit(train)
    artifact={'schema':'habs-development-model-v1','revision':REVISION,'target':target,'feature_sha256':digest(path),
              'training_rows':len(train),'training_IDs':train.participant_id.nunique(),'global_mean':float(pd.to_numeric(train['target_'+target],errors='raise').mean()),
              'stimulus':model_parameters(stimulus),'core':model_parameters(expert.core),
              'gsr_expert':model_parameters(expert.full) if expert.full else None,
              'reserved_scored':False,'competition_labels_used':False,'final_scientific_model':False}
    private_json(out/'model_internal.json',artifact)
    return artifact


def process(data_dir: Path,out_dir: Path) -> None:
    os.umask(0o077);data_dir=Path(data_dir).resolve();out_dir=Path(out_dir).resolve()
    if out_dir==data_dir or out_dir.is_relative_to(data_dir):raise ValueError('output_inside_read_only_input')
    out_dir.mkdir(parents=True,exist_ok=True);out_dir.chmod(0o700)
    config_path=out_dir/'run_config.json'
    if not config_path.is_file():
        sample_sanity(data_dir,out_dir)
        mode='sample_rest_only';config_hash=None
    else:
        config=json.loads(config_path.read_text());config_hash=digest(config_path)
        if config['revision']!=REVISION:raise ValueError('unexpected_revision')
        scope_path=verify_file(config['scope_path'],config['scope_sha256']);scope=json.loads(scope_path.read_text())
        if scope['revision']!=REVISION or len(scope['training_ids'])!=5 or len(set(scope['training_ids']))!=5:
            raise ValueError('scope_requires_current_five_frozen_training_IDs')
        mode=config['mode']
        if mode=='prepared':
            path=safe_input(data_dir,config['feature_path']);verify_file(path,config['feature_sha256'])
            train_prepared(path,out_dir,scope,config.get('target','arousal'))
        elif mode=='extract':
            manifest=verify_file(config['manifest_path'],config['manifest_sha256'])
            split_dir=Path(config['split_dir'])
            for scheme in ('participant','video','joint'):verify_file(split_dir/(scheme+'.csv'),config['split_sha256'][scheme])
            extract_batch(manifest,data_dir,out_dir/'features',split_dir,scope['training_ids'],
                existing=config.get('existing_table'),offset=config.get('session_offset',0),max_sessions=config.get('max_sessions',2),max_trials=config.get('max_trials_per_session',120))
            if config.get('fit_after_extract',False):train_prepared(out_dir/'features/trial_features_internal.csv',out_dir,scope,config.get('target','arousal'))
        else:raise ValueError('unknown_mode')
    private_json(out_dir/'run_metadata.json',{'mode':mode,'config_sha256':config_hash,'revision':REVISION,
        'trial_window_s':[1,9],'rest_window_s':[5,25],'reserved_evaluated':False,'network_downloads':False,
        'software':{p:importlib.metadata.version(p) for p in ('numpy','pandas','scipy','scikit-learn','pyedflib')},
        'source_sha256':{p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('phase4a_models.py'),Path(__file__).parents[1]/'shared/features/expansion.py',Path(__file__).parents[1]/'shared/features/signals.py']}})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();process(args.data,args.out)
