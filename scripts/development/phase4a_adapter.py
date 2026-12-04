"""Proposed two-argument interface; isolated from shared process.py.

Supports a pinned prepared feature bundle or the repository's P001 rest-only
sample. The sample has no emotion-video BDF or targets; it cannot train/evaluate
an emotion model. Raw trial extraction at /data is a documented integration step.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib

from phase4a_models import (AdditiveRidge,GSRFallback,development_rows,
                           PRIMARY_ALPHA,VERSION)
from pilot import audit_header,extract_window,REST_WINDOW,WINDOW

REVISION='3fea05994e17494a4da6b1d50ad7b7e8d4cdb096'
FEATURE_SHA256='3416aae81a1866ba95229ecedd2e38480cd24979913c5a5f8f52d01fd5be0c8a'
SAMPLE_METADATA='PREPROCESSED/P001/P001_day-1_metadata.json'


def write_json(path,data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
    path.chmod(0o600)


def safe_input(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('input_path_escape')
    return path


def parameters(model):
    """Portable inspection artifact; inference loader is a later integration step."""
    result={'family':model.family,'modalities':model.modalities,'stimulus':model.stimulus,
            'normalized':model.normalized,'alpha':model.alpha,'feature_names':model.names,
            'coefficient':model.regressor.coef_.tolist(),'intercept':float(model.regressor.intercept_)}
    if model.names:
        result.update(imputer_medians=model.numeric[0].statistics_.tolist(),
                      scaler_mean=model.numeric[1].mean_.tolist(),scaler_scale=model.numeric[1].scale_.tolist())
    if model.stimulus:result['categories']=[c.tolist() for c in model.encoder.categories_]
    return result


def fit_prepared(feature_path,out_dir):
    """No reserved evaluation; all transformations learned on the frozen five IDs."""
    if hashlib.sha256(feature_path.read_bytes()).hexdigest()!=FEATURE_SHA256:
        raise ValueError('unreviewed_feature_bundle_hash')
    raw=pd.read_csv(feature_path,na_values=['TESTSUBJECT'])
    # The exact reviewed bundle hash above freezes these split identities.
    table=development_rows(raw,raw.loc[raw.split_participant.eq('train'),'participant_id'].unique())
    if not table.dataset_revision.eq(REVISION).all():raise ValueError('dataset_revision_mismatch')
    valid=table.eligible_arousal.eq(True)&table.available_eeg.eq(True)&table.available_resp.eq(True)
    table=table.loc[valid].copy()
    # Targets exist and are valid by development_rows / AdditiveRidge.fit checks.
    expert=GSRFallback().fit(table)
    baseline=AdditiveRidge(stimulus=True).fit(table)
    artifact={'status':'development_fit_only_not_final_scientific_model','version':VERSION,'revision':REVISION,
              'feature_sha256':FEATURE_SHA256,'primary_window_s':WINDOW,'rest_window_s':REST_WINDOW,
              'training_rows':len(table),'training_ID_count':table.participant_id.nunique(),
              'reserved_scored':False,'competition_heldout_used':False,
              'global_mean':float(table.target_arousal.mean()),'stimulus':parameters(baseline),
              'core':parameters(expert.core),'gsr_expert':parameters(expert.full) if expert.full else None}
    write_json(out_dir/'development_model_internal.json',artifact)
    return artifact


def sample_sanity(data_dir,out_dir):
    path=safe_input(data_dir,SAMPLE_METADATA)
    if not path.exists():raise ValueError('no_pinned_feature_bundle_or_named_local_sample')
    meta=json.loads(path.read_text());export=meta['dataset_export']
    if export['participant_id']!='P001' or export['source']!='PREPROCESSED':raise ValueError('unexpected_sample')
    segment=export['segments']['resting-state']
    root=path.parent.relative_to(data_dir.resolve())
    bdf=safe_input(data_dir,root/segment['file']);mapping=safe_input(data_dir,root/segment['record_map'])
    record_map=json.loads(mapping.read_text())
    diagnostics=[]
    with pyedflib.EdfReader(str(bdf)) as reader:
        headers,channels=audit_header(reader,bdf,record_map,segment,{})
        features,available,reasons,eeg_count=extract_window(reader,channels,*REST_WINDOW,diagnostics,{'context':'sample_rest_sanity_only'})
    # No recording-wide frame, no ECG/eye reads, no labels and no regression.
    result={'status':'sample_rest_sanity_only_no_emotion_record_or_targets','version':VERSION,
            'window_s':REST_WINDOW,'eeg_channels':eeg_count,'modality_available':available,
            'feature_count':len(features),'quality_reasons':reasons,'model_fitted':False,
            'source_sha256':{str(p.relative_to(data_dir)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,mapping)}}
    write_json(out_dir/'sample_sanity.json',result)
    return result


def process(data_dir: Path,out_dir: Path) -> None:
    """Read only data_dir; all outputs go to a distinct out_dir. No network/GPU."""
    os.umask(0o077)
    data_dir=Path(data_dir).resolve();out_dir=Path(out_dir).resolve()
    if out_dir==data_dir or out_dir.is_relative_to(data_dir):raise ValueError('out_dir_must_be_outside_read_only_data')
    out_dir.mkdir(parents=True,exist_ok=True);out_dir.chmod(0o700)
    features=safe_input(data_dir,'phase4a/trial_features_internal.csv')
    if features.is_file():fit_prepared(features,out_dir)
    else:sample_sanity(data_dir,out_dir)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();process(args.data,args.out)
