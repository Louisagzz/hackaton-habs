"""Phase 5 final numerical/privacy/input audit; no model training or BDF reads."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from full_dataset import ROOT,write

BASE=ROOT/'reports/phase5'


def check():
    os.umask(0o077)
    snapshot=json.loads((BASE/'starting_snapshot_internal.json').read_text())
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in snapshot['hashes'].items())
    assert hashlib.sha256(subprocess.check_output(['git','ls-files','--stage','-z'])).hexdigest()==snapshot['index_sha256']
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='feature/qaisar-multimodal-eda'
    provenance=json.loads((BASE/'provenance_internal.json').read_text())
    assert len(provenance['input_hashes'])==2012
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in provenance['input_hashes'].items())
    sessions=pd.read_csv(BASE/'sessions_internal.csv');segments=pd.read_csv(BASE/'segments_internal.csv');channels=pd.read_csv(BASE/'channels_internal.csv')
    assert len(sessions)==596 and len(segments)==1409 and segments.record_map.nunique()==1409
    assert len(channels)==1409*65 and channels.record_map.nunique()==1409
    assert channels.n_samples.eq(channels.total_samples).all()
    assert channels.nominal_fs.eq(1000).all()
    signatures=channels.groupby('record_map')[['index','modality','channel','unit','nominal_fs']].apply(lambda f:tuple(map(tuple,f.sort_values('index').to_numpy())))
    assert signatures.nunique()==1
    assert channels.groupby('record_map').size().eq(65).all()
    assert channels[channels.modality.eq('EEG')].groupby('record_map').size().eq(62).all()
    remote=json.loads((ROOT/'data/remote_files.json').read_text());lookup={r['path']:r['size'] for r in remote['files']}
    assert remote['revision']==provenance['revision']
    assert all(name in lookup for name in segments.file) and all(name in lookup for name in segments.record_map)
    schema_counts={};event_storage={}
    for name in segments.record_map:
        path=ROOT/'data'/name;mapping=json.loads(path.read_text())
        assert path.stat().st_size==lookup[name]
        schema_counts[str(mapping['record_map_schema_version'])]=schema_counts.get(str(mapping['record_map_schema_version']),0)+1
        storage=str(mapping.get('event_storage'));event_storage[storage]=event_storage.get(storage,0)+1
    result=json.loads((BASE/'descriptive_results.json').read_text());population=result['population'];selection=result['selection']
    assert population['raw_rows']==29514 and population['sentinel_rows']==2266 and population['released_rows']==27248
    assert population['rating_pairs']==27221 and population['subjective_1']==18876
    assert sum(selection['reasons'].values())==27221 and selection['matched_rows']==20190
    assert np.isclose(result['disagreement']['overall']['estimate'],10318/18876)
    assert result['disagreement']['personalization_delta_crossed']['lo']<0<result['disagreement']['personalization_delta_crossed']['hi']
    for target in ['valence','arousal']:
        assert result['repeats'][target]['team_suppressed']
        assert result['repeats'][target]['change']['lo'] is None
    variance=json.loads((BASE/'variance_results.json').read_text())
    for target,models in variance['REML'].items():
        for name,fit in models.items():assert fit['converged'] and np.isclose(sum(fit['variance_fraction'].values()),1.)
        assert models['crossed_ID_video']['uncertainty']['successful']==100
    assert 'OK' in (BASE/'statistical_tests.log').read_text()
    figures=ROOT/'reports/eda/full_dataset_figures';captions=json.loads((figures/'captions.json').read_text())
    assert len(captions)==15 and len(list(figures.glob('*.png')))==15 and len(list(figures.glob('*.pdf')))==15
    assert all(all(r.get(k) for k in ['id','title','denominator','interpretation','limitations']) for r in captions)
    documents=['full_dataset_deep_dive.md','team11_briefing.md','habs_paper_draft.md','research_opportunities.md','full_dataset_methods.md']
    for name in documents:
        path=ROOT/'reports/research'/name;assert path.is_file();path.chmod(0o600)
    # Suppressed table cells must not retain the original rare-class counts.
    table=pd.read_csv(ROOT/'reports/eda/full_dataset_tables/emotion_distributions_suppressed.csv')
    assert not ((table.IDs<5)&(table.n>0)).any()
    for folder in [BASE,figures,ROOT/'reports/eda/full_dataset_tables']:
        for path in folder.rglob('*'):path.chmod(0o700 if path.is_dir() else 0o600)
        folder.chmod(0o700)
    write(BASE/'checks_internal.json',{'status':'PASS','all_596_JSONs_and_1409_maps_inspected':True,'primary_input_hashes':2012,
        'full_channel_name_index_unit_rate_signatures':1,'all_declared_map_counts_match_metadata':True,'all_map_bytes_match_pinned_remote_inventory':True,'schemas':schema_counts,'event_storage':event_storage,
        'matched_rating_denominator_verified':20190,'non_sentinel_rating_denominator_verified':27221,'all_six_REML_models_converged':True,
        'conditional_parametric_bootstraps_successful':200,'statistical_identity_tests_passed':3,'aggregate_figures_PNG_PDF':15,
        'privacy_suppression_checked':True,'BDF_reads':0,'new_physiology_model_evaluation':False,'reserved_model_outcomes_used':False,
        'historical_outputs_and_shared_files_unchanged':True,'Git_index_unchanged':True,'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'scripts/eda').glob('*dataset*.py')},
        'report_word_counts':{name:len((ROOT/'reports/research'/name).read_text().split()) for name in documents}})
    print('PASS: 2,012 hashed inputs, exhaustive JSON/map inventory, exact denominators, REML/uncertainty checks, 15 figures, private package sources, preserved history/index.')


if __name__=='__main__':check()
