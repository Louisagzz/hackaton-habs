"""Read-only research checkpoint and public source allowlist; never stages Git."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from phase4a_models import development_rows
from expansion import merge_tables,private_json
from remote_inventory import REVISION

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/phase4b'
sys.path.insert(0,str(ROOT/'scripts/validation'))
from splits import KEY,generate


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check():
    os.umask(0o077)
    snapshot=json.loads((OUT/'starting_snapshot_internal.json').read_text())
    # Sources may change; all historical research outputs, agent config and submission inputs may not.
    immutable={p:h for p,h in snapshot['hashes'].items() if not p.startswith('scripts/')}
    changed=[p for p,h in immutable.items() if sha(ROOT/p)!=h]
    if changed:raise AssertionError('protected_inputs_changed:'+str(changed))
    index=subprocess.check_output(['git','ls-files','--stage','-z'],cwd=ROOT)
    assert hashlib.sha256(index).hexdigest()==snapshot['index_sha256']
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    assert branch=='feature/qaisar-multimodal-eda'
    assert not subprocess.check_output(['git','--no-pager','diff','--cached','--name-only'],cwd=ROOT,text=True).strip()
    scope=json.loads((OUT/'development_scope_internal.json').read_text());ids=set(scope['training_ids'])
    historical=pd.read_csv(ROOT/'reports/phase3/trial_features_internal.csv')
    train=development_rows(historical,ids)
    pred=pd.read_csv(OUT/'evaluation/predictions_internal.csv')
    assert set(pred.participant_id)==ids
    eval_scope=json.loads((OUT/'evaluation/scope_internal.json').read_text())
    assert not eval_scope['reserved_evaluated']
    for fold in eval_scope['folds']:
        assert fold['heldout_ID'] not in fold['fit_IDs']
        assert set(fold['fit_IDs'])<=ids
    for (target,panel,method,recipe),rows in pred.groupby(['target','panel','method','recipe']):
        mask=train['eligible_'+target].eq(True)
        for m in ('eeg','resp')+(('gsr',) if panel=='complete' else ()):
            mask &= train['available_'+m].eq(True)&train['rest_available_'+m].eq(True)&train.rest_baseline_prevideo.eq(True)
        expected=train.loc[mask]
        assert rows.trial_uid.is_unique and set(rows.trial_uid)==set(expected.trial_uid)
        source=expected.set_index('trial_uid').loc[rows.trial_uid,'target_'+target].to_numpy()
        assert np.allclose(np.abs(source-rows.prediction),rows.absolute_error)
    # Numerical reproduction of the earlier arousal contrasts after scope/numeric-input refactoring.
    old=pd.read_csv(ROOT/'reports/phase4a/predictions_internal.csv')
    map_recipes={'mean':'A_mean','stimulus':'B_stimulus','stim_resp':'G_stimulus_resp','stim_eeg':'F_stimulus_eeg','stim_core':'H_stimulus_eeg_resp','stim_full':'I_stimulus_full'}
    matched=0
    for current,previous in map_recipes.items():
        for method,experiment in [('fixed','primary_alpha100'),('nested','nested_alpha')]:
            for panel,oldpanel in [('core','eeg_resp_matched'),('complete','complete_fusion_matched')]:
                a=pred[pred.target.eq('arousal')&pred.method.eq(method)&pred.panel.eq(panel)&pred.recipe.eq(current)]
                b=old[old.experiment.eq(experiment)&old.panel.eq(oldpanel)&old.recipe.eq(previous)]
                if a.empty or b.empty:continue
                joined=a.merge(b,on='trial_uid',validate='one_to_one',suffixes=('_new','_old'))
                assert len(joined)==len(a)==len(b)
                assert np.allclose(joined.prediction_new,joined.prediction_old,rtol=1e-10,atol=1e-10)
                matched+=len(joined)
    parity=pd.read_csv(OUT/'parity_extract/trial_features_internal.csv')
    assert len(parity)==24 and parity.eligible_arousal.sum()==22
    assert len(merge_tables(historical,parity))==len(historical)
    # Regenerate group assignment from identity keys only; never inspect reserved outcomes.
    keys=pd.read_csv(ROOT/'data/labels_train.csv',usecols=KEY,na_values=['TESTSUBJECT'])
    for scheme in ('participant','video','joint'):
        frozen=pd.read_csv(ROOT/f'reports/eda/splits_internal/{scheme}.csv')
        expected=generate(keys,scheme)
        pd.testing.assert_frame_equal(frozen[expected.columns],expected,check_dtype=False)
    plan=json.loads((OUT/'expansion_summary_internal.json').read_text());fixed=plan['manifests']['25']
    assert fixed['missing_files']==30 and fixed['missing_bytes']==3951588954 and fixed['size_mismatches']==0
    assert not plan['quota_verified'] and plan['no_acquisition']
    manifest=json.loads((OUT/'additional_25_allowlist_internal.json').read_text())
    assert all(not (ROOT/'data'/r['path']).exists() for r in manifest['files'])
    # Validate all cached session map/metadata correspondences without rereading signals.
    full=json.loads((ROOT/'reports/eda/pilot_25_internal.json').read_text());allowed={r['path'] for r in full['files']}
    for selection in full['participants']:
        meta=ROOT/'data'/selection['metadata_path'];export=json.loads(meta.read_text())['dataset_export']
        assert export['participant_id']==selection['participant_id']
        for task in ('emotion-video','resting-state'):
            seg=export['segments'][task];bdf=meta.parent/seg['file'];mapping=meta.parent/seg['record_map']
            assert str(bdf.relative_to(ROOT/'data')) in allowed and str(mapping.relative_to(ROOT/'data')) in allowed
            assert bdf.with_suffix('.record_map')==mapping
            assert json.loads(mapping.read_text())['TotalSamples']==seg['n_samples']
    tests={}
    for name in ('eda','features','development','validation'):
        log=(OUT/f'tests_{name}.log').read_text()
        assert re.search(r'\nOK\s*$',log),name
        tests[name]=int(re.search(r'Ran (\d+) tests?',log).group(1))
    assert sum(tests.values())==56
    assert json.loads((OUT/'interface_sample/run_metadata.json').read_text())['mode']=='sample_rest_only'
    assert json.loads((OUT/'interface_prepared/model_internal.json').read_text())['training_rows']==190
    assert json.loads((OUT/'interface_extract/features/extraction_provenance_internal.json').read_text())['new_annotation_rows']==24
    # Scan all source, including historical report generators; allow only reviewed code/dependencies/docs.
    source=sorted(p for p in (ROOT/'scripts').rglob('*') if p.is_file() and p.suffix in ('.py','.txt','.md') and '__pycache__' not in p.parts)
    risky=[];review=[]
    for path in source:
        text=path.read_text()
        if path.suffix=='.py':ast.parse(text,filename=str(path))
        if re.search(r'/(?:users|home)/|hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|sk-[A-Za-z0-9]{24,}|-{5}BEGIN .*PRIVATE KEY',text):risky.append(str(path.relative_to(ROOT)))
        # Public fixture ID is documented in the official sample; real IDs are forbidden.
        private_ids=set(re.findall(r'\bP\d{3}\b',text))-{'P001'}
        if private_ids:risky.append(str(path.relative_to(ROOT)))
        review.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
    assert not risky,risky
    excluded={'scripts/eda/research_brief.py','scripts/features/report.py','scripts/development/report.py','scripts/development/phase4a_report.py'}
    allow=['.gitignore']+[str(p.relative_to(ROOT)) for p in source if str(p.relative_to(ROOT)) not in excluded]
    (OUT/'public_source_allowlist.txt').write_text('\n'.join(allow)+'\n')
    (OUT/'reviewed_sources_internal.json').write_text(json.dumps(review,indent=2)+'\n')
    for name in ('data/labels_train.csv','reports/research/phase4b_decision.md','.codex/hooks.json','AGENTS.md','RTK.md','graphify-out/graph.json'):
        r=subprocess.run(['git','check-ignore','--no-index','--quiet',name],cwd=ROOT)
        assert r.returncode==0,name
    dependency=subprocess.run(['uv','pip','check','--python',sys.executable],cwd=ROOT,capture_output=True,text=True)
    (OUT/'dependency_check.log').write_text(dependency.stdout+dependency.stderr)
    assert dependency.returncode==0,dependency.stderr
    imports=json.loads((OUT/'import_checks_internal.json').read_text())
    assert all(r['exit_code']==0 for r in imports)
    diff=subprocess.run(['git','--no-pager','diff','--check','--','.gitignore','scripts'],cwd=ROOT,capture_output=True,text=True)
    assert diff.returncode==0,diff.stdout
    private_json(OUT/'checks_internal.json',{'status':'PASS','branch':branch,'index_clean_and_unchanged':True,
        'protected_historical_and_shared_hashes_preserved':len(immutable),'unit_tests':tests,'unit_test_total':sum(tests.values()),
        'historical_arousal_prediction_rows_reproduced':matched,'parity_session_rows':len(parity),'merge_idempotent':True,
        'frozen_assignments_reproduced':True,'cached_25ID_maps_checked':50,'no_acquisition':True,'quota_verified':False,
        'private_training_scope_only':True,'real_interfaces':['sample','prepared','raw_cached_single_training_session'],
        'reviewed_source_files':review,'public_source_allowlist_count':len(allow),'excluded_historical_report_generators':sorted(excluded),
        'dependency_consistency':'uv pip check PASS (venv has no pip module)','isolated_imports_passed':len(imports),'legacy_provenance_checks':json.loads((OUT/'legacy_checks_internal.json').read_text())})
    for path in OUT.rglob('*'):path.chmod(0o700 if path.is_dir() else 0o600)
    print(f'PASS: {sum(tests.values())} unit tests; {len(source)} reviewed sources; index clean; protected outputs preserved; local interfaces verified.')


if __name__=='__main__':check()
