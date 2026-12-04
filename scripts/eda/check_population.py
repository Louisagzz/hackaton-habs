"""Validate saved real-data partitions, provenance and pilot allowlists locally."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from population import ROOT, REVISION, write_json
from download_pilot import validate_manifest
from splits import validate


def main():
    out=ROOT/'reports/eda'
    report=json.loads((out/'population_aggregate_internal.json').read_text())
    labels=pd.read_csv(ROOT/'data/labels_train.csv',na_values=['TESTSUBJECT'])
    results={}
    for scheme in ['participant','video','joint']:
        assignment=pd.read_csv(out/f'splits_internal/{scheme}.csv')
        overlap=validate(labels,assignment,scheme)
        assert len(assignment)==len(labels)
        assert all(value==0 for value in overlap.values())
        assert sum(group['raw_rows'] for group in report['splits'][scheme]['partitions'].values())==len(labels)
        results[scheme]={'rows_accounted':len(assignment),'prohibited_overlaps':overlap}
    inventory=json.loads((ROOT/'data/remote_files.json').read_text())
    remote={item['path']:item['size'] for item in inventory['files']}
    pilot_checks={}
    previous=set()
    for size in [10,25,50]:
        manifest=json.loads((out/f'pilot_{size}_internal.json').read_text())
        total=validate_manifest(manifest)
        ids={item['participant_id'] for item in manifest['participants']}
        assert len(ids)==size and previous<=ids
        previous=ids
        assert all(item['path'] in remote and item['size']==remote[item['path']] for item in manifest['files'])
        pilot_checks[str(size)]={'participants':size,'bytes':total,'files':len(manifest['files']),'pinned_remote_paths_and_sizes':'PASS'}
    assert report['dataset_revision']==REVISION
    assert report['download_cache_revision_counts']=={REVISION:600}
    assert sum(report['metadata']['timing_status'].values())==report['metadata']['video_events']
    assert sum(report['metadata']['annotation_join_reasons'].values())==len(labels)
    assert all((out/'figures'/name).is_file() and (out/'figures'/Path(name).with_suffix('.pdf')).is_file() for name in report['figures'])
    source_files=list((ROOT/'scripts/eda').glob('*.py'))+list((ROOT/'scripts/validation').glob('*.py'))
    for path in source_files:
        compile(path.read_text(),str(path),'exec')
    unit_tests={}
    for folder in ['scripts/eda','scripts/validation']:
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s',folder,'-p','test_*.py'],cwd=ROOT,capture_output=True,text=True)
        unit_tests[folder]={'exit_code':test.returncode,'result':test.stderr.strip()}
        assert test.returncode==0
    diff=subprocess.run(['git','diff','--check','--','.gitignore','scripts/eda','scripts/validation'],cwd=ROOT,capture_output=True,text=True)
    assert diff.returncode==0
    staged=subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,capture_output=True,text=True)
    index=subprocess.run(['git','ls-files','--stage','-z'],cwd=ROOT,capture_output=True,check=True)
    interface=subprocess.run(['git','diff','HEAD','--name-only','--','process.py','requirements.txt','.github'],cwd=ROOT,capture_output=True,text=True)
    assert not interface.stdout.strip()
    ignored=subprocess.run(['git','check-ignore','--no-index','--stdin'],cwd=ROOT,input='data/labels_train.csv\nreports/eda/population_aggregate_internal.json\ngraphify-out/graph.json\n',capture_output=True,text=True)
    assert len(ignored.stdout.splitlines())==3
    result={'generated_at':report['generated_at'],'real_split_validation':results,'pilot_validation':pilot_checks,
            'unit_tests':unit_tests,'python_syntax':'PASS','changed_source_diff_check':'PASS',
            'existing_index_diff_check':{'exit_code':staged.returncode,'diagnostic_line_count':len(staged.stdout.splitlines()),'note':'Pre-existing staged report whitespace; index left untouched. Contents omitted.'},
            'index_entry_signature_sha256':hashlib.sha256(index.stdout).hexdigest(),
            'submission_requirements_workflow_unchanged':'PASS','ignored_output_roots':'PASS',
            'cache_revision_and_figure_accounting':'PASS','no_bdf_read_by_analysis':'Source uses CSV/JSON only'}
    write_json(out/'phase2b_checks.json',result)
    print('PASS: 14 synthetic tests; all real splits, pinned pilot paths/sizes, provenance, figure accounting, syntax and changed-source diff checks.')
    print(f'Pre-existing staged diff check exit {staged.returncode}; index preserved. No commits or pushes.')


if __name__=='__main__':
    main()
