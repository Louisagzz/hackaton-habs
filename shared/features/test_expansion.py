"""Map/metadata binding and bounded extraction guards on synthetic named files."""
import json
from pathlib import Path
import tempfile
import unittest

from expansion import verify_session
from download_pilot import validate_manifest
from remote_inventory import REPO,REVISION


class ExpansionTests(unittest.TestCase):
    def fixture(self,root):
        folder=root/'PREPROCESSED/SYNTH';folder.mkdir(parents=True)
        segments={}
        for task in ('resting-state','emotion-video'):
            stem='SYNTH_'+task
            (folder/(stem+'.bdf')).write_bytes(b'fixture')
            (folder/(stem+'.record_map')).write_text(json.dumps({'TotalSamples':10}))
            segments[task]={'file':stem+'.bdf','record_map':stem+'.record_map','n_samples':10}
        meta={'dataset_export':{'participant_id':'SYNTH','day':'day-1','source':'PREPROCESSED','segments':segments}}
        p=folder/'metadata.json';p.write_text(json.dumps(meta))
        selection={'participant_id':'SYNTH','day':1,'cohort':1,'metadata_path':str(p.relative_to(root))}
        files=[{'path':str(p.relative_to(root)),'size':p.stat().st_size} for p in sorted(folder.iterdir())]
        return selection,{'repo_id':REPO,'revision':REVISION,'files':files,'total_bytes':sum(x['size'] for x in files)}

    def test_valid_named_pair_and_sample_count_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);selection,manifest=self.fixture(root)
            validate_manifest(manifest);meta,records=verify_session(root,selection,manifest)
            self.assertEqual(set(records),{'resting-state','emotion-video'})
            mapping=records['emotion-video'][1]['record_map'];mapping.write_text(json.dumps({'TotalSamples':99}))
            for row in manifest['files']:
                if row['path']==str(mapping.relative_to(root)):row['size']=mapping.stat().st_size
            with self.assertRaisesRegex(ValueError,'sample_counts_disagree'):verify_session(root,selection,manifest)

    def test_missing_and_unallowlisted_records_fail_without_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);selection,manifest=self.fixture(root)
            manifest['files']=[r for r in manifest['files'] if not r['path'].endswith('emotion-video.bdf')]
            with self.assertRaisesRegex(ValueError,'not_allowlisted'):verify_session(root,selection,manifest)
            self.assertTrue((root/'PREPROCESSED/SYNTH/SYNTH_emotion-video.bdf').exists())

    def test_identity_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);selection,manifest=self.fixture(root)
            with self.assertRaisesRegex(ValueError,'identity_mismatch'):verify_session(root,{**selection,'participant_id':'wrong'},manifest)


if __name__=='__main__':unittest.main()
