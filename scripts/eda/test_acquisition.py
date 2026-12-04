"""Synthetic acquisition controls: no network calls or real authorization."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from download_pilot import acquire,inventory,validate_manifest
from remote_inventory import REVISION,REPO


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.data=self.root/'data';self.data.mkdir()
        self.manifest={'revision':REVISION,'repo_id':REPO,'files':[{'path':'PREPROCESSED/SYNTH/a.bdf','size':4},{'path':'PREPROCESSED/SYNTH/b.bdf','size':5}],'total_bytes':9}
        self.path=self.root/'manifest.json';self.path.write_text(json.dumps(self.manifest))

    def authorization(self):
        path=self.root/'authorization.json'
        path.write_text(json.dumps({'revision':REVISION,'manifest_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),'institutional_storage_authorized':True,'quota_verified':True,'approved_bytes':9}))
        return path

    def test_dry_run_never_calls_hub(self):
        fetch=Mock();r=acquire(self.path,self.data,fetch=fetch)
        self.assertEqual(r['missing_bytes'],9);fetch.assert_not_called()

    def test_existing_valid_file_is_skipped_without_hub_cache_metadata(self):
        cached=self.data/self.manifest['files'][0]['path'];cached.parent.mkdir(parents=True);cached.write_bytes(b'good')
        calls=[]
        def fetch(repo,**kwargs):
            calls.append(kwargs['filename']);p=self.data/kwargs['filename'];p.write_bytes(b'12345');return p
        result=acquire(self.path,self.data,True,self.authorization(),fetch)
        self.assertEqual(calls,[self.manifest['files'][1]['path']]);self.assertEqual(result['valid_cached_files'],1)
        again=Mock();acquire(self.path,self.data,True,self.authorization(),again);again.assert_not_called()

    def test_auth_and_quota_are_mandatory_and_manifest_bound(self):
        fetch=Mock()
        with self.assertRaisesRegex(ValueError,'authorization'):acquire(self.path,self.data,True,fetch=fetch)
        auth=self.authorization();d=json.loads(auth.read_text());d['quota_verified']=False;auth.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'authorization'):acquire(self.path,self.data,True,auth,fetch)
        auth=self.authorization();self.path.write_text(self.path.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'authorization'):acquire(self.path,self.data,True,auth,fetch)
        fetch.assert_not_called()

    def test_mismatch_preserved_and_symlink_escape_rejected(self):
        bad=self.data/self.manifest['files'][0]['path'];bad.parent.mkdir(parents=True);bad.write_bytes(b'wrong_size')
        with self.assertRaisesRegex(ValueError,'size mismatch'):acquire(self.path,self.data)
        self.assertEqual(bad.read_bytes(),b'wrong_size')
        bad.unlink();bad.parent.rmdir();(self.data/'PREPROCESSED').rmdir()
        (self.data/'PREPROCESSED').symlink_to(self.root)
        with self.assertRaisesRegex(ValueError,'escapes'):inventory(self.manifest,self.data)

    def test_duplicate_noncanonical_and_boolean_sizes_rejected(self):
        for name in ('PREPROCESSED/../bad.bdf','PREPROCESSED//bad.bdf','/PREPROCESSED/bad.bdf'):
            m={**self.manifest,'files':[{'path':name,'size':9}]}
            with self.assertRaises(ValueError):validate_manifest(m)
        m={**self.manifest,'files':[{'path':'PREPROCESSED/a.bdf','size':True}],'total_bytes':1}
        with self.assertRaises(ValueError):validate_manifest(m)


if __name__=='__main__':unittest.main()
