"""Scope, portability, model reload, batching and isolated interface tests."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from test_phase4a import frame,FROZEN_IDS
from phase4a_models import AdditiveRidge,nested_alpha,without_targets
from phase4b_adapter import process,model_parameters,predict_parameters
from expansion import merge_tables,verify_session,extract_batch,private_json
from remote_inventory import REVISION


class Phase4BTests(unittest.TestCase):
    def test_json_inference_roundtrip_with_missing_and_unseen_features(self):
        data=frame();fit=data.iloc[:32];score=data.iloc[32:].copy()
        model=AdditiveRidge(('eeg','resp'),True).fit(fit)
        score.loc[score.index[0],'eeg__F3__logpower_alpha']=np.nan
        score['video']='new_video';score['theme']='new_theme'
        artifact=json.loads(json.dumps(model_parameters(model)))
        np.testing.assert_allclose(predict_parameters(artifact,without_targets(score)),model.predict(without_targets(score)),rtol=1e-12,atol=1e-12)

    def test_secondary_valence_and_invalid_target(self):
        data=frame();data['target_valence']=10-data.target_arousal
        first=AdditiveRidge(('resp',),target='valence').fit(data)
        self.assertAlmostEqual(first.mean,data.target_valence.mean())
        data['target_valence']=99
        with self.assertRaisesRegex(ValueError,'invalid_training_targets'):AdditiveRidge(target='valence').fit(data)

    def test_prepared_contract_filters_scope_and_sentinel_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();out=root/'out';out.mkdir()
            table=frame().assign(dataset_revision=REVISION)
            table['target_arousal']=table.target_arousal.astype(object);table.loc[0,'target_arousal']='TESTSUBJECT'
            outsider=table.iloc[:1].assign(participant_id='reserved',split_participant='test',target_arousal='NEVER_SCORE')
            table=pd.concat([table,outsider],ignore_index=True);path=data/'features.csv';table.to_csv(path,index=False)
            scope=root/'scope.json';scope.write_text(json.dumps({'revision':REVISION,'training_ids':FROZEN_IDS}))
            sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            config={'revision':REVISION,'mode':'prepared','feature_path':'features.csv','feature_sha256':sha(path),'scope_path':str(scope),'scope_sha256':sha(scope)}
            (out/'run_config.json').write_text(json.dumps(config));process(data,out)
            artifact=json.loads((out/'model_internal.json').read_text())
            self.assertEqual(artifact['training_rows'],39);self.assertFalse(artifact['reserved_scored'])
            self.assertEqual(artifact['training_IDs'],5)
            (out/'run_config.json').write_text(json.dumps({**config,'feature_sha256':'invalid'}))
            with self.assertRaisesRegex(ValueError,'unreviewed'):process(data,out)

    def test_batch_budgets_and_read_only_data_rejected_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(ValueError,'output_inside'):extract_batch(root/'none',root,root/'out',root,[],max_sessions=2)
            with self.assertRaisesRegex(ValueError,'batch_budget'):extract_batch(root/'none',root/'data',root/'out',root,[],max_sessions=0)

    def test_idempotent_merge_preserves_exclusions_and_rejects_conflicts(self):
        old=pd.DataFrame({'trial_uid':['a','b'],'eeg__signal':[1.,np.nan],'quality_reasons':['','invalid_window'],'window_valid':[True,False]})
        new=old.copy();new.loc[len(new)]=['c',3.,'',True]
        merged=merge_tables(old,new)
        self.assertEqual(len(merged),3);self.assertEqual(len(merge_tables(merged,new)),3)
        self.assertFalse(merged.loc[1,'window_valid'])
        new.loc[0,'eeg__signal']=9
        with self.assertRaisesRegex(ValueError,'conflicting'):merge_tables(old,new)

    def test_json_fallback_matches_live_routing(self):
        from phase4a_models import GSRFallback
        from phase4b_adapter import predict_artifact
        data=frame();fit=data.iloc[:32];score=without_targets(data.iloc[32:])
        model=GSRFallback().fit(fit)
        artifact={'schema':'habs-development-model-v1','core':model_parameters(model.core),'gsr_expert':model_parameters(model.full)}
        np.testing.assert_allclose(model.predict(score),predict_artifact(artifact,score),rtol=1e-12)
        unavailable=score.copy();unavailable['available_gsr']=False
        np.testing.assert_allclose(model.core.predict(unavailable),predict_artifact(artifact,unavailable),rtol=1e-12)

    def test_core_modules_import_without_generated_reports(self):
        root=Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            command='import sys; sys.path.insert(0,sys.argv[1]); import phase4a_models, phase4b_adapter'
            result=subprocess.run([sys.executable,'-c',command,str(root/'scripts/development')],cwd=tmp,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_real_sample_adapter_contract(self):
        sample=Path(__file__).resolve().parents[2]/'sample'
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out';process(sample,out)
            meta=json.loads((out/'run_metadata.json').read_text());summary=json.loads((out/'sample_sanity.json').read_text())
            self.assertEqual(meta['mode'],'sample_rest_only');self.assertFalse(summary['model_fitted'])
            self.assertGreaterEqual(summary['eeg_channels'],7)


if __name__=='__main__':unittest.main()
