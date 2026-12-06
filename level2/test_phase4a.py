"""Leakage, matched-fold and interface invariants; synthetic labels only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase4a_models import (AdditiveRidge,GSRFallback,matrix,nested_alpha,
                           without_targets,development_rows)
from phase4a_adapter import process,safe_input,fit_prepared
from baselines import columns_for


FROZEN_IDS=tuple('SYNTH_'+str(i) for i in range(5))


def frame():
    rng=np.random.default_rng(11);rows=[]
    for j,pid in enumerate(FROZEN_IDS):
        for i in range(8):
            row={'participant_id':pid,'trial_uid':pid+str(i),'split_participant':'train',
                 'video':'v'+str(i%3),'theme':'theme'+str(i%2),'target_arousal':float(2+i%5),
                 'available_gsr':bool(i%2),'eligible_arousal':True,'available_eeg':True,'available_resp':True}
            for c in columns_for(['eeg','resp','gsr']):row[c]=float(rng.normal())
            rows.append(row)
    return pd.DataFrame(rows)


class Phase4Tests(unittest.TestCase):
    def test_families_and_outcome_metadata_exclusion(self):
        data=frame()
        for family,n in [('original',71),('regional',10),('differences',5),('asymmetry',1),('aggregates',5),('compact',8)]:
            original=matrix(data,family)
            self.assertEqual(original.shape,(40,n))
            poisoned=data.assign(target_arousal=999,cohort=999,trial_uid='leak',expected_emotion_label='leak')
            pd.testing.assert_frame_equal(original,matrix(poisoned,family))
        # The frozen normalization features are already target-blind differences.
        for c in columns_for(['eeg']):data['norm__'+c]=2*data[c]
        np.testing.assert_allclose(matrix(data,normalized=True),2*matrix(data))

    def test_reserved_filter_before_target_access_and_scope_guard(self):
        data=frame();reserved=data.iloc[:1].assign(participant_id='reserved',split_participant='test',target_arousal='NEVER_READ')
        self.assertEqual(len(development_rows(pd.concat([data,reserved]),FROZEN_IDS)),40)
        with self.assertRaisesRegex(ValueError,'nontraining'):AdditiveRidge().fit(reserved)
        with self.assertRaisesRegex(ValueError,'outside_frozen'):AdditiveRidge(allowed_ids=FROZEN_IDS).fit(data.assign(participant_id='other'))

    def test_train_only_scaling_categories_and_target_free_prediction(self):
        data=frame();fit=data.iloc[:32];held=data.iloc[32:]
        model=AdditiveRidge(('eeg','resp'),True).fit(fit)
        np.testing.assert_allclose(model.numeric[1].mean_,matrix(fit,modalities=('eeg','resp')).mean())
        before=model.numeric[1].mean_.copy()
        prediction=model.predict(without_targets(held))
        poisoned=held.assign(target_arousal=999,target_subjective_1='leak')
        np.testing.assert_allclose(prediction,model.predict(poisoned))
        extreme=without_targets(held).copy();extreme['video']='unseen_video';extreme['theme']='unseen_theme'
        for c in columns_for(['eeg','resp']):extreme[c]=1e5
        self.assertTrue(np.isfinite(model.predict(extreme)).all())
        np.testing.assert_allclose(before,model.numeric[1].mean_)
        self.assertNotIn('unseen_video',model.encoder.categories_[0])

    def test_nested_tuning_never_sees_outer_group(self):
        data=frame();outer=data[data.participant_id.ne(FROZEN_IDS[-1])]
        seen=[];original=AdditiveRidge.fit
        def spy(model,rows):
            seen.append(set(rows.participant_id));return original(model,rows)
        with patch.object(AdditiveRidge,'fit',spy):
            alpha,records=nested_alpha(outer,{'stimulus':True,'modalities':('eeg',)})
        self.assertTrue(all(FROZEN_IDS[-1] not in ids and len(ids)==3 for ids in seen))
        self.assertEqual(len(records),5);self.assertIn(alpha,[.1,1,10,100,1000])

    def test_fallback_ignores_unavailable_values_and_trains_expert_on_valid_rows(self):
        data=frame();fit=data.iloc[:32];held=without_targets(data.iloc[32:]).copy()
        model=GSRFallback().fit(fit)
        self.assertEqual(model.full.fit_trials,set(fit.loc[fit.available_gsr,'trial_uid']))
        pred=model.predict(held);mask=~held.available_gsr
        for c in columns_for(['gsr']):held.loc[mask,c]=1e30
        np.testing.assert_allclose(pred,model.predict(held))
        np.testing.assert_allclose(pred[mask],model.core.predict(held.loc[mask]))
        noexpert=GSRFallback().fit(fit.assign(available_gsr=False))
        self.assertIsNone(noexpert.full)

    def test_prepared_bundle_hash_sentinel_and_path_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';out=root/'out';data.mkdir()
            table=frame();table['target_arousal']=table.target_arousal.astype(object);table.loc[0,'target_arousal']='TESTSUBJECT'
            bundle=data/'bundle.csv';table.to_csv(bundle,index=False)
            with self.assertRaisesRegex(ValueError,'unreviewed_feature_bundle_hash'):fit_prepared(bundle,out)
            with self.assertRaisesRegex(ValueError,'input_path_escape'):safe_input(data,'../escape')
            with self.assertRaisesRegex(ValueError,'out_dir_must_be_outside'):process(data,data/'out')
            with self.assertRaisesRegex(ValueError,'no_pinned'):process(data,out)

    def test_real_sample_contract_is_deterministic_and_writes_only_out(self):
        sample=Path(__file__).resolve().parents[1]/'sample'
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a';b=Path(tmp)/'b'
            process(sample,a);process(sample,b)
            self.assertEqual((a/'sample_sanity.json').read_bytes(),(b/'sample_sanity.json').read_bytes())
            result=json.loads((a/'sample_sanity.json').read_text())
            self.assertFalse(result['model_fitted']);self.assertEqual(result['window_s'],[5.,25.])
            self.assertGreaterEqual(result['eeg_channels'],7)


if __name__=='__main__':unittest.main()
