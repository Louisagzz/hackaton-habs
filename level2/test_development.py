import unittest
import numpy as np
import pandas as pd

from crossfit import training_scope,panel_rows,fit_predict
from baselines import TrainingOnlyBaseline,columns_for
from gsr_audit import decoder_equation


def synthetic_frame():
    rows=[]
    for i,pid in enumerate(['SYNTH_A','SYNTH_B','SYNTH_C']):
        for j in range(2):
            rows.append({'participant_id':pid,'trial_uid':f'{pid}_{j}','video':f'v{j}','theme':'t',
                'split_participant':'train','eligible_arousal':True,'eligible_valence':True,
                'target_arousal':float(2+i+j),'target_valence':float(8-i-j),
                'available_eeg':True,'available_gsr':True,'available_resp':True,
                'rest_available_eeg':True,'rest_available_gsr':True,'rest_available_resp':True,'rest_baseline_prevideo':True,
                'eeg__F3__logpower_alpha':float(i+j),'gsr__tonic_median':float(i+j+1),'resp__std':float(i+j+.5),
                'norm__eeg__F3__logpower_alpha':float(j),'norm__gsr__tonic_median':float(j),'norm__resp__std':float(j)})
    return pd.DataFrame(rows)


class DevelopmentTests(unittest.TestCase):
    def test_training_scope_excludes_reserved(self):
        frame=synthetic_frame();frame.loc[0,'split_participant']='test';frame.loc[1,'split_participant']='validation'
        selected=training_scope(frame)
        self.assertEqual(len(selected),4);self.assertTrue(selected.split_participant.eq('train').all())

    def test_secondary_target_uses_valence(self):
        frame=synthetic_frame()
        model=TrainingOnlyBaseline('global_mean',target='valence').fit(frame)
        self.assertAlmostEqual(model.mean,frame.target_valence.mean())
        self.assertNotEqual(model.mean,frame.target_arousal.mean())

    def test_per_modality_empty_feature_guard(self):
        frame=synthetic_frame().drop(columns='gsr__tonic_median')
        with self.assertRaises(ValueError):TrainingOnlyBaseline('fusion').fit(frame)

    def test_crossfit_ignores_heldout_outcomes(self):
        frame=synthetic_frame();held=frame[frame.participant_id.eq('SYNTH_C')].copy();fit=frame[frame.participant_id.ne('SYNTH_C')]
        first=fit_predict(fit,held,'eeg_resp','arousal')
        held['target_arousal']=999999.;held['target_valence']=-999999.
        np.testing.assert_allclose(first,fit_predict(fit,held,'eeg_resp','arousal'))

    def test_reserved_crossfit_and_participant_overlap_fail(self):
        frame=synthetic_frame();fit=frame[frame.participant_id.ne('SYNTH_C')];held=frame[frame.participant_id.eq('SYNTH_C')].copy()
        held['split_participant']='validation'
        with self.assertRaises(ValueError):fit_predict(fit,held,'global_mean','arousal')
        with self.assertRaises(ValueError):fit_predict(frame,frame,'global_mean','arousal')

    def test_panels_match_normalization_and_modality_rows(self):
        frame=synthetic_frame();frame.loc[0,'available_gsr']=False
        full=panel_rows(frame,'complete_fusion_matched');core=panel_rows(frame,'eeg_resp_matched')
        self.assertEqual(len(full),5);self.assertEqual(len(core),6)
        self.assertTrue(full.available_gsr.all())

    def test_feature_allowlist_excludes_metadata_and_outcomes(self):
        for normalized in [False,True]:
            names=columns_for(['eeg','gsr','resp'],normalized)
            self.assertFalse(any(any(word in name.lower() for word in ['target','participant','cohort','video','emotion','source','gaze','pupil','ecg']) for name in names))

    def test_physical_decoder_equation_endpoints(self):
        d=np.array([-8388608,8388607]);p=decoder_equation(d,-2147484.,-2147483.,-8388608,8388607)
        np.testing.assert_allclose(p,[-2147484.,-2147483.])


if __name__=='__main__':unittest.main()
