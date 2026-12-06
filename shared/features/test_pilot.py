import unittest
import numpy as np
import pandas as pd

from signals import sample_window,uV_to_uS,eeg_features,gsr_features,respiration_features
from pilot import mapped_channels,marker_index,align_event,stable_id,require_unique
from baselines import TrainingOnlyBaseline,columns_for,training_rows


class SignalTests(unittest.TestCase):
    def test_limits_padding_and_half_open_slicing(self):
        self.assertEqual(sample_window(1,9,1000,[10000,9500,12000]),(1000,9000))
        with self.assertRaises(ValueError):sample_window(1,9,1000,[8500,9500])
        with self.assertRaises(ValueError):sample_window(-1,2,1000,[9000])
        self.assertEqual(sample_window(.0001,.0021,1000,[10]),(1,3))

    def test_calibration_knots_and_explicit_clipping(self):
        expected=np.array([1.,2.,4.,8.,20.,40.])
        knots=np.array([-2.14,-1.99755,-1.59528,.0167,1.70074,2.00199])*1e6
        np.testing.assert_allclose(uV_to_uS(knots),expected)
        values,q,reason=gsr_features(np.full(8000,-2147483.),1000)
        self.assertFalse(values);self.assertEqual(reason,'calibration_clipping');self.assertEqual(q['calibration_clipping_fraction'],1.)

    def test_eeg_sinusoid_and_band_fraction(self):
        fs=250;t=np.arange(fs*8)/fs;f=eeg_features(np.sin(2*np.pi*10*t),fs)
        self.assertGreater(f['relative_alpha'],.99)
        self.assertAlmostEqual(sum(v for k,v in f.items() if k.startswith('relative_')),1.)

    def test_gsr_candidate_peak_algorithm_on_synthetic_pulse(self):
        fs=100;t=np.arange(fs*8)/fs
        voltage=16700+10000*np.exp(-((t-3)/.3)**2)
        f,q,reason=gsr_features(voltage,fs)
        self.assertEqual(reason,'ok');self.assertGreaterEqual(f['candidate_peak_count'],1)

    def test_short_respiration_window_does_not_invent_rate(self):
        t=np.arange(8000)/1000;f,status=respiration_features(np.sin(2*np.pi*.25*t),1000)
        self.assertNotIn('dominant_frequency_hz',f);self.assertEqual(status,'too_short_for_frequency')

    def test_alignment_distinguishes_markers_and_nominal_duration(self):
        event={'marker_id':100,'onset_s':105.};segment={'metadata_time_origin_s':100.}
        markers=marker_index([5.,15.25],['100','101'])
        f=align_event(event,segment,markers,101,30.)
        self.assertEqual(f['timing_reason'],'exploratory_onset_window');self.assertAlmostEqual(f['tal_marker_interval_s'],10.25)
        self.assertEqual(align_event(event,segment,{100:[5.],101:[12.]},101,30.)['timing_reason'],'window_exceeds_end_marker')
        self.assertEqual(align_event(event,segment,{100:[5.,5.1],101:[15.]},101,30.)['timing_reason'],'ambiguous_or_missing_start_marker')

    def test_whitelist_never_selects_eye_channels(self):
        record={'stream_map':{'0':{'eye':{'channel_indices':[0],'correction':{'RecordType':'Oculometry','Channels':[{'name':'pupil','units':'mm'}]}},
                    'eeg':{'channel_indices':[1],'correction':{'RecordType':'EEG','Channels':[{'name':'F3','units':'uV'}],'SamplingFrequency':1000}}}}}
        self.assertEqual([x['index'] for x in mapped_channels(record)],[1])
        self.assertEqual(stable_id(['x',1]),stable_id(['x',1]));self.assertNotEqual(stable_id(['x',1]),stable_id(['x',2]))

    def test_duplicate_prevention(self):
        with self.assertRaises(ValueError):require_unique(pd.DataFrame({'key':[1,1]}),['key'],'duplicate')


class BaselineTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'trial_uid':['s1','s2'],'split_participant':['train','train'],'target_arousal':[2.,6.],
                             'eligible_arousal':[True,True],'video':['a','b'],'theme':['t','t'],'available_eeg':[True,True],
                             'available_gsr':[False,False],'available_resp':[True,True],
                             'eeg__F3__logpower_alpha':[1.,2.],'resp__std':[1.,2.],
                             'final_emotion_label':[100000.,-100000.],'target_valence':[9.,1.]})

    def test_training_boundary_and_missing_modality(self):
        frame=self.frame();frame.loc[0,'split_participant']='test'
        with self.assertRaises(ValueError):TrainingOnlyBaseline('eeg').fit(frame)
        with self.assertRaises(ValueError):training_rows(self.frame(),'eeg_gsr')
        normalized=self.frame();normalized['rest_available_eeg']=True;normalized['rest_available_resp']=True;normalized['rest_baseline_prevideo']=False
        with self.assertRaises(ValueError):training_rows(normalized,'eeg_resp_restnorm')

    def test_feature_allowlist_and_training_only_comparator(self):
        frame=self.frame();names=columns_for(['eeg','resp'])
        self.assertNotIn('target_arousal',names);self.assertNotIn('target_valence',names);self.assertNotIn('final_emotion_label',names)
        model=TrainingOnlyBaseline('stimulus_theme').fit(frame)
        unseen=pd.DataFrame({'video':['new'],'theme':['t'],'target_arousal':[9999.]})
        self.assertEqual(model.predict(unseen)[0],4.)

    def test_scaler_and_imputer_fit_only_supplied_training(self):
        model=TrainingOnlyBaseline('eeg_resp').fit(self.frame())
        self.assertEqual(model.pipeline[-1].n_features_in_,model.pipeline[1].n_features_in_)
        self.assertEqual(model.pipeline[0].statistics_[0],0.)
        self.assertEqual(len(model.training_trial_ids),2)


if __name__=='__main__':unittest.main()
