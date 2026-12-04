import unittest
import pandas as pd

from population import event_coverage, variance_decomposition, clustered_disagreement_interval
from download_pilot import validate_manifest
from remote_inventory import REVISION, REPO


class PopulationTests(unittest.TestCase):
    def test_canonical_origin_and_partial_coverage(self):
        segment = {'metadata_time_origin_s':100.,'duration_s':20.,'n_samples':20001}
        self.assertEqual(event_coverage(105.,10.,segment),(5.,10.,'full'))
        self.assertEqual(event_coverage(115.,10.,segment),(15.,5.,'partial'))
        self.assertEqual(event_coverage(80.,10.,segment),(-20.,0.,'outside'))
        self.assertEqual(event_coverage(None,10.,segment)[2],'invalid_event_timing')
        self.assertEqual(event_coverage(100.,10.,None)[2],'missing_segment')

    def test_variance_decomposition_known_answer(self):
        frame=pd.DataFrame({'group':['a','a','b','b'],'value':[1.,3.,5.,7.]})
        answer=variance_decomposition(frame,'value','group')
        self.assertAlmostEqual(answer['within_ss_fraction'],.2)
        self.assertAlmostEqual(answer['between_ss_fraction'],.8)

    def test_cluster_interval_is_deterministic(self):
        frame=pd.DataFrame({'participant_id':['a','a','b'],'x':[1,1,1],'y':[0,1,0]})
        self.assertEqual(clustered_disagreement_interval(frame,'x','y'),clustered_disagreement_interval(frame,'x','y'))

    def manifest(self):
        return {'revision':REVISION,'repo_id':REPO,'files':[{'path':'PREPROCESSED/SYNTHETIC/SYNTHETIC.record_map','size':10}],'total_bytes':10}

    def test_allowlist_size_revision_and_traversal(self):
        self.assertEqual(validate_manifest(self.manifest()),10)
        for field,value in [('total_bytes',11),('revision','main')]:
            manifest=self.manifest();manifest[field]=value
            with self.assertRaises(ValueError):validate_manifest(manifest)
        manifest=self.manifest();manifest['files'][0]['path']='PREPROCESSED/../../secrets.json'
        with self.assertRaises(ValueError):validate_manifest(manifest)


if __name__=='__main__':
    unittest.main()
