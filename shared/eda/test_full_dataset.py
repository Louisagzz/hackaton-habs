"""Independent statistical identity checks for Phase 5; synthetic outcomes only."""
import unittest
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from deep_stats import CrossedREML,cluster_interval,between_fraction,entropy


class DeepStatisticsTests(unittest.TestCase):
    def test_entropy_and_descriptive_fraction_known_answers(self):
        self.assertAlmostEqual(entropy(pd.Series(['a','a','b','b'])),1.)
        frame=pd.DataFrame({'g':['a','a','b','b'],'y':[1.,3.,5.,7.]})
        self.assertAlmostEqual(between_fraction(frame,'y','g'),.8)

    def test_cluster_bootstrap_invariant_to_trial_duplication(self):
        d=pd.DataFrame({'participant_id':np.repeat(list('abcdef'),3),'video':list('xyz')*6,'x':np.arange(18)/18})
        for clusters in [('participant_id',),('participant_id','video')]:
            a=cluster_interval(d,'x',clusters,draws=100);b=cluster_interval(pd.concat([d,d]),'x',clusters,draws=100)
            self.assertAlmostEqual(a['estimate'],b['estimate']);self.assertAlmostEqual(a['lo'],b['lo']);self.assertAlmostEqual(a['hi'],b['hi'])

    def test_low_rank_reml_matches_direct_dense_covariance(self):
        rng=np.random.default_rng(11);ids=np.repeat(np.arange(8),10);videos=np.tile(np.arange(10),8)
        frame=pd.DataFrame({'participant_id':ids.astype(str),'video':videos.astype(str),'cohort':ids%2})
        y=4+rng.normal(size=8)[ids]+rng.normal(size=10)[videos]+rng.normal(size=80)
        model=CrossedREML(frame,['participant_id','video']);fit=model.fit(y)
        self.assertTrue(fit['converged'])
        x=model.x;v=np.eye(len(y))*fit['variance']['residual']
        for group,code in zip(model.groups,model.codes):v+=fit['variance'][group]*(code[:,None]==code[None,:])
        cf=cho_factor(v);vi_x=cho_solve(cf,x);vi_y=cho_solve(cf,y);xvi=x.T@vi_x;beta=np.linalg.solve(xvi,x.T@vi_y)
        expected=.5*(np.linalg.slogdet(v)[1]+np.linalg.slogdet(xvi)[1]+y@vi_y-(x.T@vi_y)@beta+(len(y)-x.shape[1])*np.log(2*np.pi))
        self.assertAlmostEqual(expected,fit['negative_REML'],places=6)
        self.assertAlmostEqual(sum(fit['variance_fraction'].values()),1.)


if __name__=='__main__':unittest.main()
