import unittest
import numpy as np
from experiment import load, residuals, detect
class TestExperiment(unittest.TestCase):
    def test_provenance(self):
        days,q=load()
        self.assertEqual(len(days),5479)
        self.assertEqual(np.count_nonzero(~np.isfinite(q)),29)
    def test_detector_causality_and_fit_immunity(self):
        days,q=load()
        i=next(i for i,d in enumerate(days) if d.year==2021)
        z,b,c,s=residuals(days,q)
        q[i:]*=1.35
        x,y,w,t=residuals(days,q)
        np.testing.assert_array_equal(z[:i],x[:i])
        np.testing.assert_array_equal(b,y)
        self.assertEqual((c,s),(w,t))
        for kind,h in [('rolling',.5),('cusum',1)]:
            np.testing.assert_array_equal(detect(z[:4000],kind,h),detect(z,kind,h)[:4000])
    def test_sign_gaps_and_cooldown(self):
        for kind,h in [('rolling',.5),('cusum',1)]:
            self.assertFalse(detect(np.zeros(80),kind,h).any())
            for sign in [-1,1]:
                seq=np.full(80,sign*2.)
                self.assertEqual(np.flatnonzero(detect(seq,kind,h)).tolist(),[6,34,62])
                self.assertEqual(detect(seq,kind,h)[6],sign)
                seq[3]=np.nan
                self.assertEqual(np.flatnonzero(detect(seq,kind,h))[0],10)
