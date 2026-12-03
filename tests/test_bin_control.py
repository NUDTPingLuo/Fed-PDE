import unittest
import numpy as np
from experiment_bin_control import allocate, choose, feature, predict_bins


class BinControlTests(unittest.TestCase):
    def test_capacity_and_reproducibility(self):
        labels=np.array([0]*75+[1]*4+[2])
        for a in (None,10.,.01):
            g=allocate(labels,10,4,a,2026)
            self.assertEqual(g.shape,(10,8))
            np.testing.assert_array_equal(np.sort(g.ravel()),np.arange(80))
            np.testing.assert_array_equal(g,allocate(labels,10,4,a,2026))

    def test_reference_is_out_of_sample(self):
        ref=np.array([[1.],[2.],[3.],[20.],[21.],[22.]])
        a=predict_bins(ref,np.array([[2.],[21.]]),2,42)
        b=predict_bins(ref,np.array([[2.],[21.],[1000.]]),2,42)
        self.assertNotEqual(a[0],a[1])
        np.testing.assert_array_equal(a,b[:2])
        x=np.array([[[[1.,3.],[1.,3.]]]])
        np.testing.assert_allclose(feature('coarse_resistance',x,None),[[1.5]])

    def test_selection_uses_calibration_means_and_fixed_tie_order(self):
        d=dict(methods=['input'],alphas=[10.,1.,.1],targets=[.05,.25])
        rows=[dict(method='input',alpha=a,excess=v) for a,v in [(10.,.05),(1.,.05),(.1,.26)]]
        self.assertEqual(choose(d,rows),{'input':[10.,.1]})
