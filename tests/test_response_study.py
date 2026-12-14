import unittest
import tempfile
import csv
from pathlib import Path

import numpy as np
import torch

from experiment_response_study import paired
from util.response_mechanism import decomposition, coordinates, InitialProbe
from util.response_calibration import summary_features, holdout_ids, cal


class ResponseTests(unittest.TestCase):
    def test_nonuniform_weights_and_negative_cross(self):
        # Three examples in two clients. Bins are {0,1} and {2}.
        grads = torch.tensor([[1.], [0.]],dtype=torch.double)
        means = torch.tensor([[3.], [-5.]],dtype=torch.double)
        q = torch.tensor([[1.,0.],[.5,.5]],dtype=torch.double)
        p = torch.tensor([1/3,2/3],dtype=torch.double)
        r = decomposition(grads,means,q,p)
        self.assertAlmostEqual(r['H_g'],2/9)
        self.assertAlmostEqual(r['H_mix'],32/9)
        self.assertAlmostEqual(r['H_res'],2.)
        self.assertLess(r['H_cross'],0.)
        self.assertLess(r['closure_error'],1e-12)
        self.assertAlmostEqual(r['V_g'],2/3)

    def test_complex_parameters(self):
        x = coordinates([torch.tensor([3.+4.j]),torch.tensor([2.])])
        self.assertAlmostEqual(x.square().sum().item(),29.)

    def test_reference_only(self):
        rng = np.random.default_rng(18)
        x, y = rng.normal(size=(30,9)), rng.normal(size=(20,9))
        for method in ('pca5','mean','energy','mean_energy'):
            ref, result = summary_features(method,x,y)
            ref2, result2 = summary_features(method,x,np.vstack([y,y*100]))
            np.testing.assert_allclose(ref,ref2)
            np.testing.assert_allclose(result,result2[:20])

    def test_disjoint_darcy(self):
        rows = []
        for i in range(5):
            old = [v.tolist() for v in cal.darcy_ids(10000,i,False)]
            ids = holdout_ids(10000,i,old)
            self.assertEqual(list(map(len,ids)),[40,100])
            rows.extend(sum(old+ids,[]))
        self.assertEqual(len(rows),len(set(rows)))

    def test_pool_not_replicate(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'test.csv'
            rows = [dict(seed=i, arm=arm,v=i*j if arm=='a' else 0)
                    for i in (1,2) for j in (0,2,4) for arm in 'ab']
            paired(dest,rows,[],[('a','b')],['v'])
            with dest.open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(int(row['n']),2)
            self.assertAlmostEqual(float(row['mean']),3.)

    def test_unequal_groups_and_zero_mix(self):
        model = torch.nn.Linear(1,1,bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        x = np.arange(6,dtype='float32').reshape(-1,1)
        cfg = dict(n_rounds=2,lr=.001,optimizer='adam',batch_size=3,local_steps=5)
        probe = InitialProbe(model,(x,np.zeros_like(x)),cfg,0,dict(bins=[0,1]*3))
        r = probe.measure([[0,1],[2,3,4,5]])['bins']
        self.assertAlmostEqual(r['H_mix'],0.)
        self.assertGreater(r['H_g'],0.)
        self.assertAlmostEqual(r['V_g'],r['V_res'],places=6)
        self.assertEqual(model.weight.item(),1.)


if __name__=='__main__':
    unittest.main()
