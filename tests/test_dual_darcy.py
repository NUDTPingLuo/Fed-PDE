import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import experiment_dual_darcy as e


class DualDarcyTests(unittest.TestCase):
    def test_solver_manufactured_and_scaling(self):
        n=15
        X,Y=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n),indexing='ij')
        exact=np.sin(np.pi*X)*np.sin(np.pi*Y)
        rhs=8*(n-1)**2*np.sin(np.pi/(2*(n-1)))**2*exact
        np.testing.assert_allclose(e.solve(np.ones_like(X),rhs),exact,atol=1e-13)
        a=np.exp(X-Y)
        np.testing.assert_allclose(e.solve(a,rhs),e.solve(3.7*a,3.7*rhs),atol=1e-12)

    def test_factors_and_group_split(self):
        d=e.configuration(False,None); g=e.allocations(d,42)
        for a,b in [('A','B'),('C','D')]:
            np.testing.assert_array_equal(g[a]//2,g[b]//2)
            self.assertTrue(np.all((g[a]%2).sum(1)==20))
            self.assertEqual(set((g[b]%2).sum(1)),{0,40})
        for arm in e.ARMS:
            for client in g[arm]:
                self.assertEqual(len(np.unique(client//2)),len(client))
                count=np.bincount(client//(2*d['per_family']),minlength=d['families'])
                self.assertEqual(max(count),8 if arm in 'AB' else 40)
        d=e.configuration(True,None)
        x,y,_=e.dataset(d,42,0); tx,ty,_=e.dataset(d,42,1)
        self.assertFalse(set(map(e.array_hash,x[::2])) & set(map(e.array_hash,tx[::2])))
        np.testing.assert_allclose(y[::2],y[1::2],atol=1e-13)
        np.testing.assert_allclose(e.canonical(tx)[::2],e.canonical(tx)[1::2])

    def test_geometry_audit_and_frozen_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=e.configuration(True,None); p=Path(tmp)
            r,_=e.freeze(d,42,p,True)
            a,b,c,dd=r['metrics']
            for k in ['canonical_input_w1','pressure_bin_w1','pressure_w1']:
                self.assertAlmostEqual(a[k],b[k],places=7)
                self.assertAlmostEqual(c[k],dd[k],places=7)
            eq=r['equivalence']
            self.assertLess(eq[0]['max_relative_pressure_change'],1e-10)
            self.assertEqual(eq[0]['bin_change_rate'],0)
            self.assertGreater(eq[-1]['mean_relative_pressure_change'],eq[1]['mean_relative_pressure_change'])
            with patch.object(e,'dataset',side_effect=AssertionError):
                self.assertEqual(r,e.freeze(d,42,p,False)[0])
