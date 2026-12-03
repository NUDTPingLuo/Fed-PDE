import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import experiment_c3 as c3
import experiment_c3_spatial as sp


class SpatialTest(unittest.TestCase):
    def test_burgers_space_axis_and_positive_time(self):
        n = 9
        x = np.arange(n)*2*np.pi/(n-1)
        u = np.sin(x)[:,None] + np.arange(n)[None,:]*100
        u[-1] = u[0]
        a,b = sp.spatial_fields(u[None],dict(task='burgers',base=dict(output_grid=n)),'positive_time')
        np.testing.assert_array_equal(a.reshape(n,n-1),u[:,1:])
        expected = (n-1)*np.sin(x[1])*np.cos(x)
        np.testing.assert_allclose(b.reshape(n,n-1),np.tile(expected[:,None],(1,n-1)),atol=1e-11)

    def test_darcy_spacings_and_rms(self):
        x,y = np.array([0,.1,.5,1]),np.array([0,.3,1])
        u = x[:,None]**2+3*y[None,:]
        _,g = sp.spatial_fields(u[None,None],dict(task='darcy'),'all',(x,y))
        gx,gy = g.reshape(2,4,3)
        np.testing.assert_allclose(gx,2*x[:,None]*np.ones((1,3)),atol=1e-13)
        np.testing.assert_allclose(gy,3)
        v = np.array([[1.,2],[3,1],[4,0]])
        self.assertAlmostEqual(sp.pair_rms(v),np.sqrt(np.mean([np.sum((v[i]-v[j])**2)
                               for i in range(3) for j in range(i)])))

    def test_frozen_pipeline_and_cache(self):
        # Real smoke fields, assignments and geometries; synthetic saved endpoints.
        with tempfile.TemporaryDirectory() as tmp:
            src,out = Path(tmp)/'src',Path(tmp)/'out'
            path = src/'smoke/burgers'
            d = c3.design(c3.cli(['--task','burgers','--smoke']))
            d['pools'] = 1
            c3.write_json(path/'protocol.json',d)
            f = c3.artifact(path/'pool_00_freeze.json',lambda:c3.freeze(d,0),True)
            _,y = c3.get_data(d,f)
            geo = c3.artifact(path/'pool_00_geometry.json',lambda:c3.geometry(d,f,y),True)
            vals = np.array([r['input_w1'] for r in geo['rows']])
            for init in d['inits']:
                rr = [dict(pool=0,init=init,repeat=k,id=r['id'],update_variance=v)
                      for k in range(d['repeats']) for r,v in zip(geo['rows'],vals)]
                c3.artifact(path/f'pool_00_init_{init}.json',lambda:dict(
                    geometry=c3.signature(geo),init=init,rows=rr),True)
            args = ['--task','burgers','--smoke','--c3-dir',str(src),'--output-dir',str(out)]
            with patch.object(c3,'probe',side_effect=AssertionError):
                sp.main(args)
                with patch.object(sp,'pool_geometry',side_effect=AssertionError):
                    sp.main(args)
            with (out/'smoke/burgers/summary.csv').open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary),4)
            expected = c3.rank_metrics(geo,vals,d)
            self.assertAlmostEqual(float(summary[0]['rho_value']),expected['rho_full_solution_w1'])
            self.assertAlmostEqual(float(summary[1]['rho_value']),expected['rho_solution_bin_w1'])
            with self.assertRaises(SystemExit):
                sp.main(args+['--output-dir',str(src)])


if __name__=='__main__':
    unittest.main()
