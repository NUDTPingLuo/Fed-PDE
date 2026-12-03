import copy
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
import numpy as np
import experiment_c3 as c


class AdamDispersionTests(unittest.TestCase):
    def test_freeze_blind_and_darcy_disjoint(self):
        d=c.design(c.cli(['--task','burgers','--smoke']))
        with patch('operator_tasks.OperatorTask.solve_batch',side_effect=AssertionError):
            f=c.freeze(d,0)
        for r in f['rows']:
            g=np.array(r['groups'])
            np.testing.assert_array_equal(np.sort(g.ravel()),np.arange(d['n']))
            self.assertEqual(g.shape,(d['clients'],d['n']//d['clients']))
        d=c.design(c.cli(['--task','darcy']))
        ids=np.concatenate([c.darcy_ids(10000,d,i) for i in range(d['pools'])])
        self.assertEqual(len(np.unique(ids)),len(ids))
        for old in [np.random.default_rng(194027).permutation(10000)[:4000],
                    np.random.RandomState(2026).permutation(10000)[:2500]]:
            self.assertEqual(len(np.intersect1d(old,ids)),0)

    def test_conditional_direction_ties(self):
        rows=[dict(input_w1=x,solution_bin_w1=4-x,full_solution_w1=4-x) for x in (1,2,3)]
        r=c.rank_metrics(dict(rows=rows),[2.,2.,1.],dict(update_rtol=1e-6,distance_atol=1e-4))
        self.assertEqual(r['n_conflict_input_w1_vs_solution_bin_w1'],3)
        self.assertEqual(r['n_decided_input_w1_vs_solution_bin_w1'],2)
        self.assertEqual(r['second_win_input_w1_vs_solution_bin_w1'],1)
        self.assertIsNone(r['second_win_solution_bin_w1_vs_full_solution_w1'])

    @unittest.skipUnless(find_spec('torch'),'requires torch')
    def test_five_step_matches_independent_clients(self):
        import torch
        from torch import nn
        d=c.design(c.cli(['--task','burgers','--smoke']))
        torch.manual_seed(17)
        x,y=torch.randn(d['n'],4),torch.randn(d['n'],2)
        g=np.arange(d['n']).reshape(d['clients'],-1)
        sch=c.batch_schedule(d,0,0)
        self.assertEqual(sch.shape,(d['clients'],5,d['batch']))
        self.assertFalse(np.array_equal(sch,c.batch_schedule(d,0,1)))
        m=nn.Linear(4,2)
        state=copy.deepcopy(m.state_dict())
        initial=c.vector(m)
        us=[]
        for group,draws in zip(g,sch):
            local=copy.deepcopy(m)
            opt=torch.optim.Adam(local.parameters(),lr=.001)
            for b in group[draws]:
                opt.zero_grad()
                (local(x[b])-y[b]).square().mean().backward()
                opt.step()
            us.append(c.vector(local)-initial)
        us=torch.stack(us)
        expected=(us-us.mean(0)).square().sum(1).mean().item()
        res=c.one_partition(m,state,initial,x,y,g,sch,d)
        self.assertAlmostEqual(res['update_variance'],expected,places=12)
        self.assertAlmostEqual(res['update_energy'],us.square().sum(1).mean().item(),places=12)
        v=c.vector(nn.Linear(4,2).to(torch.cfloat))
        self.assertEqual(v.numel(),2*initial.numel())

    @unittest.skipUnless(find_spec('torch'),'requires torch')
    def test_stages_resume_and_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=['--task','burgers','--smoke','--output-dir',tmp,'--device','cpu','--stage']
            for stage in ('partition','probe','evaluate'):
                c.main(args+[stage])
            with patch.object(c,'probe',side_effect=AssertionError):
                c.main(args+['all'])
            import csv
            folder=Path(tmp)/'smoke/burgers'
            with (folder/'repeat_raw.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),2*2*2*8)
            with (folder/'partitions.csv').open() as stream:
                first=next(csv.DictReader(stream))
            subset=[float(r['update_variance']) for r in rows
                    if all(r[k]==first[k] for k in ('pool','init','id'))]
            self.assertAlmostEqual(np.mean(subset),float(first['update_variance_mean']))
