import csv
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
import numpy as np
import experiment_c1 as c


class SnapshotTests(unittest.TestCase):
    def test_blind_partition_and_periodic_identity(self):
        d = c.protocol(True)
        with patch('operator_tasks.OperatorTask.solve_batch', side_effect=AssertionError):
            f = c.freeze(d, 0)
        task, raw, x = c.inputs(d, 0)
        with patch.object(task, 'solve_batch', wraps=task.solve_batch) as solve:
            ys = c.snapshots(task, raw, x, d['times'])
        solve.assert_called_once()
        np.testing.assert_array_equal(x, ys[0])
        self.assertFalse(np.allclose(x, ys[-1]))
        for row in f['rows']:
            g = np.array(row['groups'])
            self.assertEqual(g.shape, (4,8))
            np.testing.assert_array_equal(np.sort(g.ravel()), np.arange(len(x)))
            self.assertAlmostEqual(c.input_profile(c.normalized_input_cost(ys[0]), g).mean(),
                                   row['input_w1'], places=10)

    def test_conflict_and_near_ties(self):
        def rows(y):
            return [dict(input_w1=x, full_solution_w1=s, solution_bin_w1=s,
                         gradient_disagreement=g) for x,s,g in zip([1,2,3], y,[1,1.00001,0])]
        no = c.rank_stats(rows([1,2,3]), 1e-4, 'input_w1')
        self.assertEqual(no['conflict_rate'], 0)
        self.assertIsNone(no['solution_win_on_conflict'])
        yes = c.rank_stats(rows([3,2,1]), 1e-4, 'input_w1')
        self.assertEqual(yes['n_conflict'], 3)
        self.assertEqual(yes['n_conflict_with_gradient'], 2)
        self.assertEqual(yes['solution_win_on_conflict'], 1)

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_gradient_bank_matches_direct_backward(self):
        import torch
        from util.torch_training import TorchCartesianDeepONet
        rng = np.random.default_rng(19)
        x,y = rng.normal(size=(8,4)),rng.normal(size=(8,3))
        model = TorchCartesianDeepONet(4,dict(coordinates=np.arange(3)[:,None],
                                             width=6,depth=2,activation='relu'),12)
        bank = c.gradient_bank(model,x,y,'cpu')
        groups = np.array([[0,2,4,6],[1,3,5,7]])
        actual = c.disagreement(bank, groups, bank.mean(0,dtype=np.float64))
        gs = []
        for idx in groups:
            loss = (model(torch.tensor(x[idx]).float())-torch.tensor(y[idx]).float()).square().mean()
            gs.append(torch.cat([p.flatten() for p in torch.autograd.grad(loss,model.parameters())]))
        g = torch.stack(gs).double()
        v,e = (g-g.mean(0)).square().sum(1).mean().item(),g.square().sum(1).mean().item()
        np.testing.assert_allclose(actual,(v/e,v,e),rtol=2e-6,atol=1e-8)

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_stages_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            args = ['--smoke','--output-dir',root,'--device','cpu','--stage']
            for stage in ('partition','probe','evaluate'):
                c.main(args+[stage])
            with patch.object(c,'measure',side_effect=AssertionError):
                c.main(args+['all'])
            folder = Path(root)/'smoke/burgers'
            with (folder/'measurements.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2*8*4)
            with (folder/'summary.csv').open() as f:
                first = next(csv.DictReader(f))
            self.assertEqual(first['n_conflict_total'], '0')
            self.assertEqual(first['mean_solution_win_on_conflict'], '')
