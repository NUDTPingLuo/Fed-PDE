import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from best_val_main import Selector, group_holdout, relative_l2, summarize


class BestValidationTests(unittest.TestCase):
    def test_whole_cases_stay_together(self):
        groups = np.repeat(np.arange(11), np.arange(1, 12))
        train, val, ids = group_holdout(groups)
        self.assertEqual(len(ids), 2)
        self.assertFalse(set(groups[train]) & set(groups[val]))
        np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(len(groups)))
        np.testing.assert_array_equal(val, group_holdout(groups)[1])

    def test_selects_earliest_tie_keeps_last_and_includes_off_grid_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            net = torch.nn.Linear(1, 1, bias=False)
            scores = iter([.2, .2, .4])
            selector = Selector(path, 5, 2, lambda model: next(scores), {})
            for r in range(1, 6):
                with torch.no_grad():
                    net.weight.fill_(r)
                selector(r, net)
            self.assertEqual([v['round'] for v in selector.history], [2, 4, 5])
            for name, r in [('best_val', 2), ('last', 5)]:
                saved = torch.load(path / (name+'.pt'), weights_only=True)
                self.assertEqual(saved['round'], r)
                self.assertEqual(saved['state_dict']['weight'].item(), r)

    def test_error_is_pooled_in_original_units(self):
        net = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            net.weight.fill_(1)
        x = np.array([[1], [2]], dtype='float32')
        y = np.array([[0], [2]], dtype='float32')
        expected = 2 / np.sqrt(1 + 25)
        self.assertAlmostEqual(relative_l2(net, (x, y), 1, (1., 2.)), expected)
        self.assertTrue(net.training)

    def test_summary_pairs_by_seed_and_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'summary.csv'
            rows = [dict(condition=arm, seed=s, best_val_test_l2=b, last_test_l2=l)
                    for arm,s,b,l in [('iid',0,.1,.4),('iid',1,.2,.6),
                                      ('alpha_1',1,.21,.58),('alpha_1',0,.11,.38)]]
            summarize(path, rows)
            with path.open() as stream:
                best, last = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(best['paired_pp']), 1.)
            self.assertAlmostEqual(float(last['paired_pp']), -2.)
            self.assertAlmostEqual(float(best['ci95_high_pp']), 1.)
