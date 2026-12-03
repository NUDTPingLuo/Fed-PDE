import unittest

import numpy as np

from geometry_main import parse_args, plan, probe_contrasts
from util.input_matched_geometry import find_input_matched, input_profile, normalized_input_cost
from util.matched_geometry import MatchRules, materialize_counts
from util.partitioning import pairwise_euclidean


class InputMatchedGeometryTests(unittest.TestCase):
    def test_full_input_optimal_transport(self):
        fields = np.array([[0.], [2.], [1.], [3.]])
        cost = normalized_input_cost(fields)
        np.testing.assert_allclose(input_profile(cost, [[0, 1], [3, 2]]), [1/(10/6)])
        with self.assertRaises(ValueError):
            input_profile(cost, [[0], [1, 2]])

    def test_feasibility_and_rejection(self):
        iid = np.full((4, 4), 4)
        labels = np.repeat(np.arange(4), iid.sum(0))
        centers = np.array([[0.], [.1], [3.], [3.2]])
        # Nonlinear relation: input feature is not the scalar response coordinate.
        x = np.random.RandomState(18).normal(size=(len(labels), 3))
        cost = normalized_input_cost(x)
        rules = MatchRules(candidates=180, exact_pairs=12)
        args = (iid, labels, centers, pairwise_euclidean(centers), cost, 43, 50, rules)
        pair, audit = find_input_matched(*args, mean_tol=.01, profile_tol=.03)
        self.assertIsNotNone(pair)
        a, b = [input_profile(cost, materialize_counts(labels, c, 50)) for c in pair]
        self.assertLessEqual(abs(a.mean()-b.mean()), .01)
        self.assertLessEqual(abs(a-b).mean(), .03)
        self.assertGreaterEqual(audit['best_gap'], audit['required_gap'])
        for counts in pair:
            np.testing.assert_array_equal(counts.sum(0), iid.sum(0))
            np.testing.assert_array_equal(counts.sum(1), iid.sum(1))
        rejected, audit = find_input_matched(*args, mean_tol=0, profile_tol=0)
        self.assertIsNone(rejected)
        self.assertFalse(audit['reason'] == 'accepted')

    def test_new_root_and_repeats(self):
        orig = plan(parse_args(['--task','burgers']))[-1]
        new = plan(parse_args(['--task','burgers','--match-input']))[-1]
        self.assertNotEqual(new, orig)
        rows = [dict(local_steps=5, seed=s, repeat=r, arm=a,
                     normalized_gradient_variance=v, update_distance_to_iid=v,
                     validation_mse_after=v)
                for s in (1, 2) for r in (0, 1, 2)
                for a, v in [('low', r), ('high', r+s)]]
        summary = probe_contrasts(rows)[0]
        self.assertEqual(summary['n_seeds'], 2)
        self.assertAlmostEqual(summary['mean'], 1.5)
