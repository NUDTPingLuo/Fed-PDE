import unittest

import numpy as np

from geometry_main import contrasts, parse_args, plan
from util.matched_geometry import (MatchRules, find_matched_counts, hist_profiles,
                                   materialize_counts, sampled_w1)
from util.partitioning import client_bin_count_matrix, mean_pairwise_transport, pairwise_euclidean


class MatchedGeometryTests(unittest.TestCase):
    def test_matched_pair_has_exact_margins_and_separates_actual_w1(self):
        centers = np.array([[0.0], [0.1], [3.0], [3.2]])
        cost = pairwise_euclidean(centers)
        iid = np.full((4, 4), 12, dtype=np.int64)
        rules = MatchRules(candidates=240, exact_pairs=12, min_gap_fraction=.04)
        (low, high), audit = find_matched_counts(iid, centers, cost, 753, rules)
        labels = np.repeat(np.arange(4), iid.sum(0))
        for counts in (low, high):
            np.testing.assert_array_equal(counts.sum(0), iid.sum(0))
            np.testing.assert_array_equal(counts.sum(1), iid.sum(1))
            groups = materialize_counts(labels, counts, 99)
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(labels)))
            np.testing.assert_array_equal(client_bin_count_matrix(labels, groups, 4), counts)
        a, at, ae = hist_profiles(low)
        b, bt, be = hist_profiles(high)
        self.assertLessEqual(abs(a-b), rules.tv_tolerance)
        self.assertLessEqual(np.abs(at-bt).mean(), rules.tv_profile_tolerance)
        self.assertLessEqual(np.abs(ae-be).mean(), rules.entropy_tolerance)
        gap = mean_pairwise_transport(high/48, cost) - mean_pairwise_transport(low/48, cost)
        self.assertAlmostEqual(gap, audit['best_gap'])
        self.assertGreaterEqual(gap, audit['required_gap'])
        repeat, _ = find_matched_counts(iid, centers, cost, 753, rules)
        np.testing.assert_array_equal(repeat, (low, high))

    def test_infeasible_tv_gate_has_audit_not_a_fake_pair(self):
        centers = np.array([[0.], [1.]])
        pair, audit = find_matched_counts(np.array([[10, 1], [11, 0]]), centers,
                                         pairwise_euclidean(centers), 2,
                                         MatchRules(candidates=48, min_tv=.99))
        self.assertIsNone(pair)
        self.assertEqual(audit['n_skew_matched_pairs'], 0)

    def test_empirical_input_diagnostic_is_deterministic(self):
        fields = np.arange(32.).reshape(8, 2, 2)
        groups = [np.arange(4), np.arange(4, 8)]
        value = sampled_w1(fields, groups, 3, cap=2)
        self.assertGreater(value, 0)
        self.assertEqual(value, sampled_w1(fields, groups, 3, cap=2))

    def test_summary_uses_only_final_paired_seeds(self):
        rows = [dict(seed=s, arm=a, test_error=e, round=r)
                for s, a, e, r in [(1, 'low', .2, 1000), (1, 'high', .23, 1000),
                                   (2, 'high', .5, 1000), (2, 'low', .4, 100)]]
        result = contrasts(rows, 1000)[0]
        self.assertEqual(result['n_seeds'], 1)
        self.assertAlmostEqual(result['mean_pp'], 3.)
        self.assertIsNone(result['ci95_low_pp'])

    def test_defaults_and_smoke_do_not_share_output(self):
        args = parse_args(['--task', 'burgers'])
        _, train, sizes, output = plan(args)
        self.assertEqual(sizes, (800, 500, 10, 10))
        self.assertEqual((train['batch_size'], train['local_steps'], train['n_rounds']),
                         (16, 5, 1000))
        _, _, _, other = plan(parse_args(['--task', 'burgers', '--smoke']))
        self.assertNotEqual(output, other)


if __name__ == '__main__':
    unittest.main()
