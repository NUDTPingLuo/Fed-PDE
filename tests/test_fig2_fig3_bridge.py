import unittest

import numpy as np

from experiment_fig2_fig3_bridge import choose_pair, validate_groups


class FrozenBridgeTests(unittest.TestCase):
    def test_profile_gate_excludes_wrong_shape_even_at_same_mean(self):
        p = np.array([[.5, .6, .7], [.4, .6, .8], [.51, .61, .71]])
        gap = np.array([.55, .95, .72])
        pair, audit = choose_pair(p, gap, .02, .02, .05)
        self.assertEqual(pair, (0, 2))
        self.assertEqual(audit['mean_matched'], 3)
        self.assertEqual(audit['profile_matched'], 1)

    def test_no_pair_when_the_response_gap_is_too_small(self):
        p = np.array([[.5, .6, .7], [.5, .6, .7]])
        pair, audit = choose_pair(p, np.array([.75, .72]), .01, .03, .05)
        self.assertIsNone(pair)
        self.assertEqual(audit['profile_matched'], 1)
        self.assertAlmostEqual(audit['best_response_gap'], .03)

    def test_order_is_response_low_then_high(self):
        p = np.array([[.5, .6, .7], [.5, .6, .7]])
        pair, _ = choose_pair(p, np.array([.80, .60]), .01, .03, .05)
        self.assertEqual(pair, (1, 0))

    def test_client_membership_is_an_equal_capacity_partition(self):
        np.testing.assert_array_equal(validate_groups([[2, 1], [0, 3]], 4, 2), [[2, 1], [0, 3]])
        for groups in ([[0, 1], [1, 3]], [[0, 1], [4, 3]], [[0., 1.], [2., 3.]]):
            with self.assertRaises(ValueError):
                validate_groups(groups, 4, 2)


if __name__ == '__main__':
    unittest.main()
