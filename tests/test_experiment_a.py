import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

import experiment_a as a


class FrequencyGeometryTests(unittest.TestCase):
    def test_matched_design_and_exact_fields(self):
        for grid in (63, 256):
            bases = a.make_bases(30, 5, 8, grid)
            for k in (2, 4, 8):
                x, y, partitions = a.factorial_pool(bases, k, .7)
                np.testing.assert_allclose(a.physics_input(x), y, atol=1e-12)
                for groups in partitions:
                    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(x)))
                    self.assertEqual(len(groups[0]), 10)
                    for g in groups:
                        np.testing.assert_array_equal(np.bincount(g//4), [2]*5)
                np.testing.assert_allclose(a.field_w1(x, partitions), [.7*np.sqrt(2)]*2)
                np.testing.assert_allclose(a.field_w1(y, partitions),
                                           .7*np.sqrt(2)/(2*np.pi*np.array([1,k])))

    def test_centroid_cost_is_physical_and_permutation_keeps_sizes(self):
        x, _, groups = a.factorial_pool(a.make_bases(6, 12, 5, 64), 4, 1.)
        centers, cost = a.fit_book(x, 10, 7)
        np.testing.assert_allclose(cost, cdist(centers, centers)/8, atol=1e-12)
        labels = cdist(x, centers).argmin(1)
        shuffled = np.random.default_rng(8).permutation(labels)
        np.testing.assert_array_equal(np.bincount(labels), np.bincount(shuffled))
        np.testing.assert_allclose(a.bin_w1(labels, groups, cost), a.field_w1(centers[labels], groups))

    def test_fit_uses_only_training_bases_and_is_deterministic(self):
        args = a.parse_args(['--smoke', '--freqs', '4'])
        with patch.object(a, 'fit_book', wraps=a.fit_book) as fitted:
            rows = a.evaluate_seed(args, 0)
        self.assertEqual(fitted.call_count, 2)
        x, y, _ = a.factorial_pool(a.make_bases(np.random.SeedSequence([0,0]), 12, 8, 256), 4, 1.)
        for call, expected in zip(fitted.call_args_list, (x,y)):
            np.testing.assert_array_equal(call.args[0], expected)
        self.assertEqual(rows, a.evaluate_seed(args, 0))

    def test_zero_quantized_distance_and_artifacts(self):
        r = a.record(0, 'test', 8, 'solution_bins', None, (1,0), (1,.125))
        self.assertIsNone(r['ratio_freq1_over_freqk'])
        self.assertEqual(r['high_frequency_collapsed'], 1)
        self.assertEqual(r['relative_w1_error'], .5)
        with TemporaryDirectory() as d:
            args = a.parse_args(['--smoke', '--output-dir', d])
            a.main(args)
            with (Path(d)/'summary.csv').open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary), 2*3*6)
            self.assertTrue(all(r['n_seeds']=='1' for r in summary))
            self.assertEqual(json.loads((Path(d)/'metadata.json').read_text())['settings']['bins'], 10)
            with self.assertRaises(SystemExit):
                a.main(args)
