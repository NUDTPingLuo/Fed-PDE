import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import experiment_b as b


class BlindGeometryTests(unittest.TestCase):
    def test_input_only_and_no_duplicate_memberships(self):
        a = b.cli(['--task', 'burgers', '--smoke'])
        d, _ = b.design(a)
        with patch('operator_tasks.OperatorTask.solve_batch', side_effect=AssertionError):
            f = b.freeze(d, 0)
            self.assertEqual(f, b.freeze(d, 0))
            self.assertNotEqual(f['input_hash'], b.freeze(d, 1)['input_hash'])
        unique = set()
        for r in f['rows']:
            g = np.array(r['groups'])
            np.testing.assert_array_equal(np.sort(g.ravel()), np.arange(d['n']))
            self.assertEqual(g.shape, (d['clients'], d['n']//d['clients']))
            unique.add(tuple(sorted(tuple(client) for client in g)))
        self.assertEqual(len(unique), len(f['rows']))
        matched_ids = np.array(f['matched_pairs']).ravel()
        self.assertEqual(len(set(matched_ids)), len(matched_ids))
        for i,j in f['matched_pairs']:
            self.assertLessEqual(abs(f['rows'][i]['input_w1']-f['rows'][j]['input_w1']),
                                 d['input_match_tol'])

    def test_heldout_labels_do_not_change_predictions(self):
        train = [dict(input_w1=i, gradient_disagreement=i/10) for i in range(5)]
        test = [dict(input_w1=i+1) for i in range(3)]
        before = b.predict(train, test, ('input_w1',), 1.)
        test[0]['gradient_disagreement'] = -99999
        np.testing.assert_array_equal(before, b.predict(train, test, ('input_w1',), 1.))

    def test_reject_modified_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = ['--task','burgers','--smoke','--output-dir',tmp,'--stage','partition']
            b.main(cmd)
            path = Path(tmp)/'smoke/burgers/pool_01_freeze.json'
            pack = b.load_json(path)
            pack['payload']['rows'][0]['input_w1'] += 1
            b.write_json(path, pack)
            with self.assertRaisesRegex(ValueError, 'Invalid frozen'):
                b.main(cmd)
