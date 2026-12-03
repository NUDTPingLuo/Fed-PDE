import unittest
import numpy as np
from experiment_alpha_recalibration import COARSE,DENSE,GRIDS,SEEDS,darcy_ids,select,score,summarize


class NestedGridTests(unittest.TestCase):
    def test_split_is_truly_new_and_capacity_failure_is_explicit(self):
        perm=np.random.default_rng(613407).permutation(10000)
        used=set(perm[:5300])
        for i,_ in enumerate(SEEDS):
            ref,cal,ev=darcy_ids(10000,i,False)
            np.testing.assert_array_equal(ref,perm[i*1060:i*1060+160])
            for part in (cal,ev):
                self.assertEqual(len(set(part)),400)
                self.assertTrue(used.isdisjoint(part))
                used.update(part)
        for p in darcy_ids(10000,0,True)[1:]:
            self.assertTrue(used.isdisjoint(p))
        with self.assertRaises(ValueError): darcy_ids(9000,4,False)

    def test_nested_choices_frozen_before_evaluation(self):
        self.assertEqual(DENSE[::4],COARSE)
        self.assertEqual(len(set(DENSE)),13)
        np.testing.assert_allclose(np.diff(np.log10(DENSE)),-.25)
        d=dict(methods=['input','solution'],targets=[.05,.15,.30],seeds=[0],reps=1,tol=.05)
        cal=[dict(method=m,alpha=a,rep=0,excess=(.05 if a==10 else .15 if a==DENSE[1] else .30))
             for m in d['methods'] for a in DENSE]
        ch=select(d,cal)
        self.assertEqual(ch['dense13']['input'][1],DENSE[1])
        ev=[dict(row,excess=.30-row['excess']) for row in cal]
        rows,pools=score(d,0,ch,ev)
        self.assertEqual(len(rows),12)
        self.assertEqual([v['achieved'] for v in rows if v['target']==.05],[.25]*4)
        self.assertEqual(len(list(summarize(d,pools))),4)
        self.assertTrue(all(v['alpha'] in GRIDS[v['grid']] for v in rows))
