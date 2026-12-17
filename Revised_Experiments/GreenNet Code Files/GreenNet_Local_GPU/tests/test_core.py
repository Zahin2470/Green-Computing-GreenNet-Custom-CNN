import unittest,copy
import numpy as np
from greennet.core import read,make_plan
from greennet.analysis import gs,holm,flip_p,sensitivity
class Tests(unittest.TestCase):
    def test_plan(self):
        c=read('config.json');p=make_plan(c);self.assertEqual(len(p),350);self.assertEqual(len({j['id'] for j in p}),350);self.assertEqual(sum(j.get('primary_seed',False) for j in p),45);self.assertEqual(sum(j['kind']=='kd' for j in p),48);self.assertEqual(sum(j['kind']=='unstructured' for j in p),90);self.assertEqual(sum(j['kind']=='structured' for j in p),90);self.assertEqual(sum(j['kind']=='train' for j in p),104)
    def test_statistics(self):
        self.assertAlmostEqual(gs(.9,.001,1,1),.9);self.assertIsNone(gs(.9,None,1,1));self.assertTrue(np.allclose(holm([.01,.04,.03]),[.03,.06,.06]));self.assertEqual(flip_p(np.ones(5)),.0625)
    def test_grid(self):
        a=sensitivity([], [.5,1,2,3,5]);self.assertEqual(len(a),990);self.assertTrue(all(x['status']=='UNVERIFIED' for x in a))
if __name__=='__main__':unittest.main()
