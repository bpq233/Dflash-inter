import unittest
from qwen_adapter.via_sd import route, Route


class ViaTest(unittest.TestCase):
    def test_thresholds_and_prefix(self):
        candidates = [11, 12, 13]
        for scores, expected in [
            ([.7,.5,.2], Route(1,'rewrite',3)),
            ([.499,.9,.6], Route(0,'full',3)),
            ([.7,.99,.2], Route(2,'full',3)),
            ([1.,.9,.8], Route(3,'light_bonus',3)),
        ]:
            self.assertEqual(route(candidates,scores,12,{2},.5,.7), expected)

    def test_experiment_boundaries(self):
        for score,action in [(.5,'light_bonus'),(.3,'rewrite'),(.299,'full')]:
            self.assertEqual(route([11],[score],2,{2},.3,.5).action,action)

    def test_budget_and_eos(self):
        self.assertEqual(route([1,2,3],[1,1,0],7,{2},.5,.7),Route(2,'terminal',2))
        self.assertEqual(route([1,2,3],[1,0,1],7,{2},.5,.7),Route(1,'full',2))
        self.assertEqual(route([1,2,3],[1,0,1],1,{2},.5,.7),Route(1,'terminal',1))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            route([1],[1],5,{2},.7,.5)
        with self.assertRaises(FloatingPointError):
            route([1],[float('nan')],5,{2},.5,.7)
