"""最小单元测试。运行 python -m unittest check。"""
import unittest
import numpy as np
import pandas as pd
from experiment import add_metrics, render, side_for_training
from audit import paired_counts


class Cases(unittest.TestCase):
    def test_counterfactual(self):
        x = np.repeat(np.arange(64).reshape(1,8,8)/64, 3, axis=0)
        z = render(x, np.array([0,1,-1])).reshape(-1,8,10)
        np.testing.assert_array_equal(z[:,:,1:9],x)
        np.testing.assert_array_equal(z[:,:,0].sum(1),[8,0,0])
        np.testing.assert_array_equal(z[:,:,-1].sum(1),[0,8,0])

    def test_sampling(self):
        gen = np.random.default_rng(7)
        y = np.arange(4)
        u = np.array([.1,.8,.91,.99])
        np.testing.assert_array_equal(side_for_training("fixed90",y,u,gen), [0,1,1,0])
        np.testing.assert_array_equal(side_for_training("fixed100",y,u,gen), [0,1,0,1])
        np.testing.assert_array_equal(side_for_training("clean",y,u,gen), [-1]*4)

    def test_flips_include_wrong_to_wrong(self):
        d = pd.DataFrame(dict(truth=[0]*5, pred_m=[0,0,1,1,1],pred_r=[0,1,0,2,1],
                              mode=["a"]*5,seed=[7]*5))
        res = add_metrics(d)
        self.assertAlmostEqual(res.mix98.mean(), 0.4)
        self.assertAlmostEqual(res.flip.mean(), 0.6)
        self.assertAlmostEqual(res.both.mean(), 0.2)
        np.testing.assert_array_equal(paired_counts(res).iloc[0].to_numpy(), [1,1,1,1,1,3])


if __name__ == "__main__":
    unittest.main()
