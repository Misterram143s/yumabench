"""Engine invariants. These are properties of the scoring path, not snapshots of output."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yumabench.yuma import (YumaParams, normalize_rows, run_yuma,  # noqa: E402
                            weighted_median)


class TestWeightedMedian(unittest.TestCase):
    def test_simple_majority(self):
        values = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]])
        self.assertEqual(weighted_median(values, np.array([1.0, 1.0, 1.0])).tolist(), [0.0, 0.5])

    def test_stake_shifts_the_median(self):
        # one validator holds most of the stake and says 1.0
        values = np.array([[1.0], [0.0], [0.0]])
        heavy = weighted_median(values, np.array([10.0, 1.0, 1.0]))
        light = weighted_median(values, np.array([1.0, 10.0, 10.0]))
        self.assertEqual(heavy[0], 1.0)
        self.assertEqual(light[0], 0.0)

    def test_zero_stake_falls_back_to_plain_median(self):
        values = np.array([[0.0], [0.4], [0.9]])
        self.assertAlmostEqual(weighted_median(values, np.zeros(3))[0], 0.4)


class TestNormalisation(unittest.TestCase):
    def test_rows_sum_to_one(self):
        w = np.array([[2.0, 2.0], [0.0, 0.0], [1.0, 3.0]])
        out = normalize_rows(w)
        self.assertAlmostEqual(out[0].sum(), 1.0)
        self.assertAlmostEqual(out[2].sum(), 1.0)
        self.assertEqual(out[1].sum(), 0.0)


class TestYumaInvariants(unittest.TestCase):
    def _two_miner_case(self):
        # two validators, two miners, each validator backs a different miner equally
        w = np.array([[1.0, 0.0], [0.0, 1.0]])
        stake = np.array([1.0, 1.0])
        return w, stake

    def _majority_case(self):
        # two of three validators agree on miner 0, so consensus is non-zero
        w = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        return w, np.ones(3)

    def test_incentive_sums_to_one(self):
        w, stake = self._majority_case()
        r = run_yuma(w, stake)
        self.assertAlmostEqual(r.incentive.sum(), 1.0, places=9)

    def test_dividends_sum_to_one(self):
        w, stake = self._majority_case()
        r = run_yuma(w, stake)
        self.assertAlmostEqual(r.dividends.sum(), 1.0, places=9)

    def test_even_split_yields_no_consensus(self):
        # Two validators backing different miners equally is a genuine zero:
        # the stake-weighted median lands on 0, so nobody is rewarded. Worth
        # pinning down, because it is the property that makes a 50/50 network
        # pay nothing rather than pay everyone.
        w, stake = self._two_miner_case()
        r = run_yuma(w, stake)
        np.testing.assert_allclose(r.consensus, [0.0, 0.0])
        self.assertEqual(float(r.incentive.sum()), 0.0)

    def test_unanimous_validators_pay_the_backed_miner(self):
        w = np.array([[1.0, 0.0], [1.0, 0.0]])
        r = run_yuma(w, np.array([1.0, 1.0]))
        self.assertGreater(r.incentive[0], 0.99)
        self.assertLess(r.incentive[1], 0.01)

    def test_kappa_clips_consensus(self):
        w = np.array([[1.0, 0.0], [1.0, 0.0]])
        r = run_yuma(w, np.array([1.0, 1.0]), params=YumaParams(kappa=0.25))
        self.assertLessEqual(float(r.consensus.max()), 0.25 + 1e-12)

    def test_stake_decides_who_counts(self):
        w = np.array([[1.0, 0.0], [0.0, 1.0]])
        heavy_first = run_yuma(w, np.array([100.0, 1.0]))
        heavy_second = run_yuma(w, np.array([1.0, 100.0]))
        self.assertGreater(heavy_first.incentive[0], heavy_first.incentive[1])
        self.assertGreater(heavy_second.incentive[1], heavy_second.incentive[0])

    def test_activity_cutoff_drops_stale_validator(self):
        w = np.array([[1.0, 0.0], [0.0, 1.0]])
        stake = np.array([100.0, 1.0])
        # validator 0 last set weights long ago; validator 1 is current
        r = run_yuma(w, stake, last_update=np.array([1.0, 1000.0]), block=1000,
                     activity_cutoff=50)
        self.assertTrue(r.excluded[0])
        self.assertFalse(r.excluded[1])
        self.assertGreater(r.incentive[1], r.incentive[0])

    def test_empty_matrix_is_safe(self):
        r = run_yuma(np.zeros((3, 3)), np.zeros(3))
        self.assertEqual(float(r.incentive.sum()), 0.0)
        self.assertEqual(float(r.dividends.sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
