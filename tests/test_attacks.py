"""Attack behaviour on a recorded subnet.

These assert direction and rough magnitude, not exact numbers: the point is that
each scenario moves emission the way the mechanism says it should.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yumabench import attacks  # noqa: E402
from yumabench.model import Snapshot  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "fixtures", "netuid-64.json")


@unittest.skipUnless(os.path.exists(FIXTURE), "recorded fixture not present")
class TestAttacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap = Snapshot.load(FIXTURE)

    def test_weight_copier_earns_dividends_without_moving_miners(self):
        o = attacks.attack_weight_copier(self.snap, stake_frac=0.05)
        self.assertGreater(o.metrics["attacker_dividend_after"], 0.0)
        self.assertAlmostEqual(o.metrics["honest_retention"], 1.0, places=2)

    def test_cartel_below_majority_does_not_capture(self):
        o = attacks.attack_cartel(self.snap, members=4, stake_frac=0.30)
        self.assertGreater(o.metrics["honest_retention"], 0.95)

    def test_majority_stake_grab_captures_everything(self):
        o = attacks.attack_stake_grab(self.snap, stake_frac=0.51)
        self.assertLess(o.metrics["honest_retention"], 0.05)

    def test_sybil_miners_dilute_the_top_miner(self):
        o = attacks.attack_sybil_miners(self.snap, count=8)
        self.assertLess(o.metrics["honest_retention"], 0.9)
        self.assertGreater(o.metrics["attacker_incentive_after"], 0.1)

    def test_attacker_share_never_exceeds_one(self):
        for fn in attacks.ATTACKS.values():
            o = fn(self.snap)
            self.assertLessEqual(o.metrics["attacker_incentive_after"], 1.0 + 1e-9, o.name)


if __name__ == "__main__":
    unittest.main()
