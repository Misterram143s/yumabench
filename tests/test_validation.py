"""The engine must keep reproducing the chain on the recorded fixture."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yumabench.metrics import vector_agreement  # noqa: E402
from yumabench.model import Snapshot  # noqa: E402
from yumabench.yuma import run_from_snapshot  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "fixtures", "netuid-64.json")


@unittest.skipUnless(os.path.exists(FIXTURE), "recorded fixture not present")
class TestAgreementWithChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap = Snapshot.load(FIXTURE)
        cls.result = run_from_snapshot(cls.snap)

    def test_incentive_matches_chain(self):
        m = vector_agreement(self.result.incentive, self.snap.onchain_vector("incentive"))
        self.assertGreater(m["pearson"], 0.99)
        self.assertLess(m["mae"], 1e-3)
        self.assertEqual(m["top10_overlap"], 1.0)

    def test_consensus_matches_chain(self):
        m = vector_agreement(self.result.consensus, self.snap.onchain_vector("consensus"))
        self.assertGreater(m["pearson"], 0.99)
        self.assertLess(m["mae"], 1e-3)

    def test_validator_trust_matches_chain(self):
        m = vector_agreement(self.result.trust, self.snap.onchain_vector("validator_trust"))
        self.assertGreater(m["pearson"], 0.99)

    def test_dividend_ranking_matches_chain(self):
        m = vector_agreement(self.result.dividends, self.snap.onchain_vector("dividends"))
        self.assertGreater(m["spearman"], 0.95)

    def test_incentive_sums_to_one(self):
        self.assertAlmostEqual(float(np.sum(self.result.incentive)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
