"""Snapshot round-trip and the u16 encoding the chain uses."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yumabench.model import Snapshot  # noqa: E402


def _snapshot():
    return Snapshot(
        netuid=7,
        hotkeys=["a", "b", "c"],
        stake=np.array([10.0, 5.0, 0.0]),
        weights=[[[1, 65535]], [[0, 32767], [2, 32767]], []],
        block=100,
        kappa=0.5,
        onchain={"incentive": [0, 65535, 0]},
    )


class TestSnapshot(unittest.TestCase):
    def test_json_round_trip(self):
        s = _snapshot()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            s.save(path)
            back = Snapshot.load(path)
        self.assertEqual(back.n, s.n)
        self.assertEqual(back.hotkeys, s.hotkeys)
        np.testing.assert_allclose(back.stake, s.stake)
        np.testing.assert_allclose(back.weight_matrix(), s.weight_matrix())

    def test_weight_matrix_encoding(self):
        s = _snapshot()
        w = s.weight_matrix()
        self.assertAlmostEqual(w[0, 1], 1.0)
        self.assertAlmostEqual(w[1, 0], 32767 / 65535)
        self.assertEqual(w[2].sum(), 0.0)

    def test_set_weight_matrix_round_trip(self):
        s = _snapshot()
        w = s.weight_matrix()
        s.set_weight_matrix(w)
        np.testing.assert_allclose(s.weight_matrix(), w)

    def test_onchain_vector_scales(self):
        s = _snapshot()
        v = s.onchain_vector("incentive")
        self.assertAlmostEqual(float(v[1]), 1.0)


if __name__ == "__main__":
    unittest.main()
