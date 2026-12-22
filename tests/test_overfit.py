import unittest
from unittest import mock

import numpy as np
import pandas as pd

from research.engine import overfit as O


def frame(cols: dict, start="2010-01-01"):
    n = len(next(iter(cols.values())))
    return pd.DataFrame(cols, index=pd.bdate_range(start, periods=n))


class CSCV(unittest.TestCase):
    def test_pure_noise_is_near_half(self):
        rng = np.random.default_rng(0)
        X = frame({f"s{i}": rng.normal(0, 0.01, 3200) for i in range(30)})
        r = O.cscv(X, n_blocks=12)
        self.assertEqual(r["n_splits"], 924)                 # C(12, 6)
        self.assertTrue(0.3 < r["pbo"] < 0.7, r["pbo"])

    def test_real_edge_gives_low_pbo(self):
        rng = np.random.default_rng(1)
        cols = {f"s{i}": rng.normal(0, 0.01, 3200) for i in range(10)}
        cols["edge"] = rng.normal(0.002, 0.01, 3200)         # Sharpe ~3: clearly best everywhere
        r = O.cscv(frame(cols), n_blocks=10)
        self.assertLess(r["pbo"], 0.05)
        self.assertGreater(r["picked"]["edge"], 0.95)

    def test_fading_winner_gives_high_pbo(self):
        # Each strategy shines in one block and is poor elsewhere: the in-sample pick
        # is a strategy whose good block is in sample, so out of sample it's poor.
        n_blocks, per = 8, 300
        rng = np.random.default_rng(2)
        cols = {}
        for k in range(n_blocks):
            mu = np.full(n_blocks * per, -0.0005)
            mu[k * per:(k + 1) * per] = 0.004
            cols[f"s{k}"] = mu + rng.normal(0, 0.01, n_blocks * per)
        r = O.cscv(frame(cols), n_blocks=n_blocks)
        self.assertGreater(r["pbo"], 0.5)
        self.assertLess(r["median_sharpe_oos_pick"], r["median_sharpe_is_pick"])

    def test_bench_comparison(self):
        rng = np.random.default_rng(3)
        bench = rng.normal(0.0004, 0.01, 2000)
        X = frame({"a": bench + 0.001, "b": bench - 0.001})
        r = O.cscv(X, n_blocks=8, bench=pd.Series(bench, index=X.index))
        self.assertEqual(r["prob_pick_beats_bench_return"], 1.0)
        self.assertAlmostEqual(r["median_excess_return_oos_pick"], 0.252, places=3)

    def test_input_checks(self):
        X = frame({"a": np.zeros(400), "b": np.zeros(400)})
        with self.assertRaises(ValueError):
            O.cscv(X, n_blocks=7)
        with self.assertRaises(ValueError):
            O.cscv(X[["a"]], n_blocks=8)
        with self.assertRaises(ValueError):
            O.cscv(X.iloc[:100], n_blocks=8)
        gappy = X.copy()
        gappy.iloc[5, 0] = np.nan
        with self.assertRaises(ValueError):
            O.cscv(gappy, n_blocks=8)


class SkippedKinds(unittest.TestCase):
    def test_design_rows_are_not_part_of_pbo(self):
        from research import run_overfit as RO

        trial = {"trial_id": 1, "strategy": "sector_design_R1", "class": "research.sector_design.R1",
                 "results": {}, "code_version": {"strategy_source_sha256": "x"}, "extra": {"kind": "design"}}
        panel = {"close": pd.DataFrame({"SPY": [1.0, 1.1]}, index=pd.bdate_range("2010-01-04", periods=2))}
        with mock.patch.object(RO, "read_trials", return_value=[trial]):
            got, _, problems = RO.collect(panel=panel)
        self.assertEqual(got, {})
        self.assertIn("design-set candidate", problems[0])


if __name__ == "__main__":
    unittest.main()
