import unittest

import numpy as np
import pandas as pd

from research.engine import robustness as R


def curve(daily, start="2010-01-01"):
    idx = pd.bdate_range(start, periods=len(daily) + 1)
    return pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1 + np.asarray(daily))]), index=idx)


class Rolling(unittest.TestCase):
    def test_constant_growth_gives_one_value(self):
        eq = curve([0.001] * 600)
        w = R.rolling_windows(eq, horizon=252)
        self.assertEqual(len(w), 601 - 252)
        self.assertTrue(np.allclose(w["ret"], 1.001 ** 252 - 1))

    def test_excess_and_shares(self):
        eq, bench = curve([0.002] * 400), curve([0.001] * 400)
        s = R.summarize_windows(R.rolling_windows(eq, bench, horizon=100), hurdle=0.05)
        self.assertEqual(s["share_beat_bench"], 1.0)
        self.assertEqual(s["share_loss"], 0.0)
        self.assertGreater(s["median_excess"], 0)

    def test_worst_window_found(self):
        daily = [0.001] * 300 + [-0.01] * 50 + [0.001] * 300
        s = R.summarize_windows(R.rolling_windows(curve(daily), horizon=50))
        self.assertAlmostEqual(s["worst"], 0.99 ** 50 - 1)
        self.assertLess(s["share_loss"], 0.2)

    def test_too_short(self):
        with self.assertRaises(ValueError):
            R.rolling_windows(curve([0.0] * 100), horizon=252)


class Bootstrap(unittest.TestCase):
    def test_constant_returns_reproduced(self):
        sim = R.block_bootstrap(curve([0.001] * 500), n=200, horizon=252, block=21)
        self.assertTrue(np.allclose(sim["strategy"], 1.001 ** 252 - 1))

    def test_paired_draws_keep_identical_series_tied(self):
        rng = np.random.default_rng(1)
        eq = curve(rng.normal(0.0005, 0.01, 1000))
        sim = R.block_bootstrap(eq, eq.copy(), n=500)
        self.assertTrue(np.allclose(sim["strategy"], sim["bench"]))
        self.assertEqual(R.summarize_bootstrap(sim)["prob_beat_bench"], 0.0)

    def test_deterministic_and_sensible_spread(self):
        rng = np.random.default_rng(2)
        eq = curve(rng.normal(0.0004, 0.012, 2000))
        a = R.summarize_bootstrap(R.block_bootstrap(eq, n=2000, seed=7))
        b = R.summarize_bootstrap(R.block_bootstrap(eq, n=2000, seed=7))
        self.assertEqual(a, b)
        self.assertLess(a["p5"], a["median"])
        self.assertLess(a["median"], a["p95"])
        self.assertTrue(0 < a["prob_loss"] < 1)

    def test_bench_gap_rejected(self):
        eq = curve([0.001] * 300)
        with self.assertRaises(ValueError):
            R.block_bootstrap(eq, eq.iloc[::2], n=10)


class Calendar(unittest.TestCase):
    def test_years_chain_to_total(self):
        rng = np.random.default_rng(3)
        eq = curve(rng.normal(0.0003, 0.01, 800), start="2010-03-01")
        cy = R.calendar_years(eq)
        self.assertEqual(list(cy.index), [2010, 2011, 2012, 2013])
        self.assertAlmostEqual(float((1 + cy).prod()), eq.iloc[-1] / eq.iloc[0])


if __name__ == "__main__":
    unittest.main()
