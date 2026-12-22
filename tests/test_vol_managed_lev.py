"""Tests for research.strategies.vol_managed_lev (synthetic data only)."""

import math
import unittest

import numpy as np
import pandas as pd

from research.engine.lookahead import check_no_lookahead
from research.strategies.vol_managed_lev import VolManagedLev, exposure
from shared.strategy import PriceView, is_rebalance_day, validate_weights
from shared.universe import etf, leveraged_etf

SPY = etf("broad_index")
SHY = etf("short_bond")
SSO = leveraged_etf("broad_index_2x")


def _panel(dates: pd.DatetimeIndex, spy, sso=100.0, shy=100.0) -> dict[str, pd.DataFrame]:
    close = pd.DataFrame(
        {
            SPY: spy,
            SSO: sso,
            SHY: shy,
        },
        index=dates,
        dtype=float,
    )
    close.index.name = "date"
    vol = pd.DataFrame(1e7, index=dates, columns=close.columns, dtype=float)
    return {
        "open": close.copy(),
        "high": close.copy(),
        "low": close.copy(),
        "close": close,
        "volume": vol,
    }


class TestVolManagedLev(unittest.TestCase):
    def test_weights_valid_and_exposure_bounded(self):
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2010-01-04", periods=600)
        rets = rng.normal(0.0005, 0.008, len(dates))
        spy = 100.0 * np.cumprod(1.0 + rets)
        panel = _panel(dates, spy)
        strat = VolManagedLev()
        for i in range(0, len(dates), 5):
            w = strat.target_weights(PriceView(panel, dates[i]))
            clean = validate_weights(w)
            self.assertLessEqual(exposure(clean), 1.5 + 1e-9)
            self.assertGreaterEqual(exposure(clean), 0.0)

    def test_below_sma200_no_sso(self):
        dates = pd.bdate_range("2015-01-02", periods=280)
        spy = np.concatenate([
            np.linspace(100.0, 120.0, 240),
            np.linspace(120.0, 90.0, 40),
        ])
        panel = _panel(dates, spy)
        w = VolManagedLev().target_weights(PriceView(panel, dates[-1]))
        self.assertEqual(float(w.get(SSO, 0.0)), 0.0)
        self.assertLessEqual(exposure(w), 1.0 + 1e-9)

    def test_missing_sso_no_sso(self):
        dates = pd.bdate_range("2015-01-02", periods=260)
        # Smooth low-vol uptrend: would target 1.5x if SSO existed.
        spy = 100.0 * (1.0 + 0.001) ** np.arange(len(dates))
        panel = _panel(dates, spy, sso=np.nan)
        w = VolManagedLev().target_weights(PriceView(panel, dates[-1]))
        self.assertEqual(float(w.get(SSO, 0.0)), 0.0)
        self.assertAlmostEqual(exposure(w), 1.0, places=9)

    def test_band_holds_within_step(self):
        dates = pd.bdate_range("2016-01-04", periods=300)
        # For alternating +/-r returns, sample std(ddof=1) of 20 returns is r * sqrt(20/19).
        scale = math.sqrt(20.0 / 19.0 * 252.0)

        def series_for_target_e(start_px: float, n: int, target_e: float, drift: float = 0.0008) -> np.ndarray:
            sig = 0.16 / target_e
            r = sig / scale
            signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
            rets = drift + signs * r
            return start_px * np.cumprod(1.0 + rets)

        # Warm-up 220 days at target E = 1.0 (held = 1.0), then wobble to E = 1.15 and E = 0.85 (< 0.25 away).
        p1 = series_for_target_e(100.0, 220, 1.0)
        p2 = series_for_target_e(p1[-1], 25, 1.15)
        p3 = series_for_target_e(p2[-1], 25, 0.85)
        p4 = series_for_target_e(p3[-1], 30, 1.30)  # >= 0.25 away -> steps up to 1.25
        spy = np.concatenate([p1, p2, p3, p4])
        panel = _panel(dates, spy)
        strat = VolManagedLev()

        w_base = strat.target_weights(PriceView(panel, dates[219]))
        w_up_small = strat.target_weights(PriceView(panel, dates[244]))
        w_dn_small = strat.target_weights(PriceView(panel, dates[269]))
        w_jump = strat.target_weights(PriceView(panel, dates[299]))

        self.assertAlmostEqual(exposure(w_base), 1.0, places=9)
        pd.testing.assert_series_equal(w_up_small, w_base)
        pd.testing.assert_series_equal(w_dn_small, w_base)
        self.assertAlmostEqual(exposure(w_jump), 1.25, places=9)

    def test_parity_756_cut_vs_full_history(self):
        rng = np.random.default_rng(123)
        dates = pd.bdate_range("2010-01-04", periods=1500)
        vol = np.where((np.arange(1500) // 120) % 2 == 0, 0.006, 0.014)
        rets = rng.normal(0.0004, vol)
        spy = 100.0 * np.cumprod(1.0 + rets)
        panel = _panel(dates, spy)
        strat = VolManagedLev()

        weekly_idx = [i for i in range(756, len(dates)) if is_rebalance_day(dates, i, "weekly")]
        self.assertGreaterEqual(len(weekly_idx), 50)
        for i in weekly_idx:
            T = dates[i]
            cut_panel = {k: df.iloc[i - 755 : i + 1] for k, df in panel.items()}
            w_full = strat.target_weights(PriceView(panel, T))
            w_cut = strat.target_weights(PriceView(cut_panel, T))
            pd.testing.assert_series_equal(w_cut, w_full, check_names=False, atol=1e-12)

    def test_fixed_exposure_control(self):
        dates = pd.bdate_range("2020-01-02", periods=30)
        spy = np.linspace(100.0, 110.0, len(dates))
        panel = _panel(dates, spy)

        w07 = VolManagedLev(fixed_exposure=0.7).target_weights(PriceView(panel, dates[-1]))
        self.assertAlmostEqual(w07[SPY], 0.7, places=9)
        self.assertAlmostEqual(w07[SHY], 0.3, places=9)

        w13 = VolManagedLev(fixed_exposure=1.3).target_weights(PriceView(panel, dates[-1]))
        self.assertAlmostEqual(w13[SSO], 0.3, places=9)
        self.assertAlmostEqual(w13[SPY], 0.7, places=9)
        self.assertAlmostEqual(exposure(w13), 1.3, places=9)

        panel_no_sso = _panel(dates, spy, sso=np.nan)
        w13_cap = VolManagedLev(fixed_exposure=1.3).target_weights(PriceView(panel_no_sso, dates[-1]))
        self.assertEqual(float(w13_cap.get(SSO, 0.0)), 0.0)
        self.assertAlmostEqual(w13_cap[SPY], 1.0, places=9)

        panel_no_shy = _panel(dates, spy, shy=np.nan)
        w07_cash = VolManagedLev(fixed_exposure=0.7).target_weights(PriceView(panel_no_shy, dates[-1]))
        self.assertEqual(float(w07_cash.get(SHY, 0.0)), 0.0)
        self.assertAlmostEqual(w07_cash[SPY], 0.7, places=9)

    def test_no_lookahead(self):
        rng = np.random.default_rng(9)
        dates = pd.bdate_range("2018-01-02", periods=400)
        spy = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.009, len(dates)))
        panel = _panel(dates, spy)
        test_dates = [dates[220], dates[280], dates[350]]
        failures = check_no_lookahead(VolManagedLev, panel, test_dates)
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
