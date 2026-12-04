"""Unit tests for shared.positions.track_position."""

from __future__ import annotations

import inspect
import unittest

import numpy as np
import pandas as pd

import research.strategies.trend as trend_mod
from research.agent.checks import check_source
from shared.positions import COLUMNS, DEFAULT_LOOKBACK, MAX_LOOKBACK, track_position


class TrackPositionTests(unittest.TestCase):
    def test_take_profit_and_rearm(self):
        dates = pd.bdate_range("2023-01-02", periods=6)
        px = pd.Series([100.0, 105.0, 111.0, 115.0, 125.0, 130.0], index=dates)
        enter = pd.Series(True, index=dates)

        st = track_position(px, enter, take_profit=0.10, rearm=True)
        self.assertEqual(list(st["in_position"]), [True, True, False, False, False, False])
        self.assertEqual(list(st["days_held"]), [0, 1, 0, 0, 0, 0])
        self.assertEqual(st["exit_reason"].iloc[2], "take_profit")
        self.assertTrue(pd.isna(st["entry_date"].iloc[2]))
        self.assertTrue(np.isnan(st["entry_price"].iloc[2]))

        st_norearm = track_position(px, enter, take_profit=0.10, rearm=False, cooldown_days=0)
        self.assertEqual(list(st_norearm["in_position"]), [True, True, False, True, True, False])
        self.assertEqual(st_norearm["entry_price"].iloc[3], 115.0)
        self.assertEqual(st_norearm["entry_date"].iloc[3], dates[3])
        self.assertEqual(st_norearm["exit_reason"].iloc[5], "take_profit")

    def test_stop_loss_and_trailing_stop(self):
        dates = pd.bdate_range("2023-01-02", periods=5)
        px_trail = pd.Series([100.0, 110.0, 120.0, 105.0, 108.0], index=dates)
        enter = pd.Series(True, index=dates)

        st_trail = track_position(px_trail, enter, trailing_stop=0.10)
        self.assertEqual(list(st_trail["in_position"]), [True, True, True, False, False])
        self.assertEqual(st_trail["exit_reason"].iloc[3], "trailing_stop")
        self.assertAlmostEqual(st_trail["peak_since_entry"].iloc[2], 120.0)
        self.assertAlmostEqual(st_trail["drawdown_from_peak"].iloc[2], 0.0)

        px_stop = pd.Series([100.0, 95.0, 89.0, 92.0], index=dates[:4])
        st_stop = track_position(px_stop, enter.iloc[:4], stop_loss=0.10)
        self.assertEqual(list(st_stop["in_position"]), [True, True, False, False])
        self.assertEqual(st_stop["exit_reason"].iloc[2], "stop_loss")

    def test_exit_priority(self):
        dates = pd.bdate_range("2023-01-02", periods=2)
        px = pd.Series([100.0, 115.0], index=dates)
        enter = pd.Series([True, True], index=dates)
        exit_sig = pd.Series([False, True], index=dates)

        st = track_position(px, enter, exit_sig, take_profit=0.10)
        self.assertFalse(st["in_position"].iloc[1])
        self.assertEqual(st["exit_reason"].iloc[1], "take_profit")

        px_sl = pd.Series([100.0, 85.0], index=dates)
        st_sl = track_position(px_sl, enter, exit_sig, stop_loss=0.10, trailing_stop=0.10)
        self.assertEqual(st_sl["exit_reason"].iloc[1], "stop_loss")

    def test_cooldown_days(self):
        dates = pd.bdate_range("2023-01-02", periods=6)
        px = pd.Series([100.0, 115.0, 116.0, 117.0, 118.0, 119.0], index=dates)
        enter = pd.Series(True, index=dates)

        st = track_position(px, enter, take_profit=0.10, cooldown_days=3, rearm=False)
        self.assertEqual(list(st["in_position"]), [True, False, False, False, False, True])
        self.assertEqual(st["exit_reason"].iloc[1], "take_profit")
        self.assertEqual(st["entry_price"].iloc[5], 119.0)
        self.assertEqual(st["days_held"].iloc[5], 0)

    def test_exit_signal_and_nan_handling(self):
        dates = pd.bdate_range("2023-01-02", periods=4)
        px = pd.Series([100.0, 105.0, np.nan, 108.0], index=dates)
        enter = pd.Series([True, False, False, False], index=dates)

        st_nan = track_position(px, enter)
        self.assertTrue(st_nan["in_position"].iloc[2])
        self.assertAlmostEqual(st_nan["entry_price"].iloc[2], 100.0)
        self.assertAlmostEqual(st_nan["return_since_entry"].iloc[2], 0.05)
        self.assertAlmostEqual(st_nan["peak_since_entry"].iloc[2], 105.0)
        self.assertAlmostEqual(st_nan["drawdown_from_peak"].iloc[2], 0.0)
        self.assertEqual(st_nan["days_held"].iloc[2], 1)
        self.assertEqual(st_nan["exit_reason"].iloc[2], "")
        self.assertEqual(st_nan["days_held"].iloc[3], 2)

        px_ok = pd.Series([100.0, 102.0, 103.0], index=dates[:3])
        enter_nan = pd.Series([np.nan, True, np.nan], index=dates[:3])
        exit_sig = pd.Series([False, False, True], index=dates[:3])
        st_exit = track_position(px_ok, enter_nan, exit_sig)
        self.assertEqual(list(st_exit["in_position"]), [False, True, False])
        self.assertEqual(st_exit["exit_reason"].iloc[2], "exit_signal")

        empty = track_position(pd.Series(dtype=float), pd.Series(dtype=bool))
        self.assertTrue(empty.empty)
        self.assertEqual(tuple(empty.columns), COLUMNS)

    def test_window_invariance(self):
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2015-01-01", periods=2000)
        rets = rng.normal(0.0003, 0.012, size=len(dates))
        close = pd.Series(100.0 * np.exp(np.cumsum(rets)), index=dates)
        enter = close > close.rolling(50).mean()

        short_len = DEFAULT_LOOKBACK + 250
        states = []
        for t in dates[-100:]:
            full = track_position(close.loc[:t], enter.loc[:t], trailing_stop=0.08)
            # Like the Pi: only ~2.5 years of prices, and the signal is recomputed from them.
            c_short = close.loc[:t].iloc[-short_len:]
            short = track_position(c_short, c_short > c_short.rolling(50).mean(), trailing_stop=0.08)
            pd.testing.assert_series_equal(full.iloc[-1], short.iloc[-1])
            states.append(bool(full["in_position"].iloc[-1]))
        # The test means something only if the position actually changes during those days.
        self.assertGreater(len(set(states)), 1)
        reasons = track_position(close, enter, trailing_stop=0.08)["exit_reason"]
        self.assertIn("trailing_stop", set(reasons))

    def test_validation(self):
        dates = pd.bdate_range("2023-01-02", periods=3)
        px = pd.Series([100.0, 101.0, 102.0], index=dates)
        enter = pd.Series(True, index=dates)

        for bad_lb in (0, -5, MAX_LOOKBACK + 1):
            with self.assertRaises(ValueError):
                track_position(px, enter, lookback=bad_lb)

        for kw in (
            {"take_profit": 0.0},
            {"take_profit": -0.1},
            {"stop_loss": -0.05},
            {"trailing_stop": 0.0},
            {"cooldown_days": -1},
        ):
            with self.assertRaises(ValueError):
                track_position(px, enter, **kw)

    def test_agent_check_source_allows_positions(self):
        src = inspect.getsource(trend_mod)
        src = src.replace('name = "trend_sma200"', 'name = "trend_positions_test"')
        src = src.replace(
            "from shared.strategy import PriceView, Strategy",
            "from shared.positions import track_position\nfrom shared.strategy import PriceView, Strategy",
        )
        src = src.replace(
            "        if px.iloc[-1] > px.iloc[-self.window:].mean():\n            return pd.Series({index: 1.0})",
            "        st = track_position(px, enter=px > px.rolling(self.window).mean(), trailing_stop=0.10)\n"
            "        if st['in_position'].iloc[-1]:\n            return pd.Series({index: 1.0})",
        )
        res = check_source(src)
        self.assertTrue(res.ok, res.problems)


if __name__ == "__main__":
    unittest.main()
