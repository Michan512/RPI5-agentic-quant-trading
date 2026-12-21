"""Synthetic unit tests for the SPY intraday step-out overlay."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from research.intraday import spy_stepout as S
from research.intraday.engine import session_days

_NY = "America/New_York"


def _day_bars(
    date_str: str,
    minutes: list[int],
    close_fn=None,
    open_fn=None,
    volume: float = 100.0,
) -> pd.DataFrame:
    base = pd.Timestamp(date_str)
    ts = pd.DatetimeIndex(
        [(base + pd.Timedelta(minutes=m)).tz_localize(_NY) for m in minutes],
        name="timestamp",
    )
    closes = np.array([100.0 if close_fn is None else close_fn(m) for m in minutes], dtype=float)
    opens = closes.copy() if open_fn is None else np.array([open_fn(m) for m in minutes], dtype=float)
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": np.full(len(minutes), volume, dtype=float),
        },
        index=ts,
    )


def _warmup_bars(
    n_days: int = 14,
    start_date: str = "2020-01-02",
    sigma: float = 0.01,
    minutes: list[int] | None = None,
) -> tuple[list[pd.Timestamp], pd.DataFrame]:
    """Create `n_days` flat-then-moved full sessions so every check has sigma == `sigma`."""
    if minutes is None:
        minutes = list(range(570, 960))
    dates = list(pd.bdate_range(start_date, periods=n_days))
    frames = []
    for d in dates:
        # 09:30 open is 100.0; every bar from 09:31..15:59 closes at 100*(1 - sigma),
        # so |close/open - 1| == sigma at every check minute 600..930.
        # 15:59 closes at 100.0 so the next day's prev_close == 100.0.
        def _c(m: int, sig: float = sigma) -> float:
            if m == 570 or m == 959:
                return 100.0
            return 100.0 * (1.0 - sig)

        def _o(m: int) -> float:
            return 100.0

        frames.append(_day_bars(d.strftime("%Y-%m-%d"), minutes, close_fn=_c, open_fn=_o))
    return dates, pd.concat(frames)


def _vix_series(dates: list[pd.Timestamp], value: float = 25.0) -> pd.Series:
    return pd.Series(value, index=pd.DatetimeIndex(dates))


class TestSpyStepout(unittest.TestCase):
    def test_no_trades_overlay_equals_spy_exactly(self):
        dates = list(pd.bdate_range("2020-01-02", periods=5))
        spy_ret = pd.Series([0.01, -0.02, 0.005, 0.0, 0.012], index=pd.DatetimeIndex(dates))
        empty = pd.DataFrame(columns=S.TRADE_COLUMNS)
        out = S.overlay_returns(spy_ret, empty, fee_bps=1.0, slippage_bps=5.0)
        pd.testing.assert_series_equal(out, spy_ret)

    def test_exact_cost_arithmetic_and_missing_date(self):
        dates = list(pd.bdate_range("2020-01-02", periods=3))
        spy_ret = pd.Series([0.01, -0.02, 0.03], index=pd.DatetimeIndex(dates))
        trades = pd.DataFrame(
            [
                {
                    "date": dates[1],
                    "sell_check": 600,
                    "sell_minute": 600,
                    "sell_price": 100.0,
                    "buy_minute": 955,
                    "buy_price": 98.0,
                    "reason": "flat",
                    "band": 99.0,
                    "vix": 25.0,
                    "gross": 100.0 / 98.0 - 1.0,
                }
            ]
        )
        out = S.overlay_returns(spy_ret, trades, fee_bps=1.0, slippage_bps=5.0, cost_multiplier=1.0)
        c = 6.0 / 1e4
        expected = (1.0 + (-0.02)) * (100.0 / 98.0) * (1.0 - c) / (1.0 + c) - 1.0
        self.assertAlmostEqual(float(out.loc[dates[0]]), 0.01, places=12)
        self.assertAlmostEqual(float(out.loc[dates[1]]), expected, places=12)
        self.assertAlmostEqual(float(out.loc[dates[2]]), 0.03, places=12)

        bad_trades = trades.copy()
        bad_trades["date"] = pd.Timestamp("2020-02-02")
        with self.assertRaises(ValueError):
            S.overlay_returns(spy_ret, bad_trades, fee_bps=1.0, slippage_bps=5.0)

    def test_planted_breakdown_fills_next_open_and_flat_1555(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        minutes = list(range(570, 960))

        # Breakdown at 10:00 check: bar 599 close=98.0 < band=99.0.
        # Next bar is 600 with open=97.5 -> must fill sell at (600, 97.5).
        # Stay low all day so rebuy is at 955 open=95.0.
        def _c(m: int) -> float:
            if m < 599:
                return 100.0
            if m == 599:
                return 98.0
            return 94.0

        def _o(m: int) -> float:
            if m == 600:
                return 97.5
            if m == 955:
                return 95.0
            return 100.0

        day_df = _day_bars(trade_date.strftime("%Y-%m-%d"), minutes, close_fn=_c, open_fn=_o)
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, info = S.step_outs(bars, cal, vix)
        self.assertEqual(len(trades), 1)
        row = trades.iloc[0]
        self.assertEqual(row["date"], trade_date)
        self.assertEqual(int(row["sell_check"]), 600)
        self.assertEqual(int(row["sell_minute"]), 600)
        self.assertAlmostEqual(float(row["sell_price"]), 97.5)
        self.assertEqual(int(row["buy_minute"]), 955)
        self.assertAlmostEqual(float(row["buy_price"]), 95.0)
        self.assertEqual(row["reason"], "flat")
        self.assertAlmostEqual(float(row["band"]), 99.0, places=10)
        self.assertAlmostEqual(float(row["gross"]), 97.5 / 95.0 - 1.0, places=12)
        self.assertEqual(info["days_eligible"], 1)

    def test_signal_buy_back_exact(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        minutes = list(range(570, 960))

        # Sell at 600 (599 close=98.0 < 99.0). Fill sell at 600 open=97.0.
        # At 630 check, bar 629 close=99.5 > min(band=99.0, vwap). Fill buy at 630 open=99.8.
        def _c(m: int) -> float:
            if m < 599:
                return 100.0
            if m < 629:
                return 98.0
            if m == 629:
                return 99.5
            return 99.5

        def _o(m: int) -> float:
            if m == 600:
                return 97.0
            if m == 630:
                return 99.8
            return 100.0

        day_df = _day_bars(trade_date.strftime("%Y-%m-%d"), minutes, close_fn=_c, open_fn=_o)
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, _ = S.step_outs(bars, cal, vix)
        self.assertEqual(len(trades), 1)
        row = trades.iloc[0]
        self.assertEqual(int(row["sell_minute"]), 600)
        self.assertAlmostEqual(float(row["sell_price"]), 97.0)
        self.assertEqual(int(row["buy_minute"]), 630)
        self.assertAlmostEqual(float(row["buy_price"]), 99.8)
        self.assertEqual(row["reason"], "signal")

    def test_vix_same_day_ignored_and_1999_blocks(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        minutes = list(range(570, 960))
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 98.0 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)

        # Previous close is 19.99; same-day VIX is 50.0 (must be ignored).
        vix = pd.Series(
            [19.99] * len(warm_dates) + [50.0],
            index=pd.DatetimeIndex(warm_dates + [trade_date]),
        )
        trades, info = S.step_outs(bars, cal, vix)
        self.assertTrue(trades.empty)
        self.assertEqual(info["days_vix_below"], 1)

    def test_causality_future_bars_and_vix_do_not_change_earlier_decisions(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        d1, d2 = list(pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=2))
        minutes = list(range(570, 960))

        day1 = _day_bars(
            d1.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 98.0 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        day2 = _day_bars(
            d2.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 100.0,
            open_fn=lambda m: 100.0,
        )
        bars1 = pd.concat([warm_bars, day1, day2])
        cal1 = session_days(bars1)
        vix1 = _vix_series(warm_dates + [d1], value=25.0)
        trades1, _ = S.step_outs(bars1, cal1, vix1)
        self.assertEqual(len(trades1), 1)
        t1 = trades1.iloc[0]

        # Perturb all bars after 10:00 (m >= 600) on d1 (sell decision already made at 600),
        # all bars on d2, and VIX on d1/d2.
        bars2 = bars1.copy()
        d1_after = (bars2.index.tz_localize(None).normalize() == d1) & (
            bars2.index.hour * 60 + bars2.index.minute > 600
        )
        d2_mask = bars2.index.tz_localize(None).normalize() == d2
        bars2.loc[d1_after, ["open", "high", "low", "close"]] = 80.0
        bars2.loc[d2_mask, ["open", "high", "low", "close"]] = 50.0
        vix2 = vix1.copy()
        vix2.loc[d1] = 10.0
        cal2 = session_days(bars2)

        trades2, _ = S.step_outs(bars2, cal2, vix2)
        t2 = trades2.loc[trades2["date"] == d1].iloc[0]
        self.assertEqual(int(t1["sell_check"]), int(t2["sell_check"]))
        self.assertEqual(int(t1["sell_minute"]), int(t2["sell_minute"]))
        self.assertAlmostEqual(float(t1["sell_price"]), float(t2["sell_price"]))
        self.assertAlmostEqual(float(t1["band"]), float(t2["band"]))
        self.assertAlmostEqual(float(t1["vix"]), float(t2["vix"]))

    def test_early_close_never_trades_and_ignores_after_1300(self):
        # 2020-11-27 is an NYSE early close day.
        warm_dates, warm_bars = _warmup_bars(14, start_date="2020-11-06", sigma=0.01)
        ec_date = pd.Timestamp("2020-11-27")
        next_date = pd.Timestamp("2020-11-30")
        minutes = list(range(570, 960))

        # Early close has a breakdown and wild post-13:00 close (200.0),
        # while the last bar before 13:00 (m=779) closes at 95.0.
        ec_df = _day_bars(
            ec_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 200.0 if m >= 780 else (95.0 if m >= 599 else 100.0),
            open_fn=lambda m: 100.0,
        )
        # Next day opens at 100.0 and closes at 94.5 at 599.
        # Because prev_close MUST be 95.0 (not 200.0), band = min(100, 95) * 0.99 = 94.05.
        # 94.5 >= 94.05 => NO sell! (If post-13:00 close 200 were used, band would be 99.0 and it would sell.)
        next_df = _day_bars(
            next_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 94.5 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        bars = pd.concat([warm_bars, ec_df, next_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates + [ec_date], value=25.0)

        trades, info = S.step_outs(bars, cal, vix)
        self.assertTrue(trades.empty)
        self.assertEqual(info["early_close_days"], 1)

    def test_fewer_than_14_sessions_no_trade(self):
        warm_dates, warm_bars = _warmup_bars(13, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            list(range(570, 960)),
            close_fn=lambda m: 90.0 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, info = S.step_outs(bars, cal, vix)
        self.assertTrue(trades.empty)
        self.assertEqual(info["days_no_sigma"], 14)

    def test_no_0930_bar_no_trade(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            list(range(571, 960)),  # missing 570 (09:30)
            close_fn=lambda m: 90.0 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, info = S.step_outs(bars, cal, vix)
        self.assertTrue(trades.empty)
        self.assertEqual(info["days_no_open_bar"], 1)

    def test_stale_check_skipped(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Remove bars 595..599 so at T=600 the last bar starts at 594 (600-594 = 6 > 5 min stale).
        minutes = [m for m in range(570, 960) if m not in range(595, 600)]
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 98.0 if m == 594 else 100.0,
            open_fn=lambda m: 100.0,
        )
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, _ = S.step_outs(bars, cal, vix)
        self.assertTrue(trades.empty)

    def test_no_1555_bar_uses_last_close(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Day ends at 954 (no 15:55 bar).
        minutes = list(range(570, 955))
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 96.25 if m == 954 else (98.0 if m >= 599 else 100.0),
            open_fn=lambda m: 97.5 if m == 600 else 100.0,
        )
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, _ = S.step_outs(bars, cal, vix)
        self.assertEqual(len(trades), 1)
        row = trades.iloc[0]
        self.assertEqual(row["reason"], "lastbar")
        self.assertEqual(int(row["buy_minute"]), 954)
        self.assertAlmostEqual(float(row["buy_price"]), 96.25)

    def test_at_most_one_trade_per_day(self):
        warm_dates, warm_bars = _warmup_bars(14, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        minutes = list(range(570, 960))
        # Breakdown at 600, recover at 630, break down again at 660..900.
        def _c(m: int) -> float:
            if m < 599:
                return 100.0
            if m < 629:
                return 98.0
            if m < 659:
                return 100.0
            return 97.0

        day_df = _day_bars(trade_date.strftime("%Y-%m-%d"), minutes, close_fn=_c, open_fn=lambda m: 100.0)
        bars = pd.concat([warm_bars, day_df])
        cal = session_days(bars)
        vix = _vix_series(warm_dates, value=25.0)

        trades, _ = S.step_outs(bars, cal, vix)
        self.assertEqual(len(trades), 1)

    def test_without_best_and_gain_stats_and_drawdown(self):
        dates = list(pd.bdate_range("2020-01-02", periods=6))
        trades = pd.DataFrame(
            [
                {"date": dates[i], "gross": g}
                for i, g in enumerate([0.01, 0.05, -0.01, 0.03, 0.00, 0.02])
            ]
        )
        kept = S.without_best(trades, n=2)
        self.assertEqual(len(kept), 4)
        self.assertNotIn(dates[1], set(kept["date"]))
        self.assertNotIn(dates[3], set(kept["date"]))

        gs1 = S.gain_stats(trades.iloc[:1], fee_bps=1.0, slippage_bps=5.0)
        self.assertEqual(gs1["n"], 1)
        self.assertTrue(math.isnan(gs1["t_gross"]))

        gs_all = S.gain_stats(trades, fee_bps=1.0, slippage_bps=5.0)
        self.assertEqual(gs_all["n"], 6)
        self.assertTrue(np.isfinite(gs_all["t_gross"]))

        # Drawdown includes starting value 1.0: day 1 drops -10% -> max_dd == -0.10.
        ret = pd.Series([-0.10, 0.05], index=pd.DatetimeIndex(dates[:2]))
        m = S.period_metrics(ret, dates[0], dates[1], pd.DataFrame(columns=S.TRADE_COLUMNS))
        self.assertAlmostEqual(m["max_drawdown"], -0.10, places=12)
        self.assertTrue(math.isnan(m["avg_trade_ret"]))


if __name__ == "__main__":
    unittest.main()
