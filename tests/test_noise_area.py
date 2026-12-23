"""Synthetic unit tests for shared.noise_area, research.intraday.noise_area, and runner."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from research import run_noise_area as R
from research.intraday import noise_area as N
from research.trials import log as log_mod
from shared import noise_area as rule

_NY = "America/New_York"


def _day_bars(
    date_str: str,
    minutes: list[int],
    close_fn=None,
    open_fn=None,
    high_fn=None,
    low_fn=None,
    volume: float = 100.0,
) -> pd.DataFrame:
    base = pd.Timestamp(date_str)
    ts = pd.DatetimeIndex(
        [(base + pd.Timedelta(minutes=m)).tz_localize(_NY) for m in minutes],
        name="timestamp",
    )
    closes = np.array([100.0 if close_fn is None else close_fn(m) for m in minutes], dtype=float)
    opens = closes.copy() if open_fn is None else np.array([open_fn(m) for m in minutes], dtype=float)
    highs = np.maximum(opens, closes) if high_fn is None else np.array([high_fn(m) for m in minutes], dtype=float)
    lows = np.minimum(opens, closes) if low_fn is None else np.array([low_fn(m) for m in minutes], dtype=float)
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(len(minutes), volume, dtype=float),
        },
        index=ts,
    )


def _warmup_bars(
    n_days: int = 14,
    start_date: str = "2020-01-02",
    sigma: float = 0.01,
    closes_list: list[float] | None = None,
) -> tuple[list[pd.Timestamp], pd.DataFrame]:
    """Create `n_days` full sessions with constant move `sigma` at every check minute."""
    minutes = list(range(570, 960))
    dates = list(pd.bdate_range(start_date, periods=n_days))
    frames = []
    for i, d in enumerate(dates):
        last_close = 100.0 if closes_list is None else closes_list[i]

        def _c(m: int, sig: float = sigma, lc: float = last_close) -> float:
            if m == 959:
                return lc
            if m == 570:
                return 100.0
            return 100.0 * (1.0 + sig)

        def _o(m: int) -> float:
            return 100.0

        frames.append(_day_bars(d.strftime("%Y-%m-%d"), minutes, close_fn=_c, open_fn=_o))
    return dates, pd.concat(frames)


def _make_session(minutes: list[int], closes: list[float], opens: list[float] | None = None) -> rule.Session:
    c = np.asarray(closes, dtype=float)
    o = c.copy() if opens is None else np.asarray(opens, dtype=float)
    return rule.Session(
        minute=np.asarray(minutes, dtype=np.int64),
        open=o,
        high=np.maximum(o, c),
        low=np.minimum(o, c),
        close=c,
        volume=np.full(len(minutes), 100.0, dtype=float),
    )


class TestNoiseArea(unittest.TestCase):
    def test_no_lookahead_in_price_vwap_and_decide(self):
        minutes = list(range(570, 660))
        s1 = _make_session(minutes, [100.0 + (0.05 if m >= 590 else 0.0) for m in minutes])
        s2 = _make_session(
            minutes,
            [999.0 if m >= 600 else (100.0 + (0.05 if m >= 590 else 0.0)) for m in minutes],
        )
        profs = [np.full(len(rule.CHECKS), 0.01) for _ in range(rule.LOOKBACK)]
        self.assertEqual(rule.price_before(s1, 600), rule.price_before(s2, 600))
        self.assertEqual(rule.vwap_before(s1, 600), rule.vwap_before(s2, 600))
        self.assertEqual(rule.decide(s1, 100.0, profs, 600), rule.decide(s2, 100.0, profs, 600))

    def test_staleness_max_price_age(self):
        # Last bar before 600 is 595 (age 5 -> valid) vs 594 (age 6 -> stale/None).
        s_ok = _make_session([570, 595, 600], [100.0, 105.0, 105.0])
        s_stale = _make_session([570, 594, 600], [100.0, 105.0, 105.0])
        profs = [np.full(len(rule.CHECKS), 0.01) for _ in range(rule.LOOKBACK)]
        self.assertEqual(rule.price_before(s_ok, 600, rule.MAX_PRICE_AGE), 105.0)
        self.assertIsNone(rule.price_before(s_stale, 600, rule.MAX_PRICE_AGE))
        self.assertEqual(rule.decide(s_ok, 100.0, profs, 600).signal, "long")
        self.assertEqual(rule.decide(s_stale, 100.0, profs, 600).signal, "no_price")

    def test_sigma_uses_exactly_14_previous_sessions_and_never_today(self):
        # 15 profiles: first is 0.50 (must be dropped once 14 newer exist), next 14 are 0.01.
        p_old = np.full(len(rule.CHECKS), 0.50)
        p_new = np.full(len(rule.CHECKS), 0.01)
        self.assertIsNone(rule.sigma_at([p_new] * 13, 600))
        self.assertAlmostEqual(rule.sigma_at([p_old] + [p_new] * 14, 600), 0.01, places=12)

        # 15 warmup days: day 1 has no previous close, days 2-14 too few profiles, day 15 too few closes for the size.
        closes_15 = [100.0 * (1.0 + 0.005 * (i % 2)) for i in range(15)]
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01, closes_list=closes_15)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # On trade_date, huge move after 600 must NOT alter sigma used at 600.
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            list(range(570, 960)),
            close_fn=lambda m: 102.0 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        _, trades, info = N.simulate(sessions, cost_bps=0.0)
        self.assertEqual((info["days_no_prev_close"], info["days_no_sigma"], info["days_no_size"]), (1, 13, 1))
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["date"], trade_date)

    def test_early_close_not_traded_not_in_profiles_sets_prev_close(self):
        # 2020-11-27 is an NYSE early close.
        warm_dates, warm_bars = _warmup_bars(15, start_date="2020-11-06", sigma=0.01)
        ec_date = pd.Timestamp("2020-11-27")
        next_date = pd.Timestamp("2020-11-30")
        minutes = list(range(570, 960))
        # Early close has pre-13:00 close 104.0 (bar 779) and bogus post-13:00 close 200.0.
        ec_df = _day_bars(
            ec_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 200.0 if m >= 780 else (104.0 if m >= 599 else 100.0),
            open_fn=lambda m: 100.0,
        )
        # Next day opens at 100, price at 599 is 103.0.
        # prev_close MUST be 104.0 -> upper = 104.0 * 1.01 = 105.04 > 103.0 -> NO trade.
        # (If prev_close were 100.0, upper would be 101.0 -> would trade.)
        next_df = _day_bars(
            next_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 103.0 if m >= 599 else 100.0,
            open_fn=lambda m: 100.0,
        )
        sessions = N.build_sessions(pd.concat([warm_bars, ec_df, next_df]))
        ec_sess = [s for s in sessions if s.date == ec_date][0]
        self.assertTrue(ec_sess.early_close)
        self.assertLess(int(ec_sess.session.minute[-1]), 780)
        self.assertAlmostEqual(ec_sess.session_close, 104.0, places=12)

        _, trades, info = N.simulate(sessions, cost_bps=0.0)
        self.assertEqual(info["early_close_days"], 1)
        self.assertTrue(trades.empty)

    def test_hand_computed_long_trade_with_costs_and_size(self):
        # Craft 15 warmup closes with known sd > 0.02 so size < 1.0.
        closes_15 = [100.0 * (1.03 if i % 2 else 1.0) for i in range(15)]
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01, closes_list=closes_15)
        expected_size = rule.position_size(closes_15)
        self.assertLess(expected_size, 1.0)

        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # prev_close is closes_15[-1] = 100.0, open=100.0, sigma=0.01 -> upper=101.0.
        # Break out at 599 (close=102.0) -> enter at 600 open=102.5.
        # Stay above band until 15:55 -> exit at 955 open=104.0.
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            list(range(570, 960)),
            close_fn=lambda m: 103.5 if m >= 599 else 100.0,
            open_fn=lambda m: 102.5 if m == 600 else (104.0 if m == 955 else 100.0),
        )
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        daily_ret, trades, _ = N.simulate(sessions, cost_bps=2.0)

        self.assertEqual(len(trades), 1)
        row = trades.iloc[0]
        c = 2.0 / 1e4
        exp_gross = 104.0 / 102.5 - 1.0
        exp_net = (104.0 * (1.0 - c)) / (102.5 * (1.0 + c)) - 1.0
        self.assertEqual(row["side"], "long")
        self.assertEqual(int(row["entry_minute"]), 600)
        self.assertAlmostEqual(float(row["entry"]), 102.5, places=12)
        self.assertEqual(int(row["exit_minute"]), 955)
        self.assertAlmostEqual(float(row["exit"]), 104.0, places=12)
        self.assertAlmostEqual(float(row["size"]), expected_size, places=12)
        self.assertAlmostEqual(float(row["gross"]), exp_gross, places=12)
        self.assertAlmostEqual(float(row["net"]), exp_net, places=12)
        self.assertEqual(row["reason"], "flat_time")
        self.assertAlmostEqual(float(daily_ret.loc[trade_date]), expected_size * exp_net, places=12)

    def test_fill_first_bar_at_or_after_T_and_no_entry_at_1555(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Remove minute 600 so fill at T=600 lands on minute 601.
        minutes = [m for m in range(570, 960) if m != 600]
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 103.0 if m >= 599 else 100.0,
            open_fn=lambda m: 103.25 if m == 601 else 100.0,
        )
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        _, trades, _ = N.simulate(sessions, cost_bps=0.0)
        self.assertEqual(len(trades), 1)
        self.assertEqual(int(trades.iloc[0]["entry_minute"]), 601)
        self.assertAlmostEqual(float(trades.iloc[0]["entry"]), 103.25, places=12)

        # If first bar >= 930 is 955 (FLAT_MINUTE), entry must not happen.
        minutes2 = list(range(570, 930)) + [955]
        day_df2 = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            minutes2,
            close_fn=lambda m: 103.0 if m >= 929 else 100.0,
            open_fn=lambda m: 100.0,
        )
        sessions2 = N.build_sessions(pd.concat([warm_bars, day_df2]))
        _, trades2, _ = N.simulate(sessions2, cost_bps=0.0)
        self.assertTrue(trades2.empty)

    def test_forced_exit_fallback_to_last_close(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Ends at 954 (no 15:55 bar).
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            list(range(570, 955)),
            close_fn=lambda m: 104.5 if m == 954 else (103.0 if m >= 599 else 100.0),
            open_fn=lambda m: 103.0 if m == 600 else 100.0,
        )
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        _, trades, _ = N.simulate(sessions, cost_bps=0.0)
        self.assertEqual(len(trades), 1)
        self.assertEqual(int(trades.iloc[0]["exit_minute"]), 954)
        self.assertAlmostEqual(float(trades.iloc[0]["exit"]), 104.5, places=12)
        self.assertEqual(trades.iloc[0]["reason"], "flat_time")

    def test_loss_stop_triggers_exits_and_blocks_reentry(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Enter long at 600 open=103.0.
        # Bar 604 closes at 100.5 -> open return = 100.5/103 - 1 = -2.427% <= -2%.
        # Loss stop triggers at mark m=605, exits at 605 open=100.2.
        # Later recovery at 630..900 must NOT re-enter.
        def _c(m: int) -> float:
            if m < 599:
                return 100.0
            if m == 599:
                return 103.0
            if m == 604:
                return 100.5
            return 110.0

        def _o(m: int) -> float:
            if m == 600:
                return 103.0
            if m == 605:
                return 100.2
            return 100.0

        day_df = _day_bars(trade_date.strftime("%Y-%m-%d"), list(range(570, 960)), close_fn=_c, open_fn=_o)
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        _, trades, info = N.simulate(sessions, cost_bps=0.0, loss_stop=True)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["reason"], "loss_stop")
        self.assertEqual(int(trades.iloc[0]["exit_minute"]), 605)
        self.assertAlmostEqual(float(trades.iloc[0]["exit"]), 100.2, places=12)
        self.assertEqual(info["loss_stops"], 1)

    def test_second_no_price_exits(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Enter at 600. Remove bars 620..629 (stale at 630 -> 1st no_price, KEEP)
        # and remove bars 650..659 (stale at 660 -> 2nd no_price, EXIT at 660 open=104.0).
        drop = set(range(620, 630)) | set(range(650, 660))
        minutes = [m for m in range(570, 960) if m not in drop]
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            minutes,
            close_fn=lambda m: 103.0 if m >= 599 else 100.0,
            open_fn=lambda m: 104.0 if m == 660 else (103.0 if m == 600 else 100.0),
        )
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        _, trades, _ = N.simulate(sessions, cost_bps=0.0)
        self.assertEqual(len(trades), 2)              # the rule may re-enter at a later check (690)
        self.assertEqual(int(trades.iloc[1]["entry_minute"]), 690)
        self.assertEqual(trades.iloc[0]["reason"], "no_price")
        self.assertEqual(int(trades.iloc[0]["exit_minute"]), 660)
        self.assertAlmostEqual(float(trades.iloc[0]["exit"]), 104.0, places=12)

    def test_long_short_flip_in_same_bar_and_no_overnight(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Long at 600 (599 close=103 > 101), direct flip to short at 630 (629 close=95 < min(lower=99, vwap)).
        def _c(m: int) -> float:
            if m < 599:
                return 100.0
            if m < 629:
                return 103.0
            return 95.0

        def _o(m: int) -> float:
            if m == 600:
                return 103.0
            if m == 630:
                return 96.0
            if m == 955:
                return 94.0
            return 100.0

        day_df = _day_bars(trade_date.strftime("%Y-%m-%d"), list(range(570, 960)), close_fn=_c, open_fn=_o)
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        daily_ret, trades, _ = N.simulate(sessions, side="long_short", cost_bps=1.0, loss_stop=False)
        self.assertEqual(len(trades), 2)
        t_long, t_short = trades.iloc[0], trades.iloc[1]
        self.assertEqual(t_long["side"], "long")
        self.assertEqual(int(t_long["exit_minute"]), 630)
        self.assertEqual(t_short["side"], "short")
        self.assertEqual(int(t_short["entry_minute"]), 630)
        self.assertEqual(int(t_short["exit_minute"]), 955)
        self.assertEqual(t_short["reason"], "flat_time")

        c = 1.0 / 1e4
        exp_short_net = (96.0 * (1.0 - c) - 94.0 * (1.0 + c)) / 96.0
        self.assertAlmostEqual(float(t_short["net"]), exp_short_net, places=12)
        exp_day = (1.0 + float(t_long["size"]) * float(t_long["net"])) * (
            1.0 + float(t_short["size"]) * exp_short_net
        ) - 1.0
        self.assertAlmostEqual(float(daily_ret.loc[trade_date]), exp_day, places=12)

    def test_control_always_long_1000_to_1555(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        trade_date = pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=1)[0]
        # Flat day (decide() would stay flat), control still buys at 600 and exits at 955.
        day_df = _day_bars(
            trade_date.strftime("%Y-%m-%d"),
            list(range(570, 960)),
            close_fn=lambda m: 100.0,
            open_fn=lambda m: 100.0 if m != 955 else 101.0,
        )
        sessions = N.build_sessions(pd.concat([warm_bars, day_df]))
        _, trades, _ = N.simulate(sessions, cost_bps=0.0, control=True)
        self.assertEqual(len(trades), 1)
        self.assertEqual(int(trades.iloc[0]["entry_minute"]), 600)
        self.assertEqual(int(trades.iloc[0]["exit_minute"]), 955)
        self.assertEqual(trades.iloc[0]["reason"], "flat_time")

    def test_truncating_future_does_not_change_past(self):
        warm_dates, warm_bars = _warmup_bars(15, sigma=0.01)
        d1, d2 = list(pd.bdate_range(warm_dates[-1] + pd.Timedelta(days=1), periods=2))
        day1 = _day_bars(d1.strftime("%Y-%m-%d"), list(range(570, 960)), close_fn=lambda m: 103.0 if m >= 599 else 100.0)
        day2 = _day_bars(d2.strftime("%Y-%m-%d"), list(range(570, 960)), close_fn=lambda m: 150.0 if m >= 599 else 100.0)
        all_sessions = N.build_sessions(pd.concat([warm_bars, day1, day2]))
        r_full, t_full, _ = N.simulate(all_sessions, cost_bps=1.0)
        r_trunc, t_trunc, _ = N.simulate(all_sessions[:-1], cost_bps=1.0)
        pd.testing.assert_series_equal(r_full.iloc[:-1], r_trunc)
        pd.testing.assert_frame_equal(t_full[t_full["date"] <= d1].reset_index(drop=True), t_trunc.reset_index(drop=True))

    def test_verdict_logic(self):
        pos = pd.DataFrame({"gross": [0.001, 0.002]})
        neg = pd.DataFrame({"gross": [-0.001, -0.002]})
        empty = pd.DataFrame(columns=["gross"])
        self.assertTrue(N.verdict(pos, pos, 0.02)["passed"])
        self.assertFalse(N.verdict(neg, pos, 0.02)["passed"])
        self.assertFalse(N.verdict(pos, neg, 0.02)["passed"])
        self.assertFalse(N.verdict(pos, pos, 0.0)["passed"])
        self.assertFalse(N.verdict(empty, pos, 0.02)["passed"])

    def test_runner_log_guard_with_temp_trials_file(self):
        warm_dates, warm_bars = _warmup_bars(16, start_date="2016-01-04", sigma=0.01)
        val_dates, val_bars = _warmup_bars(2, start_date="2020-01-02", sigma=0.01)
        fake_bars = pd.concat([warm_bars, val_bars])

        with tempfile.TemporaryDirectory() as td:
            trials_file = Path(td) / "trials.jsonl"
            report_file = Path(td) / "noise_area.md"
            with (
                patch.object(log_mod, "TRIALS_FILE", trials_file),
                patch.object(R, "REPORT", report_file),
                patch.object(R, "load_minute", return_value=fake_bars),
            ):
                R.main([])
                self.assertFalse(trials_file.exists())
                self.assertTrue(report_file.exists())

                R.main(["--log"])
                lines = [ln for ln in trials_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 1)
                rec = json.loads(lines[0])
                self.assertEqual(rec["strategy"], rule.NAME)
                self.assertEqual(rec["extra"]["kind"], "intraday")

                # Second --log call must skip duplicate strategy name.
                R.main(["--log"])
                lines2 = [ln for ln in trials_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines2), 1)


if __name__ == "__main__":
    unittest.main()
