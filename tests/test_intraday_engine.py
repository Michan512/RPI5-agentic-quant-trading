"""Tests for the intraday backtest engine and the four fixed setups."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday.engine import (
    exposure_matched_hold,
    intraday_hold_returns,
    allocate,
    candidate_trades,
    load_bars,
    run_setup,
    session_days,
    simulate,
    split_days,
    summarize,
    trade_return,
)
from research.intraday.settings import INITIAL_CASH, SLOT_FRACTION
from research.intraday.setups import (
    DayBars,
    GapDownFade,
    IntradayMomentum,
    IntradaySetup,
    OpeningRangeBreakout,
    VWAPReversion,
)

_NY_TZ = "America/New_York"


def _make_day_df(
    date_str: str,
    bars: list[tuple[int, float, float, float, float, float]],
    vwap: list[float] | None = None,
) -> pd.DataFrame:
    """Build a regular-session DataFrame from (minute_of_day, o, h, l, c, vol) tuples."""
    base = pd.Timestamp(date_str)
    ts = pd.DatetimeIndex(
        [(base + pd.Timedelta(minutes=m)).tz_localize(_NY_TZ) for m, *_ in bars],
        name="timestamp",
    )
    data = {
        "open": [b[1] for b in bars],
        "high": [b[2] for b in bars],
        "low": [b[3] for b in bars],
        "close": [b[4] for b in bars],
        "volume": [b[5] for b in bars],
        "vwap": vwap if vwap is not None else [np.nan] * len(bars),
        "trade_count": [10] * len(bars),
    }
    return pd.DataFrame(data, index=ts)


def _full_day_bars(
    open_px: float = 100.0,
    close_px: float = 100.0,
    start_min: int = 570,
    end_min: int = 959,
    vol: float = 1000.0,
) -> list[tuple[int, float, float, float, float, float]]:
    """Build a flat-ish full-day bar list from `start_min` to `end_min` inclusive."""
    out = []
    for m in range(start_min, end_min + 1):
        out.append((m, open_px, max(open_px, close_px), min(open_px, close_px), close_px, vol))
    return out


def _make_random_day_bars(
    rng: np.random.Generator,
    date_str: str,
    gap_pct: float | None = None,
    drop_prob: float = 0.0,
) -> DayBars:
    """Generate a synthetic DayBars with random walk prices and optional gaps/missing bars."""
    all_mins = np.arange(570, 960, dtype=np.int64)
    if drop_prob > 0.0:
        keep = rng.random(len(all_mins)) >= drop_prob
        if not np.any(keep):
            keep[0] = True
        mins = all_mins[keep]
    else:
        mins = all_mins

    prev_close = 100.0 if gap_pct is not None else (None if rng.random() < 0.1 else 100.0)
    start_px = 100.0 * (1.0 + gap_pct) if gap_pct is not None else 100.0

    rets = rng.normal(0.0, 0.0025, size=len(mins))
    closes = start_px * np.cumprod(1.0 + rets)
    opens = np.empty_like(closes)
    opens[0] = start_px
    opens[1:] = closes[:-1]
    spread = np.abs(rng.normal(0.0, 0.001, size=len(mins))) * opens
    highs = np.maximum(opens, closes) + spread
    lows = np.maximum(0.01, np.minimum(opens, closes) - spread)
    vols = rng.integers(100, 5000, size=len(mins)).astype(float)
    vwaps = np.where(rng.random(len(mins)) < 0.2, np.nan, (highs + lows + closes) / 3.0)

    return DayBars(
        times=mins,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        volume=vols,
        vwap=vwaps,
        prev_close=prev_close,
        date=pd.Timestamp(date_str),
    )


def _truncate_day(day: DayBars, k: int) -> DayBars:
    s = k + 1
    return DayBars(
        times=day.times[:s],
        open=day.open[:s],
        high=day.high[:s],
        low=day.low[:s],
        close=day.close[:s],
        volume=day.volume[:s],
        vwap=day.vwap[:s],
        prev_close=day.prev_close,
        date=day.date,
    )


class TestIntradaySetupsAndEngine(unittest.TestCase):
    def _assert_lookahead_contract(self, setup: IntradaySetup, day: DayBars) -> None:
        full = setup.decide(day)
        for k in range(len(day.times)):
            trunc = setup.decide(_truncate_day(day, k))
            if full.entry is not None and full.entry <= k:
                self.assertEqual(trunc.entry, full.entry)
            else:
                self.assertIsNone(trunc.entry)

            if full.exit is not None and full.exit <= k:
                self.assertEqual(trunc.exit, full.exit)
                self.assertEqual(trunc.reason, full.reason)
            elif trunc.entry is not None and (full.exit is None or full.exit > k):
                self.assertIsNone(trunc.exit)

    def test_1_lookahead_contract_all_setups(self) -> None:
        rng = np.random.default_rng(42)
        days: list[DayBars] = []
        for i in range(36):
            gap = -0.03 if i % 3 == 0 else (0.01 if i % 3 == 1 else None)
            drop_prob = 0.08 if i % 2 == 0 else 0.0
            days.append(_make_random_day_bars(rng, f"2020-01-{(i % 28) + 1:02d}", gap, drop_prob))

        setups: list[IntradaySetup] = [
            OpeningRangeBreakout(),
            GapDownFade(),
            VWAPReversion(),
            IntradayMomentum(),
        ]
        for setup in setups:
            for day in days:
                self._assert_lookahead_contract(setup, day)

    def test_2_engine_lookahead_cut_time(self) -> None:
        d1 = _make_day_df("2020-01-02", _full_day_bars(100.0, 100.0))
        d2_bars = _full_day_bars(100.0, 100.0)
        # Trigger ORB at 10:15 (615), fill 10:16 (616), stop at 11:00 (660), fill 11:01 (661)
        d2_bars[615 - 570] = (615, 100.0, 102.0, 100.0, 101.5, 1000.0)
        d2_bars[616 - 570] = (616, 101.6, 101.6, 101.0, 101.0, 1000.0)
        d2_bars[660 - 570] = (660, 100.0, 100.0, 98.5, 98.8, 1000.0)
        d2_bars[661 - 570] = (661, 98.7, 99.0, 98.5, 98.9, 1000.0)
        d2 = _make_day_df("2020-01-03", d2_bars)
        d3_bars = _full_day_bars(100.0, 100.0)
        d3_bars[610 - 570] = (610, 100.0, 102.0, 100.0, 101.5, 1000.0)
        d3 = _make_day_df("2020-01-06", d3_bars)

        full_bars = pd.concat([d1, d2, d3])
        full_cal = session_days(full_bars)
        setup = OpeningRangeBreakout()
        full_cands = candidate_trades(setup, "SPY", full_bars, full_cal)

        # Cut at 15:10 on 2020-01-03 (not an early close, after exit at 11:01)
        cut_ts = pd.Timestamp("2020-01-03 15:10:00", tz=_NY_TZ)
        cut_bars = full_bars[full_bars.index <= cut_ts]
        cut_cal = session_days(cut_bars)
        cut_cands = candidate_trades(setup, "SPY", cut_bars, cut_cal)

        full_before = full_cands[full_cands["exit_time"] < cut_ts].reset_index(drop=True)
        pd.testing.assert_frame_equal(cut_cands, full_before)
        self.assertTrue((cut_cands["date"] <= pd.Timestamp("2020-01-03")).all())

    def test_3_orb_hand_case(self) -> None:
        bars = _full_day_bars(100.0, 100.0)
        # Set range 09:30-09:59 high=101, low=99
        bars[0] = (570, 100.0, 101.0, 99.0, 100.0, 1000.0)
        # 10:15 (615) closes 101.5 -> entry at 615, fill at 616 (10:16) open
        bars[615 - 570] = (615, 100.5, 101.6, 100.4, 101.5, 1000.0)
        bars[616 - 570] = (616, 101.7, 101.8, 101.0, 101.2, 1000.0)
        # 10:30 (630) closes 98.9 -> stop at 630, fill at 631 (10:31) open
        bars[630 - 570] = (630, 99.5, 99.5, 98.8, 98.9, 1000.0)
        bars[631 - 570] = (631, 98.8, 99.0, 98.5, 98.7, 1000.0)

        df = _make_day_df("2020-01-02", bars)
        cal = session_days(df)
        cands = candidate_trades(OpeningRangeBreakout(), "AAPL", df, cal)
        self.assertEqual(len(cands), 1)
        row = cands.iloc[0]
        self.assertEqual(row["entry_time"], pd.Timestamp("2020-01-02 10:16", tz=_NY_TZ))
        self.assertAlmostEqual(row["entry_price"], 101.7)
        self.assertEqual(row["exit_time"], pd.Timestamp("2020-01-02 10:31", tz=_NY_TZ))
        self.assertAlmostEqual(row["exit_price"], 98.8)
        self.assertEqual(row["reason"], "stop")

        # Close above 101 at 15:00 (900) or later -> no entry
        bars_late = _full_day_bars(100.0, 100.0)
        bars_late[0] = (570, 100.0, 101.0, 99.0, 100.0, 1000.0)
        bars_late[900 - 570] = (900, 100.0, 102.0, 100.0, 101.5, 1000.0)
        df_late = _make_day_df("2020-01-02", bars_late)
        self.assertTrue(candidate_trades(OpeningRangeBreakout(), "AAPL", df_late, cal).empty)

    def test_4_gap_fade_hand_case(self) -> None:
        setup = GapDownFade()
        # Day 1 prev_close = 100
        d1 = _make_day_df("2020-01-02", _full_day_bars(100.0, 100.0))
        # Day 2 opens 97.5 (-2.5% gap)
        b2 = _full_day_bars(97.5, 97.5)
        b2[575 - 570] = (575, 97.8, 98.0, 97.5, 97.9, 1000.0)  # 09:35 fill open=97.8
        b2[620 - 570] = (620, 99.8, 100.2, 99.7, 100.1, 1000.0)  # gap filled at 10:20
        b2[621 - 570] = (621, 100.2, 100.3, 100.0, 100.1, 1000.0)  # exit fill 10:21 open=100.2
        d2 = _make_day_df("2020-01-03", b2)
        df = pd.concat([d1, d2])
        cal = session_days(df)

        cands = candidate_trades(setup, "MSFT", df, cal)
        self.assertEqual(len(cands), 1)
        row = cands.iloc[0]
        self.assertEqual(row["entry_time"], pd.Timestamp("2020-01-03 09:35", tz=_NY_TZ))
        self.assertAlmostEqual(row["entry_price"], 97.8)
        self.assertEqual(row["exit_time"], pd.Timestamp("2020-01-03 10:21", tz=_NY_TZ))
        self.assertAlmostEqual(row["exit_price"], 100.2)
        self.assertEqual(row["reason"], "gap_filled")

        # -1.5% gap -> no trade
        day_small_gap = DayBars(
            times=np.arange(570, 960, dtype=np.int64),
            open=np.full(390, 98.5),
            high=np.full(390, 98.6),
            low=np.full(390, 98.4),
            close=np.full(390, 98.5),
            volume=np.full(390, 1000.0),
            vwap=np.full(390, np.nan),
            prev_close=100.0,
            date=pd.Timestamp("2020-01-03"),
        )
        self.assertIsNone(setup.decide(day_small_gap).entry)

        # First bar at 09:31 (571) -> no trade
        day_no_930 = DayBars(
            times=np.arange(571, 960, dtype=np.int64),
            open=np.full(389, 97.0),
            high=np.full(389, 97.1),
            low=np.full(389, 96.9),
            close=np.full(389, 97.0),
            volume=np.full(389, 1000.0),
            vwap=np.full(389, np.nan),
            prev_close=100.0,
            date=pd.Timestamp("2020-01-03"),
        )
        self.assertIsNone(setup.decide(day_no_930).entry)

    def test_5_vwap_reversion_hand_case(self) -> None:
        setup = VWAPReversion()
        # Drop before 10:00 should NOT trigger until 10:00
        bars = _full_day_bars(100.0, 100.0, vol=100.0)
        bars[580 - 570] = (580, 95.0, 95.0, 95.0, 95.0, 100.0)  # 09:40 drop (ignored)
        # 10:05 (605) drops >1% below VWAP (~99.8)
        bars[605 - 570] = (605, 98.0, 98.0, 98.0, 98.0, 100.0)
        bars[606 - 570] = (606, 98.1, 98.2, 98.0, 98.1, 100.0)  # fill open=98.1
        for m in range(607, 620):  # stays below VWAP until the recovery
            bars[m - 570] = (m, 98.1, 98.1, 98.1, 98.1, 100.0)
        # 10:20 (620) recovers >= VWAP (~99.7)
        bars[620 - 570] = (620, 100.5, 100.5, 100.5, 100.5, 100.0)
        bars[621 - 570] = (621, 100.6, 100.6, 100.6, 100.6, 100.0)  # exit open=100.6

        df = _make_day_df("2020-01-02", bars)
        cal = session_days(df)
        cands = candidate_trades(setup, "SPY", df, cal)
        self.assertEqual(len(cands), 1)
        row = cands.iloc[0]
        self.assertEqual(row["entry_time"], pd.Timestamp("2020-01-02 10:06", tz=_NY_TZ))
        self.assertEqual(row["exit_time"], pd.Timestamp("2020-01-02 10:21", tz=_NY_TZ))
        self.assertEqual(row["reason"], "vwap")

        # Stop case: further drop of 1.5% below fill (98.1 * 0.985 = 96.6285)
        bars_stop = _full_day_bars(100.0, 100.0, vol=100.0)
        bars_stop[605 - 570] = (605, 98.0, 98.0, 98.0, 98.0, 100.0)
        bars_stop[606 - 570] = (606, 98.1, 98.1, 98.1, 98.1, 100.0)
        for m in range(607, 610):  # stays below VWAP until the stop
            bars_stop[m - 570] = (m, 98.1, 98.1, 98.1, 98.1, 100.0)
        bars_stop[610 - 570] = (610, 96.5, 96.5, 96.5, 96.5, 100.0)
        bars_stop[611 - 570] = (611, 96.4, 96.4, 96.4, 96.4, 100.0)
        df_stop = _make_day_df("2020-01-02", bars_stop)
        cands_stop = candidate_trades(setup, "SPY", df_stop, cal)
        self.assertEqual(cands_stop.iloc[0]["reason"], "stop")
        self.assertEqual(
            cands_stop.iloc[0]["exit_time"], pd.Timestamp("2020-01-02 10:11", tz=_NY_TZ)
        )

    def test_6_intraday_momentum(self) -> None:
        setup = IntradayMomentum()
        d1 = _make_day_df("2020-01-02", _full_day_bars(100.0, 100.0))
        # Positive return from prev_close (100) to 09:59 (101)
        b2_pos = _full_day_bars(101.0, 101.0)
        b2_pos[930 - 570] = (930, 101.2, 101.3, 101.1, 101.2, 1000.0)  # 15:30 fill
        b2_pos[955 - 570] = (955, 101.8, 101.9, 101.7, 101.8, 1000.0)  # 15:55 forced flat
        d2_pos = _make_day_df("2020-01-03", b2_pos)

        df_pos = pd.concat([d1, d2_pos])
        cal_pos = session_days(df_pos)
        cands = candidate_trades(setup, "QQQ", df_pos, cal_pos)
        self.assertEqual(len(cands), 1)
        row = cands.iloc[0]
        self.assertEqual(row["entry_time"], pd.Timestamp("2020-01-03 15:30", tz=_NY_TZ))
        self.assertAlmostEqual(row["entry_price"], 101.2)
        self.assertEqual(row["exit_time"], pd.Timestamp("2020-01-03 15:55", tz=_NY_TZ))
        self.assertAlmostEqual(row["exit_price"], 101.8)
        self.assertEqual(row["reason"], "forced")

        # Negative return -> no trade
        d2_neg = _make_day_df("2020-01-03", _full_day_bars(99.5, 99.5))
        df_neg = pd.concat([d1, d2_neg])
        cal_neg = session_days(df_neg)
        self.assertTrue(candidate_trades(setup, "QQQ", df_neg, cal_neg).empty)

    def test_7_forced_flat_and_lastbar_and_late_entry_skip(self) -> None:
        setup = OpeningRangeBreakout()
        # Missing 15:55-15:59 -> exits at last bar close with "forced_lastbar"
        bars_short = _full_day_bars(100.0, 100.0, end_min=950)  # ends at 15:50
        bars_short[0] = (570, 100.0, 101.0, 99.0, 100.0, 1000.0)
        bars_short[610 - 570] = (610, 100.0, 102.0, 100.0, 101.5, 1000.0)
        bars_short[-1] = (950, 102.0, 102.5, 102.0, 102.3, 1000.0)
        df_short = _make_day_df("2020-01-02", bars_short)
        # Reference calendar has full day (not early close, e.g. last bar 15:59)
        ref_df = _make_day_df("2020-01-02", _full_day_bars(100.0, 100.0))
        cal = session_days(ref_df)
        cands = candidate_trades(setup, "AAPL", df_short, cal)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands.iloc[0]["reason"], "forced_lastbar")
        self.assertAlmostEqual(cands.iloc[0]["exit_price"], 102.3)

        # Entry whose fill bar is at/after 15:55 is skipped
        setup_late = OpeningRangeBreakout(entry_end=960)
        bars_late_fill = _full_day_bars(100.0, 100.0)
        bars_late_fill[0] = (570, 100.0, 101.0, 99.0, 100.0, 1000.0)
        bars_late_fill[954 - 570] = (954, 100.0, 102.0, 100.0, 101.5, 1000.0)  # fill at 955
        df_late_fill = _make_day_df("2020-01-02", bars_late_fill)
        self.assertTrue(candidate_trades(setup_late, "AAPL", df_late_fill, cal).empty)

    def test_8b_early_close_with_after_hours_bars(self) -> None:
        # Real data has after-hours bars up to 15:59 on a 13:00 close, so the last bar looks like a full day.
        spy = pd.concat([_make_day_df(d, _full_day_bars(100.0, 100.0)) for d in ("2020-11-27", "2020-11-30")])
        cal = session_days(spy)
        self.assertEqual(cal["early_close"].tolist(), [True, False])
        self.assertEqual([d.date for d in split_days(spy, cal)], [pd.Timestamp("2020-11-30")])

    def test_8_early_close_day(self) -> None:
        # Day 1: early close at 12:59 (779), last close = 105.0
        d1_spy = _make_day_df("2020-11-27", _full_day_bars(100.0, 105.0, end_min=779))
        # Day 2: normal day, open = 100.0 (gap down vs 105.0 of -4.76%)
        b2 = _full_day_bars(100.0, 100.0)
        d2_spy = _make_day_df("2020-11-30", b2)
        spy = pd.concat([d1_spy, d2_spy])

        cal = session_days(spy)
        self.assertTrue(bool(cal.loc[pd.Timestamp("2020-11-27"), "early_close"]))
        self.assertFalse(bool(cal.loc[pd.Timestamp("2020-11-30"), "early_close"]))

        # split_days skips early-close day, and next day's prev_close is 105.0
        yielded = list(split_days(spy, cal))
        self.assertEqual(len(yielded), 1)
        self.assertEqual(yielded[0].date, pd.Timestamp("2020-11-30"))
        self.assertAlmostEqual(yielded[0].prev_close, 105.0)

        # GapDownFade should fire on Day 2 (using prev_close 105.0) and NOT on Day 1
        res = run_setup(
            GapDownFade(),
            {"SPY": spy},
            cal,
            ["SPY"],
            "2020-11-27",
            "2020-11-30",
        )
        trades = res["setup"].trades
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["date"], pd.Timestamp("2020-11-30"))
        # Early close day is still in equity index with return 0
        self.assertEqual(len(res["setup"].equity), 2)
        self.assertAlmostEqual(res["setup"].daily_returns.loc[pd.Timestamp("2020-11-27")], 0.0)

    def test_9_allocate(self) -> None:
        d = pd.Timestamp("2020-01-02")
        rows = [
            {"date": d, "symbol": "ZZZ", "entry_time": pd.Timestamp("2020-01-02 10:05", tz=_NY_TZ)},
            {"date": d, "symbol": "CCC", "entry_time": pd.Timestamp("2020-01-02 10:05", tz=_NY_TZ)},
            {"date": d, "symbol": "BBB", "entry_time": pd.Timestamp("2020-01-02 10:05", tz=_NY_TZ)},
            {"date": d, "symbol": "AAA", "entry_time": pd.Timestamp("2020-01-02 10:01", tz=_NY_TZ)},
            {"date": d, "symbol": "DDD", "entry_time": pd.Timestamp("2020-01-02 10:05", tz=_NY_TZ)},
            {"date": d, "symbol": "EEE", "entry_time": pd.Timestamp("2020-01-02 10:10", tz=_NY_TZ)},
        ]
        cands = pd.DataFrame(rows)
        kept = allocate(cands, rank=["CCC", "BBB"], max_slots=4)
        # 10:01 AAA first, then 10:05 ties broken by rank (CCC, BBB), then unranked alphabetically (DDD before ZZZ)
        self.assertEqual(list(kept["symbol"]), ["AAA", "CCC", "BBB", "DDD"])

    def test_10_trade_return_and_costs(self) -> None:
        r1 = trade_return(100.0, 101.0, fee_bps=1.0, slippage_bps=5.0)
        self.assertAlmostEqual(r1, 101.0 / 100.0 * (1.0 - 0.0006) / (1.0 + 0.0006) - 1.0)

        r0 = trade_return(100.0, 100.0, fee_bps=0.0, slippage_bps=0.0)
        self.assertAlmostEqual(r0, 0.0)

        # cost_multiplier=2 uses 12 bp per side
        d = pd.Timestamp("2020-01-02")
        trades = pd.DataFrame(
            [
                {
                    "date": d,
                    "symbol": "SPY",
                    "entry_time": pd.Timestamp("2020-01-02 10:00", tz=_NY_TZ),
                    "entry_price": 100.0,
                    "exit_time": pd.Timestamp("2020-01-02 15:55", tz=_NY_TZ),
                    "exit_price": 101.0,
                    "reason": "forced",
                    "plain_entry_price": 100.0,
                    "plain_exit_price": 101.0,
                }
            ]
        )
        res = simulate(trades, pd.DatetimeIndex([d]), cost_multiplier=2.0)
        self.assertAlmostEqual(res.costs_bps_per_side, 12.0)
        expected = 101.0 / 100.0 * (1.0 - 0.0012) / (1.0 + 0.0012) - 1.0
        self.assertAlmostEqual(float(res.trades["ret"].iloc[0]), expected)

    def test_11_simulate_compounding_and_validation(self) -> None:
        d1 = pd.Timestamp("2020-01-02")
        d2 = pd.Timestamp("2020-01-03")
        sessions = pd.DatetimeIndex([d1, d2])
        trades = pd.DataFrame(
            [
                {
                    "date": d1,
                    "symbol": "A",
                    "entry_time": pd.Timestamp("2020-01-02 10:00", tz=_NY_TZ),
                    "entry_price": 100.0,
                    "exit_time": pd.Timestamp("2020-01-02 15:55", tz=_NY_TZ),
                    "exit_price": 104.0,
                    "reason": "forced",
                    "plain_entry_price": 100.0,
                    "plain_exit_price": 104.0,
                },
                {
                    "date": d2,
                    "symbol": "B",
                    "entry_time": pd.Timestamp("2020-01-03 10:00", tz=_NY_TZ),
                    "entry_price": 100.0,
                    "exit_time": pd.Timestamp("2020-01-03 15:55", tz=_NY_TZ),
                    "exit_price": 96.0,
                    "reason": "forced",
                    "plain_entry_price": 100.0,
                    "plain_exit_price": 96.0,
                },
            ]
        )
        res = simulate(trades, sessions, fee_bps=0.0, slippage_bps=0.0, initial_cash=1000.0)
        # Day 1: +4% * 0.25 = +1% -> 1010.0; Day 2: -4% * 0.25 = -1% -> 999.9
        self.assertAlmostEqual(float(res.equity.iloc[0]), 1000.0 * (1.0 + SLOT_FRACTION * 0.04))
        self.assertAlmostEqual(float(res.equity.iloc[1]), 1010.0 * (1.0 - SLOT_FRACTION * 0.04))

        # > 4 trades on one day -> ValueError
        too_many = pd.concat([trades.iloc[[0]]] * 5, ignore_index=True)
        with self.assertRaises(ValueError):
            simulate(too_many, sessions)

        # Trade date not in sessions_index -> ValueError
        bad_date_trade = trades.iloc[[0]].copy()
        bad_date_trade["date"] = pd.Timestamp("2020-01-10")
        with self.assertRaises(ValueError):
            simulate(bad_date_trade, sessions)

    def test_12_matched_plain_trade_and_dropped(self) -> None:
        d1 = pd.Timestamp("2020-01-02")
        d2 = pd.Timestamp("2020-01-03")
        sessions = pd.DatetimeIndex([d1, d2])
        trades = pd.DataFrame(
            [
                {
                    "date": d1,
                    "symbol": "A",
                    "entry_time": pd.Timestamp("2020-01-02 10:00", tz=_NY_TZ),
                    "entry_price": 102.0,
                    "exit_time": pd.Timestamp("2020-01-02 11:00", tz=_NY_TZ),
                    "exit_price": 103.0,
                    "reason": "vwap",
                    "plain_entry_price": 100.0,
                    "plain_exit_price": 105.0,
                },
                {
                    "date": d2,
                    "symbol": "B",
                    "entry_time": pd.Timestamp("2020-01-03 10:00", tz=_NY_TZ),
                    "entry_price": 50.0,
                    "exit_time": pd.Timestamp("2020-01-03 15:55", tz=_NY_TZ),
                    "exit_price": 51.0,
                    "reason": "forced",
                    "plain_entry_price": np.nan,  # 09:30 missing
                    "plain_exit_price": 51.0,
                },
            ]
        )
        plain_res = simulate(trades, sessions, fee_bps=0.0, slippage_bps=0.0, plain=True)
        self.assertEqual(plain_res.dropped, 1)
        self.assertEqual(len(plain_res.trades), 1)
        self.assertAlmostEqual(float(plain_res.trades["ret"].iloc[0]), 0.05)

    def test_13_summarize_yearly_and_first_day_drawdown(self) -> None:
        d1 = pd.Timestamp("2020-06-01")
        d2 = pd.Timestamp("2021-06-01")
        sessions = pd.DatetimeIndex([d1, d2])
        trades = pd.DataFrame(
            [
                {
                    "date": d1,
                    "symbol": "A",
                    "entry_time": pd.Timestamp("2020-06-01 10:00", tz=_NY_TZ),
                    "entry_price": 100.0,
                    "exit_time": pd.Timestamp("2020-06-01 15:55", tz=_NY_TZ),
                    "exit_price": 80.0,  # -20% trade -> -5% day return from initial_cash
                    "reason": "forced",
                    "plain_entry_price": 100.0,
                    "plain_exit_price": 80.0,
                },
                {
                    "date": d2,
                    "symbol": "A",
                    "entry_time": pd.Timestamp("2021-06-01 10:00", tz=_NY_TZ),
                    "entry_price": 100.0,
                    "exit_time": pd.Timestamp("2021-06-01 15:55", tz=_NY_TZ),
                    "exit_price": 120.0,  # +20% trade -> +5% day return
                    "reason": "forced",
                    "plain_entry_price": 100.0,
                    "plain_exit_price": 120.0,
                },
            ]
        )
        res = simulate(trades, sessions, fee_bps=0.0, slippage_bps=0.0, initial_cash=INITIAL_CASH)
        m = summarize(res, "2020-01-01", "2021-12-31")
        self.assertAlmostEqual(m["max_drawdown"], -0.05)
        self.assertAlmostEqual(m["yearly"][2020], -0.05)
        self.assertAlmostEqual(m["yearly"][2021], 0.05)
        self.assertEqual(m["years_positive"], 1)
        self.assertEqual(m["years_total"], 2)

    def test_14_load_bars_missing_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bars, missing = load_bars(["SPY", "NO_SUCH_SYM"], "2020-01-01", "2020-01-31", minute_dir=Path(tmpdir))
            self.assertEqual(bars, {})
            self.assertEqual(missing, ["SPY", "NO_SUCH_SYM"])


    def test_15_exposure_matched_hold(self) -> None:
        def day(date, open_px, flat_px, start=570):
            bars = _full_day_bars(open_px, open_px, start_min=start)
            for m in range(955, 960):  # 15:55 onwards opens at flat_px
                bars[m - start] = (m, flat_px, flat_px, flat_px, flat_px, 1000.0)
            return _make_day_df(date, bars)

        a = pd.concat([day("2020-01-02", 100.0, 102.0), day("2020-01-03", 100.0, 99.0)])
        b = pd.concat([day("2020-01-02", 50.0, 50.0), day("2020-01-03", 50.0, 51.0, start=571)])
        cal = session_days(a)
        sessions = cal.index

        r_a = intraday_hold_returns(a, cal, 1.0, 5.0)
        self.assertAlmostEqual(r_a.iloc[0], 102 / 100 * (1 - 0.0006) / (1 + 0.0006) - 1)
        self.assertEqual(len(intraday_hold_returns(b, cal, 1.0, 5.0)), 1)  # no 09:30 bar on day 2

        # The setup traded A twice and B once -> weights 2/3 and 1/3; it was 30% invested on average.
        allocated = pd.DataFrame({"date": sessions[[0, 1, 1]], "symbol": ["A", "A", "B"]})
        res = exposure_matched_hold(allocated, {"A": a, "B": b}, cal, sessions, avg_invested=0.3,
                                    fee_bps=0.0, slippage_bps=0.0)
        day1 = 0.3 * ((2 / 3) * 0.02 + (1 / 3) * 0.0)
        day2 = 0.3 * (-0.01)  # B has no 09:30 bar -> A only, weight re-normalised
        self.assertAlmostEqual(res.daily_returns.iloc[0], day1)
        self.assertAlmostEqual(res.daily_returns.iloc[1], day2)
        self.assertAlmostEqual(res.equity.iloc[-1], INITIAL_CASH * (1 + day1) * (1 + day2))

        # It never depends on which days the setup traded, only on which symbols and how often.
        other_days = pd.DataFrame({"date": sessions[[0, 0, 0]], "symbol": ["A", "A", "B"]})
        res2 = exposure_matched_hold(other_days, {"A": a, "B": b}, cal, sessions, avg_invested=0.3,
                                     fee_bps=0.0, slippage_bps=0.0)
        pd.testing.assert_series_equal(res.daily_returns, res2.daily_returns)


if __name__ == "__main__":
    unittest.main()
