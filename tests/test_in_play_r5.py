"""Synthetic unit tests for round 5 long + short stocks-in-play model and runner."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from deploy.fetch_in_play import GAP_DAYS
from research import run_in_play_r5 as runner
from research.data.in_play_r5 import load_quotes_r5, scan_minutes
from research.intraday import in_play as IP
from research.intraday import in_play_r5 as R5
from research.intraday.settings import INITIAL_CASH

SMALL_XGB = dict(
    n_estimators=10,
    max_depth=2,
    learning_rate=0.1,
    subsample=1.0,
    colsample_bytree=1.0,
    min_child_weight=1,
    tree_method="hist",
    random_state=0,
    n_jobs=1,
)


def _ny_to_utc_str(date_str: str, minute_of_day: int) -> str:
    h, m = divmod(minute_of_day, 60)
    ts = pd.Timestamp(f"{date_str} {h:02d}:{m:02d}:00", tz="America/New_York")
    return ts.tz_convert("UTC").isoformat()


def _write_minute_month(root: Path, ym: str, rows: list[dict]) -> None:
    m_dir = root / "minute"
    m_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(m_dir / f"{ym}.csv.gz", index=False, compression="gzip")


def _write_daily_shard(root: Path, df: pd.DataFrame, shard: str = "000") -> None:
    d_dir = root / "daily"
    d_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(d_dir / f"{shard}.csv.gz", index=False, compression="gzip")


def _make_r3_rows(months: pd.PeriodIndex, per_month: int = 12, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for m in months:
        bdays = pd.bdate_range(m.to_timestamp(), periods=per_month)
        for k, d in enumerate(bdays):
            records.append(
                {
                    "date": d,
                    "symbol": f"S{k % 4}",
                    "rank": (k % 20) + 1,
                    **{c: float(rng.normal()) for c in IP.FEATURE_COLUMNS if c != "rank"},
                    "entry_0936": 100.0,
                    "entry_0952": 100.0,
                    "exit_price": 101.0,
                    "exit_kind": "flat",
                    "target_0936": 0.01,
                    "target_0952": 0.01,
                }
            )
    return pd.DataFrame(records)


class TestInPlayR5(unittest.TestCase):
    def test_daily_flags_adv20_and_seg_reset(self):
        dates = pd.bdate_range("2020-01-02", periods=25)
        rows = []
        for i, d in enumerate(dates):
            rows.append(
                {
                    "symbol": "AAA",
                    "date": d,
                    "close": 10.0,
                    "volume": float((i + 1) * 1_000_000),  # dv = (i+1)*10M
                    "adj_low": 9.8,
                    "adj_close": 10.0,
                }
            )
        # Add a gap > GAP_DAYS for a new segment of AAA
        gap_start = dates[-1] + pd.Timedelta(days=GAP_DAYS + 5)
        seg2_dates = pd.bdate_range(gap_start, periods=22)
        for d in seg2_dates:
            rows.append(
                {
                    "symbol": "AAA",
                    "date": d,
                    "close": 5.0,
                    "volume": 1_000_000.0,  # dv = 5M
                    "adj_low": 4.9,
                    "adj_close": 5.0,
                }
            )
        daily = pd.DataFrame(rows)
        cal = pd.DatetimeIndex(list(dates) + list(seg2_dates))

        flags = R5.daily_flags(daily, cal)
        # Row 19 (0-indexed) has only 19 prior rows -> NaN
        self.assertTrue(np.isnan(flags.loc[19, "adv20"]))
        # Row 20 uses rows 0..19 -> mean of 1..20 * 10M = 10.5 * 10M = 105M
        self.assertAlmostEqual(float(flags.loc[20, "adv20"]), 105e6)
        # Row 21 uses rows 1..20 -> mean of 2..21 * 10M = 11.5 * 10M = 115M
        self.assertAlmostEqual(float(flags.loc[21, "adv20"]), 115e6)

        # New segment resets rolling window
        seg2_first = 25
        self.assertTrue(np.isnan(flags.loc[seg2_first, "adv20"]))
        self.assertTrue(np.isnan(flags.loc[seg2_first + 19, "adv20"]))
        self.assertAlmostEqual(float(flags.loc[seg2_first + 20, "adv20"]), 5e6)

    def test_daily_flags_rule201_sessions_and_half_day(self):
        # 5 consecutive sessions including a half day (2020-11-27)
        cal = pd.DatetimeIndex(
            ["2020-11-24", "2020-11-25", "2020-11-27", "2020-11-30", "2020-12-01"]
        )
        daily = pd.DataFrame(
            [
                # EXACT 10% drop on 2020-11-25 vs 2020-11-24 -> ssr_prior True on 2020-11-27 (half day)
                {"symbol": "EXACT", "date": cal[0], "close": 100, "volume": 1e6, "adj_low": 95.0, "adj_close": 100.0},
                {"symbol": "EXACT", "date": cal[1], "close": 95, "volume": 1e6, "adj_low": 90.0, "adj_close": 95.0},
                {"symbol": "EXACT", "date": cal[2], "close": 95, "volume": 1e6, "adj_low": 94.0, "adj_close": 95.0},
                # 9.9% drop on 2020-11-27 (half day) -> NOT triggered on 2020-11-30
                {"symbol": "EXACT", "date": cal[3], "close": 95, "volume": 1e6, "adj_low": 85.595, "adj_close": 95.0},
                {"symbol": "EXACT", "date": cal[4], "close": 95, "volume": 1e6, "adj_low": 94.0, "adj_close": 95.0},
                # Missing session between t-2 and t-1 -> ssr_prior True on cal[2]
                {"symbol": "GAP2", "date": cal[0], "close": 100, "volume": 1e6, "adj_low": 99.0, "adj_close": 100.0},
                {"symbol": "GAP2", "date": cal[2], "close": 100, "volume": 1e6, "adj_low": 99.0, "adj_close": 100.0},
                {"symbol": "GAP2", "date": cal[3], "close": 100, "volume": 1e6, "adj_low": 99.0, "adj_close": 100.0},
                # Missing/zero adj_low -> ssr_prior True
                {"symbol": "BADPX", "date": cal[0], "close": 100, "volume": 1e6, "adj_low": 99.0, "adj_close": 100.0},
                {"symbol": "BADPX", "date": cal[1], "close": 100, "volume": 1e6, "adj_low": 0.0, "adj_close": 100.0},
                {"symbol": "BADPX", "date": cal[2], "close": 100, "volume": 1e6, "adj_low": 99.0, "adj_close": 100.0},
            ]
        )
        flags = R5.daily_flags(daily, cal).set_index(["symbol", "date"])

        # EXACT: 10% drop on cal[1] triggers on half day cal[2]; half day cal[2] counts as session for cal[3]
        self.assertTrue(bool(flags.loc[("EXACT", cal[2]), "ssr_prior"]))
        self.assertAlmostEqual(float(flags.loc[("EXACT", cal[2]), "prev_adj_close"]), 95.0)
        # On cal[3], cal[2] low 94.0 > 0.90*95.0=85.5 -> False
        self.assertFalse(bool(flags.loc[("EXACT", cal[3]), "ssr_prior"]))
        # On cal[4], cal[3] low 85.595 > 0.90*95.0=85.5 -> False (9.9% drop)
        self.assertFalse(bool(flags.loc[("EXACT", cal[4]), "ssr_prior"]))

        # GAP2: missing cal[1] -> cal[2] has prev_adj_close NaN and ssr_prior True;
        # cal[3] has prev_ok (cal[2]) but NOT prev2_ok (cal[1] missing) -> ssr_prior True, prev_adj_close=100
        self.assertTrue(np.isnan(flags.loc[("GAP2", cal[2]), "prev_adj_close"]))
        self.assertTrue(bool(flags.loc[("GAP2", cal[2]), "ssr_prior"]))
        self.assertAlmostEqual(float(flags.loc[("GAP2", cal[3]), "prev_adj_close"]), 100.0)
        self.assertTrue(bool(flags.loc[("GAP2", cal[3]), "ssr_prior"]))

        # BADPX: zero adj_low[t-1] -> ssr_prior True
        self.assertTrue(bool(flags.loc[("BADPX", cal[2]), "ssr_prior"]))

    def test_scan_minutes_windows_and_stop_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = "2020-05-04"
            bars = [
                # STOP_NORM: early bars 570, 575 (low 95); late 576 (low 92), 591 (low 91);
                # stop bar 593 with open 108 < stop 110, high 111 -> fills at 110.0
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 570), "open": 100.0, "high": 101.0, "low": 98.0},
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 575), "open": 99.0, "high": 100.0, "low": 95.0},
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 576), "open": 96.0, "high": 97.0, "low": 92.0},
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 591), "open": 94.0, "high": 95.0, "low": 91.0},
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 592), "open": 100.0, "high": 120.0, "low": 90.0},  # ignored
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 593), "open": 108.0, "high": 111.0, "low": 107.0},
                {"symbol": "STOP_NORM", "timestamp": _ny_to_utc_str(d, 600), "open": 120.0, "high": 125.0, "low": 119.0},
                # STOP_GAP: open 115 > stop 110 -> fills at 115.0
                {"symbol": "STOP_GAP", "timestamp": _ny_to_utc_str(d, 570), "open": 100.0, "high": 101.0, "low": 99.0},
                {"symbol": "STOP_GAP", "timestamp": _ny_to_utc_str(d, 610), "open": 115.0, "high": 116.0, "low": 114.0},
                # LATE_ONLY: spike at 955 (15:55) must NOT trigger stop; no early bars -> n_early == 0
                {"symbol": "LATE_ONLY", "timestamp": _ny_to_utc_str(d, 576), "open": 100.0, "high": 101.0, "low": 99.0},
                {"symbol": "LATE_ONLY", "timestamp": _ny_to_utc_str(d, 954), "open": 105.0, "high": 109.99, "low": 104.0},
                {"symbol": "LATE_ONLY", "timestamp": _ny_to_utc_str(d, 955), "open": 120.0, "high": 130.0, "low": 120.0},
            ]
            _write_minute_month(root, "2020-05", bars)

            keys = pd.DataFrame(
                [
                    {"date": pd.Timestamp(d), "symbol": "STOP_NORM", "entry_0952": 100.0, "prev_adj_close": 100.0},
                    {"date": pd.Timestamp(d), "symbol": "STOP_GAP", "entry_0952": 100.0, "prev_adj_close": 100.0},
                    {"date": pd.Timestamp(d), "symbol": "LATE_ONLY", "entry_0952": 100.0, "prev_adj_close": 100.0},
                ],
                index=[5, 6, 7],
            )
            res = scan_minutes(keys, root=root)
            self.assertEqual(list(res.index), [5, 6, 7])

            self.assertEqual(int(res.loc[5, "n_early"]), 2)
            self.assertAlmostEqual(float(res.loc[5, "low_early"]), 95.0)
            self.assertAlmostEqual(float(res.loc[5, "low_late"]), 91.0)
            self.assertAlmostEqual(float(res.loc[5, "stop_minute"]), 593.0)
            self.assertAlmostEqual(float(res.loc[5, "stop_fill"]), 110.0)

            self.assertEqual(int(res.loc[6, "n_early"]), 1)
            self.assertAlmostEqual(float(res.loc[6, "stop_minute"]), 610.0)
            self.assertAlmostEqual(float(res.loc[6, "stop_fill"]), 115.0)

            self.assertEqual(int(res.loc[7, "n_early"]), 0)
            self.assertTrue(np.isnan(res.loc[7, "low_early"]))
            self.assertAlmostEqual(float(res.loc[7, "low_late"]), 99.0)
            self.assertTrue(np.isnan(res.loc[7, "stop_minute"]))
            self.assertTrue(np.isnan(res.loc[7, "stop_fill"]))

    def test_short_ok_and_late_ssr(self):
        base = {
            "half_spread_0936": 4.0,
            "adv20": 25e6,
            "ssr_prior": False,
            "prev_adj_close": 100.0,
            "n_early": 3,
            "low_early": 91.0,
            "low_late": 91.0,
        }
        rows = pd.DataFrame(
            [
                base,
                {**base, "half_spread_0936": np.nan},
                {**base, "adv20": 19.9e6},
                {**base, "adv20": np.nan},
                {**base, "ssr_prior": True},
                {**base, "prev_adj_close": np.nan},
                {**base, "n_early": 0},
                {**base, "low_early": 90.0},
                {**base, "low_late": 90.0},
            ]
        )
        sok = R5.short_ok(rows)
        lssr = R5.late_ssr(rows)
        self.assertEqual(list(sok), [True, False, False, False, False, False, False, False, True])
        self.assertEqual(list(lssr), [False, False, False, False, False, False, False, False, True])

    def test_pick_ls_rules_and_no_entry_lookahead(self):
        d = pd.Timestamp("2020-05-04")
        base = {
            "date": d,
            "rank": 1,
            "entry_0952": np.nan,  # unknown at 09:51 - must not prevent picking
            "half_spread_0936": 4.0,  # c = (1 + 5 + 6)/1e4 = 0.0012
            "adv20": 50e6,
            "ssr_prior": False,
            "prev_adj_close": 100.0,
            "n_early": 6,
            "low_early": 95.0,
            "low_late": 95.0,
        }
        rows = pd.DataFrame(
            [
                {**base, "symbol": "L1"},                                   # pred=+0.005 -> long edge 0.0038
                {**base, "symbol": "S_LATE", "low_late": 89.0},             # pred=-0.010 -> short edge 0.0088, dropped late
                {**base, "symbol": "S1"},                                   # pred=-0.006 -> short edge 0.0048
                {**base, "symbol": "L2"},                                   # pred=+0.004 -> long edge 0.0028
                {**base, "symbol": "S_EXTRA"},                              # pred=-0.003 -> short edge 0.0018 (5th, excluded)
                {**base, "symbol": "LOW_EDGE"},                             # pred=+0.001 -> long edge -0.0002 (below threshold)
                {**base, "symbol": "NO_SHORT", "adv20": 1e6},               # pred=-0.020 -> short disallowed
                {**base, "symbol": "RANK21", "rank": 21},                   # pred=+0.050 -> out of rank
            ]
        )
        preds = pd.Series([0.005, -0.010, -0.006, 0.004, -0.003, 0.001, -0.020, 0.050], index=rows.index)
        picks, late_drops = R5.pick_ls(rows, preds)
        # Top 4 before late drop: S_LATE (0.0088), S1 (0.0048), L1 (0.0038), L2 (0.0028)
        # After dropping S_LATE (no replacement): S1, L1, L2
        self.assertEqual(late_drops, 1)
        self.assertEqual(list(picks["symbol"]), ["S1", "L1", "L2"])
        self.assertEqual(list(picks["side"]), ["short", "long", "long"])

    def test_trade_returns_exact_arithmetic(self):
        d = pd.Timestamp("2020-05-04")
        trades = pd.DataFrame(
            [
                # long flat
                {"date": d, "symbol": "LFLAT", "side": "long", "entry_price": 100.0, "exit_price": 102.0, "exit_kind": "flat", "stop_fill": np.nan, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                # short flat
                {"date": d, "symbol": "SFLAT", "side": "short", "entry_price": 100.0, "exit_price": 98.0, "exit_kind": "flat", "stop_fill": np.nan, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                # short stop (cover at entry cost 10 bp)
                {"date": d, "symbol": "SSTOP", "side": "short", "entry_price": 100.0, "exit_price": 95.0, "exit_kind": "flat", "stop_fill": 110.0, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                # short later_day (cover at entry cost 10 bp)
                {"date": d, "symbol": "SLATER", "side": "short", "entry_price": 100.0, "exit_price": 105.0, "exit_kind": "later_day", "stop_fill": np.nan, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                # short total_loss = -1.0
                {"date": d, "symbol": "SLOSS", "side": "short", "entry_price": 100.0, "exit_price": 0.0, "exit_kind": "total_loss", "stop_fill": np.nan, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                # missing entry_price skipped
                {"date": d, "symbol": "NOENTRY", "side": "long", "entry_price": np.nan, "exit_price": 100.0, "exit_kind": "flat", "stop_fill": np.nan, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
            ]
        )
        out = R5.trade_returns(trades, cost_multiplier=1.0, use_stop=True).set_index("symbol")
        self.assertNotIn("NOENTRY", out.index)

        ce, cx = 10.0 / 1e4, 6.0 / 1e4
        self.assertAlmostEqual(float(out.loc["LFLAT", "ret"]), 102.0 / 100.0 * (1 - cx) / (1 + ce) - 1.0, places=10)
        self.assertAlmostEqual(float(out.loc["SFLAT", "ret"]), (1 - ce) - (98.0 / 100.0) * (1 + cx), places=10)
        self.assertAlmostEqual(float(out.loc["SSTOP", "ret"]), (1 - ce) - (110.0 / 100.0) * (1 + ce), places=10)
        self.assertEqual(out.loc["SSTOP", "exit_reason"], "stop")
        self.assertAlmostEqual(float(out.loc["SLATER", "ret"]), (1 - ce) - (105.0 / 100.0) * (1 + ce), places=10)
        self.assertAlmostEqual(float(out.loc["SLOSS", "ret"]), -1.0, places=10)

        # use_stop=False ignores stop_fill for SSTOP
        no_stop = R5.trade_returns(trades, cost_multiplier=1.0, use_stop=False).set_index("symbol")
        self.assertAlmostEqual(float(no_stop.loc["SSTOP", "ret"]), (1 - ce) - (95.0 / 100.0) * (1 + cx), places=10)
        self.assertEqual(no_stop.loc["SSTOP", "exit_reason"], "flat")

    def test_simulate_ls_floor_and_without_best(self):
        sessions = pd.DatetimeIndex(["2020-05-04", "2020-05-05", "2020-05-06"])
        trades = pd.DataFrame(
            [
                {"date": sessions[0], "symbol": "A", "side": "long", "ret": 0.20, "entry_cost_bps": 6.0, "exit_cost_bps": 6.0},
                {"date": sessions[1], "symbol": "B", "side": "short", "ret": -5.0, "entry_cost_bps": 6.0, "exit_cost_bps": 6.0},
                {"date": sessions[2], "symbol": "C", "side": "long", "ret": 0.50, "entry_cost_bps": 6.0, "exit_cost_bps": 6.0},
            ]
        )
        res = R5.simulate_ls(trades, sessions)
        self.assertAlmostEqual(float(res.daily_returns.iloc[0]), 0.05)
        self.assertAlmostEqual(float(res.daily_returns.iloc[1]), -1.0)
        self.assertAlmostEqual(float(res.daily_returns.iloc[2]), 0.0)
        self.assertAlmostEqual(float(res.equity.iloc[1]), 0.0)
        self.assertAlmostEqual(float(res.equity.iloc[2]), 0.0)

        nb = R5.without_best_ls(trades, sessions, n=1)
        # C (+0.50) is zeroed, A (+0.20) remains
        self.assertAlmostEqual(float(nb.daily_returns.iloc[0]), 0.05)
        self.assertAlmostEqual(float(nb.daily_returns.iloc[1]), -1.0)
        self.assertAlmostEqual(float(nb.daily_returns.iloc[2]), 0.0)
        self.assertEqual(float(nb.trades.loc[nb.trades["symbol"] == "C", "ret"].iloc[0]), 0.0)

    def test_matched_basket_shares_and_stop(self):
        d = pd.Timestamp("2020-05-04")
        sessions = pd.DatetimeIndex([d])
        rows = pd.DataFrame(
            [
                {
                    "date": d, "symbol": "A", "rank": 1,
                    "entry_0952": 100.0, "exit_price": 100.0, "exit_kind": "flat", "stop_fill": 110.0,
                    "half_spread_0936": 4.0, "adv20": 50e6, "ssr_prior": False,
                    "prev_adj_close": 100.0, "n_early": 3, "low_early": 95.0, "low_late": 95.0,
                },
            ]
        )
        res = R5.matched_basket(
            rows, sessions,
            long_share=0.5, short_share=0.25,
            long_costs=(6.0, 6.0), short_costs=(10.0, 6.0),
            mult=1.0,
        )
        c6, c10 = 6.0 / 1e4, 10.0 / 1e4
        exp_long = (1 - c6) / (1 + c6) - 1.0
        exp_short = (1 - c10) - (110.0 / 100.0) * (1 + c10)  # stop applied
        exp_daily = 0.5 * exp_long + 0.25 * exp_short
        self.assertAlmostEqual(float(res.daily_returns.iloc[0]), exp_daily, places=10)
        self.assertAlmostEqual(float(res.equity.iloc[0]), INITIAL_CASH * (1.0 + exp_daily), places=6)

    def test_lookahead_invariance(self):
        d1, d2 = pd.Timestamp("2020-05-04"), pd.Timestamp("2020-05-05")
        base = {
            "rank": 1, "half_spread_0936": 4.0, "adv20": 50e6,
            "ssr_prior": False, "prev_adj_close": 100.0, "n_early": 6,
            "low_early": 95.0, "low_late": 95.0, "entry_0952": 100.0,
        }
        rows = pd.DataFrame(
            [
                {**base, "date": d1, "symbol": "AAA"},
                {**base, "date": d1, "symbol": "BBB"},
                {**base, "date": d2, "symbol": "AAA"},
            ]
        )
        preds = pd.Series([0.01, -0.02, 0.03], index=rows.index)
        p1, _ = R5.pick_ls(rows, preds)

        # Mutate post-09:35 data on d1 (still no late SSR) and d2 completely
        rows2 = rows.copy()
        rows2.loc[rows2["date"] == d1, "low_late"] = 99.0
        rows2.loc[rows2["date"] == d1, "entry_0952"] = 999.0
        rows2.loc[rows2["date"] == d2, "adv20"] = 0.0
        p2, _ = R5.pick_ls(rows2, preds)

        pd.testing.assert_frame_equal(
            p1.loc[p1["date"] == d1].reset_index(drop=True),
            p2.loc[p2["date"] == d1].reset_index(drop=True),
        )

    def test_walk_forward_learns_planted_signal_and_is_causal(self):
        months = pd.period_range("2016-01", "2017-02", freq="M")
        rows = _make_r3_rows(months, per_month=20, seed=42)
        rng = np.random.default_rng(42)
        hs = rng.uniform(1.0, 30.0, size=len(rows))
        rows["half_spread_0936"] = hs
        rows["log_quotes_0936"] = np.log1p(rng.integers(5, 50, size=len(rows)))
        rows[R5.TARGET_COL] = 0.02 - 0.002 * hs + rng.normal(0, 0.001, size=len(rows))

        preds = R5.walk_forward(rows, "2017-01", "2017-02", params=SMALL_XGB, min_train_months=12)
        m_jan = rows["date"].dt.to_period("M") == "2017-01"
        corr = spearmanr(preds.loc[m_jan], rows.loc[m_jan, R5.TARGET_COL]).statistic
        self.assertGreater(float(corr), 0.5)

        # Perturb 2017-01 targets -> 2017-01 predictions must NOT change
        rows_pert = rows.copy()
        rows_pert.loc[m_jan, R5.TARGET_COL] = -0.09
        preds_pert = R5.walk_forward(rows_pert, "2017-01", "2017-01", params=SMALL_XGB, min_train_months=12)
        pd.testing.assert_series_equal(preds.loc[m_jan], preds_pert.loc[m_jan])

    def test_load_quotes_r5_prefers_r4(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            r3 = t / "r3"
            r4 = t / "r4"
            r3.mkdir()
            r4.mkdir()
            pd.DataFrame(
                [{"date": "2020-05-04", "symbol": "AAA", "entry_time": "09:52", "n_quotes": 5, "median_half_spread_bps": 12.0}]
            ).to_csv(r3 / "quotes.csv", index=False)
            pd.DataFrame(
                [{"date": "2020-05-04", "symbol": "AAA", "entry_time": "09:52", "n_quotes": 20, "median_half_spread_bps": 3.0}]
            ).to_csv(r4 / "quotes.csv", index=False)
            merged = load_quotes_r5(r4_root=r4, r3_root=r3)
            self.assertEqual(len(merged), 1)
            self.assertAlmostEqual(float(merged.iloc[0]["median_half_spread_bps"]), 3.0)

    def test_run_picks_no_pct_and_writes_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data_dir = t / "in_play"
            r4_dir = data_dir / "r4"
            cache_dir = t / "cache"
            r4_dir.mkdir(parents=True)

            months = pd.period_range("2016-01", "2017-01", freq="M")
            rows = _make_r3_rows(months, per_month=10, seed=99)
            rows["exit_price"] = 105.0
            rows["target_0952"] = 0.05

            cal_dates = pd.DatetimeIndex(sorted(rows["date"].unique()), name="date")
            cal = pd.DataFrame({"early_close": False}, index=cal_dates)
            rows_file = t / "rows.pkl"
            pd.to_pickle((rows, cal), rows_file)

            daily_df = pd.DataFrame(
                {
                    "symbol": rows["symbol"],
                    "date": rows["date"],
                    "close": 20.0,
                    "volume": 2_000_000.0,
                    "adj_low": 19.5,
                    "adj_close": 20.0,
                }
            ).drop_duplicates(subset=["symbol", "date"])
            _write_daily_shard(data_dir, daily_df)

            q0936 = pd.DataFrame(
                {
                    "date": rows["date"],
                    "symbol": rows["symbol"],
                    "entry_time": "09:36",
                    "n_quotes": 15,
                    "median_half_spread_bps": 4.0,
                }
            ).drop_duplicates(subset=["date", "symbol", "entry_time"])
            q0936.to_csv(r4_dir / "quotes.csv", index=False)
            pd.DataFrame(columns=q0936.columns).to_csv(data_dir / "quotes.csv", index=False)

            buf = io.StringIO()
            with (
                mock.patch.object(IP, "XGB_PARAMS", SMALL_XGB),
                contextlib.redirect_stdout(buf),
            ):
                picks_path = runner.run_picks(
                    data_root=data_dir,
                    r4_root=r4_dir,
                    cache_dir=cache_dir,
                    rows_file=rows_file,
                )

            out = buf.getvalue()
            self.assertNotIn("%", out)
            self.assertTrue(picks_path.exists())
            fetch_path = cache_dir / "picks_to_fetch.csv"
            self.assertTrue(fetch_path.exists())
            picks_df = pd.read_csv(picks_path, dtype={"entry_time": str})
            fetch_df = pd.read_csv(fetch_path, dtype={"entry_time": str})
            self.assertEqual(list(picks_df.columns), ["trial", "date", "symbol", "entry_time"])
            self.assertEqual(len(fetch_df), len(picks_df))
            self.assertGreater(len(picks_df), 0)


if __name__ == "__main__":
    unittest.main()
