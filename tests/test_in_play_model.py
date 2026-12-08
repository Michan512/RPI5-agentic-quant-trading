"""Synthetic unit tests for round 3 stocks-in-play loader, features, model, and scoring."""

from __future__ import annotations

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from research.data.in_play import (
    load_daily,
    load_opens,
    load_quotes,
    load_top,
    trade_prices,
)
from research.intraday import in_play as IP
from research.intraday.settings import INITIAL_CASH, SLOT_FRACTION
from research import run_in_play_model as runner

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


def _make_daily(symbols: list[str], dates: pd.DatetimeIndex, base_price: float = 100.0) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        for i, d in enumerate(dates):
            px = base_price + 0.5 * i
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "open": px,
                    "high": px + 2.0,
                    "low": px - 2.0,
                    "close": px + 0.5,
                    "volume": 2_000_000.0,
                    "trade_count": 1000.0,
                    "vwap": px + 0.1,
                    "adj_open": px,
                    "adj_high": px + 2.0,
                    "adj_low": px - 2.0,
                    "adj_close": px + 0.5,
                    "adj_volume": 2_000_000.0,
                }
            )
    return pd.DataFrame(rows)


def _make_opens(symbols: list[str], dates: pd.DatetimeIndex, base_price: float = 100.0) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        for i, d in enumerate(dates):
            px = base_price + 0.5 * i
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "open": px + 0.2,
                    "high": px + 1.2,
                    "low": px - 0.8,
                    "close": px + 0.7,
                    "volume": 300_000.0,
                    "trade_count": 200.0,
                    "vwap": px + 0.3,
                }
            )
    return pd.DataFrame(rows)


class TestInPlayModel(unittest.TestCase):
    def test_01_features_are_causal_and_independent_of_minutes(self):
        dates = pd.bdate_range("2020-01-02", periods=28)
        daily = _make_daily(["SPY", "AAA", "BBB"], dates)
        opens = _make_opens(["SPY", "AAA", "BBB"], dates)

        d_target = dates[22]
        top = pd.DataFrame(
            [
                {
                    "date": d_target,
                    "symbol": "AAA",
                    "seg": 0,
                    "rvol": 3.5,
                    "rank": 1,
                    "raw_open": 111.2,
                    "factor": 1.0,
                    "avg_volume": 2_000_000.0,
                    "atr": 4.0,
                },
                {
                    "date": d_target,
                    "symbol": "BBB",
                    "seg": 0,
                    "rvol": 2.0,
                    "rank": 2,
                    "raw_open": 111.2,
                    "factor": 1.0,
                    "avg_volume": 2_000_000.0,
                    "atr": 4.0,
                },
            ]
        )
        prices = pd.DataFrame(
            [
                {"date": d_target, "symbol": "AAA", "open_0936": 112.0, "open_0952": 112.5, "exit_open": 115.0, "exit_minute": 955.0},
                {"date": d_target, "symbol": "BBB", "open_0936": 111.0, "open_0952": 111.5, "exit_open": 113.0, "exit_minute": 955.0},
            ]
        )

        rows1 = IP.build_rows(daily, opens, top, prices, dates)
        self.assertTrue(rows1.columns.is_unique)
        self.assertTrue(np.isfinite(rows1[[c for c in IP.FEATURE_COLUMNS if c != "ret_20"]].to_numpy()).all())

        # Perturb day D's daily bar (keeping close/adj_close ratio) and everything after D.
        daily2 = daily.copy()
        m_d = daily2["date"] == d_target
        for col in ("close", "adj_high", "adj_low", "adj_close", "adj_volume"):
            daily2.loc[m_d, col] *= 1.7
        daily2.loc[m_d, "adj_open"] *= 1.3
        m_after = daily2["date"] > d_target
        for col in ("open", "high", "low", "close", "volume", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"):
            daily2.loc[m_after, col] *= 2.5

        opens2 = opens.copy()
        opens2.loc[opens2["date"] > d_target, ["open", "high", "low", "close", "vwap"]] *= 2.5

        prices2 = prices.copy()
        prices2.loc[prices2["date"] == d_target, "exit_open"] *= 1.2
        prices2.loc[prices2["date"] == d_target, ["open_0936", "open_0952"]] *= 0.9

        rows2 = IP.build_rows(daily2, opens2, top, prices2, dates)

        f1 = rows1[IP.FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        f2 = rows2[IP.FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(f1, f2, rtol=0.0, atol=0.0, equal_nan=True)
        # Minute price change affected entry/exit/targets
        self.assertFalse(np.allclose(rows1["target_0936"], rows2["target_0936"]))

    def test_02_hand_computed_features_across_split(self):
        dates = pd.bdate_range("2020-01-02", periods=25)
        daily = _make_daily(["SPY", "AAA"], dates, base_price=100.0)
        # 2:1 split on day 22: raw prices before day 22 are 2x adjusted prices.
        m_aaa_pre = (daily["symbol"] == "AAA") & (daily["date"] < dates[22])
        for col in ("open", "high", "low", "close"):
            daily.loc[m_aaa_pre, col] = daily.loc[m_aaa_pre, f"adj_{col}"] * 2.0

        d = dates[22]
        opens = _make_opens(["SPY", "AAA"], dates, base_price=100.0)
        # Set AAA's opening bar on day 22 (split-adjusted)
        m_op = (opens["symbol"] == "AAA") & (opens["date"] == d)
        opens.loc[m_op, ["open", "high", "low", "close", "vwap"]] = [120.0, 126.0, 118.0, 124.0, 122.0]

        # Also test high == low -> or_pos == 0.5 on day 23
        d2 = dates[23]
        m_op2 = (opens["symbol"] == "AAA") & (opens["date"] == d2)
        opens.loc[m_op2, ["open", "high", "low", "close", "vwap"]] = [121.0, 121.0, 121.0, 121.0, 121.0]

        top = pd.DataFrame(
            [
                {
                    "date": d,
                    "symbol": "AAA",
                    "seg": 0,
                    "rvol": 2.0,
                    "rank": 1,
                    "raw_open": 120.0,
                    "factor": 1.0,
                    "avg_volume": 2_000_000.0,
                    "atr": 4.0,
                },
                {
                    "date": d2,
                    "symbol": "AAA",
                    "seg": 0,
                    "rvol": 2.0,
                    "rank": 1,
                    "raw_open": 121.0,
                    "factor": 1.0,
                    "avg_volume": 2_000_000.0,
                    "atr": 4.0,
                },
            ]
        )
        prices = pd.DataFrame(
            [
                {"date": d, "symbol": "AAA", "open_0936": 124.5, "open_0952": 125.0, "exit_open": 126.0, "exit_minute": 955.0},
                {"date": d2, "symbol": "AAA", "open_0936": 121.5, "open_0952": 122.0, "exit_open": 123.0, "exit_minute": 955.0},
            ]
        )

        rows = IP.build_rows(daily, opens, top, prices, dates)
        r0 = rows.loc[rows["date"] == d].iloc[0]
        r1 = rows.loc[rows["date"] == d2].iloc[0]

        aaa_d = daily.loc[daily["symbol"] == "AAA"].sort_values("date").reset_index(drop=True)
        prev_adj_close = float(aaa_d.loc[21, "adj_close"])
        c_minus_5 = float(aaa_d.loc[16, "adj_close"])
        max_high_20 = float(aaa_d.loc[2:21, "adj_high"].max())

        self.assertAlmostEqual(float(r0["gap"]), 120.0 / prev_adj_close - 1.0, places=5)
        self.assertAlmostEqual(float(r0["or_pos"]), (124.0 - 118.0) / (126.0 - 118.0), places=5)
        self.assertAlmostEqual(float(r0["gap_atr"]), (120.0 - prev_adj_close) / (4.0 / 1.0), places=5)
        self.assertAlmostEqual(float(r0["ret_5"]), prev_adj_close / c_minus_5 - 1.0, places=5)
        self.assertAlmostEqual(float(r0["dist_high_20"]), prev_adj_close / max_high_20 - 1.0, places=5)
        self.assertAlmostEqual(float(r1["or_pos"]), 0.5, places=5)

    def test_03_history_does_not_cross_segment_gap(self):
        seg0_dates = pd.bdate_range("2020-01-02", periods=25)
        seg1_dates = pd.bdate_range("2020-04-01", periods=5)  # >30 day gap
        all_dates = seg0_dates.append(seg1_dates)

        daily_aaa = _make_daily(["AAA"], all_dates)
        # SPY has continuous dates so session_dates includes seg1_dates[0]
        spy_dates = pd.bdate_range("2020-01-02", "2020-04-10")
        daily_spy = _make_daily(["SPY"], spy_dates)
        daily = pd.concat([daily_aaa, daily_spy], ignore_index=True)

        opens = _make_opens(["SPY", "AAA"], all_dates)
        d_first_seg1 = seg1_dates[0]
        top = pd.DataFrame(
            [
                {
                    "date": d_first_seg1,
                    "symbol": "AAA",
                    "seg": 1,
                    "rvol": 2.0,
                    "rank": 1,
                    "raw_open": 100.0,
                    "factor": 1.0,
                    "avg_volume": 2_000_000.0,
                    "atr": 2.0,
                }
            ]
        )
        prices = pd.DataFrame(
            [{"date": d_first_seg1, "symbol": "AAA", "open_0936": 101.0, "open_0952": 101.5, "exit_open": 102.0, "exit_minute": 955.0}]
        )

        rows = IP.build_rows(daily, opens, top, prices, spy_dates)
        row = rows.iloc[0]
        for col in ("gap", "gap_atr", "ret_1", "ret_5", "ret_20", "dist_high_20", "vol_20"):
            self.assertTrue(np.isnan(row[col]), f"{col} should be NaN across segment gap, got {row[col]}")

    def test_04_exit_rules_flat_later_day_total_loss_and_gap(self):
        d = pd.Timestamp("2020-02-03")
        d_next = pd.Timestamp("2020-02-07")      # 4 days later -> same segment
        d_far = pd.Timestamp("2020-03-20")       # >30 days later -> new segment
        dates = pd.DatetimeIndex([d, d_next, d_far])

        daily = pd.concat(
            [
                _make_daily(["SPY"], dates),
                _make_daily(["FLAT", "LATER", "GAP_LOSS"], pd.DatetimeIndex([d])),
                _make_daily(["LATER"], pd.DatetimeIndex([d_next]), base_price=42.0),
                _make_daily(["GAP_LOSS"], pd.DatetimeIndex([d_far]), base_price=99.0),
                _make_daily(["NO_NEXT"], pd.DatetimeIndex([d])),
            ],
            ignore_index=True,
        )
        opens = _make_opens(["SPY", "FLAT", "LATER", "NO_NEXT", "GAP_LOSS"], pd.DatetimeIndex([d]))
        top = pd.DataFrame(
            [
                {"date": d, "symbol": s, "seg": 0, "rvol": 2.0, "rank": r, "raw_open": 100.0, "factor": 1.0, "avg_volume": 2e6, "atr": 2.0}
                for r, s in enumerate(["FLAT", "LATER", "NO_NEXT", "GAP_LOSS"], 1)
            ]
        )
        prices = pd.DataFrame(
            [
                {"date": d, "symbol": "FLAT", "open_0936": 50.0, "open_0952": 51.0, "exit_open": 55.0, "exit_minute": 955.0},
                {"date": d, "symbol": "LATER", "open_0936": 50.0, "open_0952": 51.0, "exit_open": np.nan, "exit_minute": np.nan},
                {"date": d, "symbol": "NO_NEXT", "open_0936": 50.0, "open_0952": 51.0, "exit_open": np.nan, "exit_minute": np.nan},
                {"date": d, "symbol": "GAP_LOSS", "open_0936": 50.0, "open_0952": 51.0, "exit_open": np.nan, "exit_minute": np.nan},
            ]
        )

        rows = IP.build_rows(daily, opens, top, prices, dates).set_index("symbol")
        self.assertEqual(rows.loc["FLAT", "exit_kind"], "flat")
        self.assertAlmostEqual(float(rows.loc["FLAT", "exit_price"]), 55.0)
        self.assertEqual(rows.loc["LATER", "exit_kind"], "later_day")
        self.assertAlmostEqual(float(rows.loc["LATER", "exit_price"]), 42.0)
        self.assertEqual(rows.loc["NO_NEXT", "exit_kind"], "total_loss")
        self.assertAlmostEqual(float(rows.loc["NO_NEXT", "exit_price"]), 0.0)
        self.assertEqual(rows.loc["GAP_LOSS", "exit_kind"], "total_loss")
        self.assertAlmostEqual(float(rows.loc["GAP_LOSS", "exit_price"]), 0.0)

    def test_05_walk_forward_causality_nan_targets_and_resume(self):
        rng = np.random.default_rng(7)
        months = pd.period_range("2016-01", "2017-03", freq="M")
        records = []
        for m in months:
            for k in range(10):
                rvol = float(rng.uniform(0.5, 3.0))
                row = {
                    "date": m.to_timestamp() + pd.Timedelta(days=k),
                    "symbol": f"S{k}",
                    "rank": k + 1,
                    **{c: float(rng.normal()) for c in IP.FEATURE_COLUMNS},
                    "rvol": rvol,
                    "target_0936": 0.01 * rvol + float(rng.normal(0, 0.002)),
                }
                records.append(row)
        rows = pd.DataFrame(records)
        # Set one target in 2017-01 and one in 2017-02 to NaN: must still be predicted.
        m_jan = rows["date"].dt.to_period("M") == "2017-01"
        rows.loc[rows.index[m_jan][0], "target_0936"] = np.nan

        preds_full = IP.walk_forward(rows, "target_0936", "2017-01", "2017-03", params=SMALL_XGB, min_train_months=12)
        self.assertTrue(np.isfinite(preds_full.loc[rows.index[m_jan][0]]))

        # Perturb 2017-02 and 2017-03 targets -> 2017-01 and 2017-02 predictions must be identical.
        rows_pert = rows.copy()
        rows_pert.loc[rows_pert["date"] >= "2017-02-01", "target_0936"] = -0.09
        preds_pert = IP.walk_forward(rows_pert, "target_0936", "2017-01", "2017-02", params=SMALL_XGB, min_train_months=12)
        m_12 = rows["date"] < "2017-03-01"
        pd.testing.assert_series_equal(preds_full.loc[m_12], preds_pert.loc[m_12])

        # Resume test
        done: dict[str, pd.Series] = {}
        IP.walk_forward(rows, "target_0936", "2017-01", "2017-02", params=SMALL_XGB, min_train_months=12, done=done)
        self.assertEqual(sorted(done.keys()), ["2017-01", "2017-02"])
        preds_resumed = IP.walk_forward(rows, "target_0936", "2017-01", "2017-03", params=SMALL_XGB, min_train_months=12, done=done)
        pd.testing.assert_series_equal(preds_full, preds_resumed)

    def test_06_pick_rules_and_missing_entry_not_replaced(self):
        d = pd.Timestamp("2020-05-01")
        rows = pd.DataFrame(
            [
                {"date": d, "symbol": "OUT_RANK", "rank": 21, "entry_0936": 10.0},
                {"date": d, "symbol": "LOW_PRED", "rank": 1, "entry_0936": 10.0},
                {"date": d, "symbol": "Z_TIE", "rank": 2, "entry_0936": 10.0},
                {"date": d, "symbol": "A_TIE", "rank": 3, "entry_0936": np.nan},  # missing entry, must be kept
                {"date": d, "symbol": "B_MID", "rank": 4, "entry_0936": 10.0},
                {"date": d, "symbol": "C_TOP", "rank": 5, "entry_0936": 10.0},
                {"date": d, "symbol": "D_FIFTH", "rank": 6, "entry_0936": 10.0},
            ]
        )
        preds = pd.Series([0.09, 0.0020, 0.010, 0.010, 0.015, 0.020, 0.005], index=rows.index)
        picked = IP.pick(rows, preds, "entry_0936")
        self.assertEqual(list(picked["symbol"]), ["C_TOP", "B_MID", "A_TIE", "Z_TIE"])

    def test_07_attach_costs_floor_measured_fallback_and_missing(self):
        d = pd.Timestamp("2020-05-01")
        trades = pd.DataFrame(
            [
                {"date": d, "symbol": "WIDE"},
                {"date": d, "symbol": "TIGHT"},
                {"date": d, "symbol": "ZEROQ"},
            ]
        )
        quotes = pd.DataFrame(
            [
                {"date": d, "symbol": "WIDE", "entry_time": "09:36", "n_quotes": 10, "median_half_spread_bps": 12.0},
                {"date": d, "symbol": "TIGHT", "entry_time": "09:36", "n_quotes": 10, "median_half_spread_bps": 2.0},
                {"date": d, "symbol": "ZEROQ", "entry_time": "09:36", "n_quotes": 0, "median_half_spread_bps": np.nan},
            ]
        )
        out = IP.attach_costs(trades, quotes, "09:36").set_index("symbol")
        self.assertAlmostEqual(float(out.loc["WIDE", "entry_cost_bps"]), 13.0)
        self.assertAlmostEqual(float(out.loc["TIGHT", "entry_cost_bps"]), 6.0)
        self.assertAlmostEqual(float(out.loc["ZEROQ", "entry_cost_bps"]), 21.0)
        self.assertTrue(np.allclose(out["exit_cost_bps"], 6.0))

        bad = pd.DataFrame([{"date": d, "symbol": "MISSING"}])
        with self.assertRaises(ValueError):
            IP.attach_costs(bad, quotes, "09:36")

    def test_08_simulate_candidate_basket_and_paid_data_cagr_by_hand(self):
        sessions = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
        trades = pd.DataFrame(
            [
                {"date": sessions[0], "symbol": "A", "entry_price": 100.0, "exit_price": 110.0, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                {"date": sessions[0], "symbol": "B", "entry_price": 50.0, "exit_price": 0.0, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                {"date": sessions[0], "symbol": "MISS", "entry_price": np.nan, "exit_price": 50.0, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
                {"date": sessions[1], "symbol": "C", "entry_price": 100.0, "exit_price": 105.0, "entry_cost_bps": 10.0, "exit_cost_bps": 6.0},
            ]
        )
        res = IP.simulate(trades, sessions, cost_multiplier=1.0)
        r_a = (110.0 / 100.0) * (1 - 0.0006) / (1 + 0.0010) - 1.0
        r_b = -1.0
        r_c = (105.0 / 100.0) * (1 - 0.0006) / (1 + 0.0010) - 1.0
        d0 = SLOT_FRACTION * (r_a + r_b)
        d1 = SLOT_FRACTION * r_c
        self.assertAlmostEqual(float(res.daily_returns.iloc[0]), d0, places=10)
        self.assertAlmostEqual(float(res.daily_returns.iloc[1]), d1, places=10)
        self.assertAlmostEqual(float(res.equity.iloc[1]), INITIAL_CASH * (1 + d0) * (1 + d1), places=6)

        res2 = IP.simulate(trades, sessions, cost_multiplier=2.0)
        r_a2 = (110.0 / 100.0) * (1 - 0.0012) / (1 + 0.0020) - 1.0
        self.assertAlmostEqual(float(res2.daily_returns.iloc[0]), SLOT_FRACTION * (r_a2 + r_b), places=10)

        # candidate_basket by hand
        rows = pd.DataFrame(
            [
                {"date": sessions[0], "symbol": "A", "rank": 1, "entry_0936": 100.0, "exit_price": 110.0},
                {"date": sessions[0], "symbol": "B", "rank": 20, "entry_0936": 100.0, "exit_price": 90.0},
                {"date": sessions[0], "symbol": "C", "rank": 21, "entry_0936": 100.0, "exit_price": 200.0},
                {"date": sessions[0], "symbol": "D", "rank": 5, "entry_0936": np.nan, "exit_price": 200.0},
            ]
        )
        basket = IP.candidate_basket(rows, "entry_0936", sessions, avg_invested=0.5, entry_cost_bps=10.0, exit_cost_bps=6.0)
        net_a = 1.1 * (1 - 0.0006) / (1 + 0.0010) - 1.0
        net_b = 0.9 * (1 - 0.0006) / (1 + 0.0010) - 1.0
        self.assertAlmostEqual(float(basket.daily_returns.iloc[0]), 0.5 * 0.5 * (net_a + net_b), places=10)
        self.assertAlmostEqual(float(basket.daily_returns.iloc[1]), 0.0, places=10)

        # paid_data_cagr by hand
        s2 = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-02-03"])
        fake_res = IP.IntradayResult(
            name="t",
            equity=pd.Series([5000.0, 5000.0, 5000.0], index=s2),
            daily_returns=pd.Series([0.10, 0.0, 0.05], index=s2),
            trades=pd.DataFrame(),
            costs_bps_per_side=0.0,
        )
        eq = ((5000.0 - 99.0) * 1.10 - 99.0) * 1.05
        years = (pd.Timestamp("2021-01-02") - pd.Timestamp("2020-01-02")).days / 365.25
        expected_cagr = (eq / 5000.0) ** (1.0 / years) - 1.0
        self.assertAlmostEqual(IP.paid_data_cagr(fake_res, "2020-01-02", "2021-01-02"), expected_cagr, places=8)

        # Bankrupt -> -1.0
        zero_res = IP.IntradayResult(
            name="z",
            equity=pd.Series([0.0], index=pd.DatetimeIndex(["2020-01-02"])),
            daily_returns=pd.Series([-1.0], index=pd.DatetimeIndex(["2020-01-02"])),
            trades=pd.DataFrame(),
            costs_bps_per_side=0.0,
        )
        self.assertEqual(IP.paid_data_cagr(zero_res, "2020-01-02", "2021-01-02"), -1.0)

    def test_09_trade_prices_est_edt_and_missing_0936(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "minute"
            mdir.mkdir(parents=True)

            # Jan 2023 is EST (UTC-5): 09:36 NY = 14:36Z, 09:52 NY = 14:52Z, 15:55 NY = 20:55Z
            jan = pd.DataFrame(
                [
                    {"symbol": "NA", "timestamp": "2023-01-03T14:36:00Z", "open": 10.0},
                    {"symbol": "NA", "timestamp": "2023-01-03T14:52:00Z", "open": 10.5},
                    {"symbol": "NA", "timestamp": "2023-01-03T20:55:00Z", "open": 11.0},
                    # Missing 09:36 bar, has 09:37 bar instead -> open_0936 must be NaN
                    {"symbol": "MISS", "timestamp": "2023-01-03T14:37:00Z", "open": 20.0},
                    {"symbol": "MISS", "timestamp": "2023-01-03T14:52:00Z", "open": 20.5},
                    {"symbol": "MISS", "timestamp": "2023-01-03T20:57:00Z", "open": 21.0},
                ]
            )
            jan.to_csv(mdir / "2023-01.csv.gz", index=False, compression="gzip")

            # Jul 2023 is EDT (UTC-4): 09:36 NY = 13:36Z, 09:52 NY = 13:52Z, 15:56 NY = 19:56Z
            jul = pd.DataFrame(
                [
                    {"symbol": "AAA", "timestamp": "2023-07-05T13:36:00Z", "open": 30.0},
                    {"symbol": "AAA", "timestamp": "2023-07-05T13:52:00Z", "open": 30.5},
                    {"symbol": "AAA", "timestamp": "2023-07-05T19:56:00Z", "open": 31.0},
                ]
            )
            jul.to_csv(mdir / "2023-07.csv.gz", index=False, compression="gzip")

            # Holdout month must be ignored
            hold = pd.DataFrame([{"symbol": "AAA", "timestamp": "2024-01-02T14:36:00Z", "open": 99.0}])
            hold.to_csv(mdir / "2024-01.csv.gz", index=False, compression="gzip")

            tp = trade_prices(root).set_index(["date", "symbol"])
            self.assertNotIn(pd.Timestamp("2024-01-02"), tp.index.get_level_values(0))
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-01-03"), "NA"), "open_0936"]), 10.0)
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-01-03"), "NA"), "exit_open"]), 11.0)
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-01-03"), "NA"), "exit_minute"]), 955.0)
            self.assertTrue(np.isnan(tp.loc[(pd.Timestamp("2023-01-03"), "MISS"), "open_0936"]))
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-01-03"), "MISS"), "exit_minute"]), 957.0)
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-07-05"), "AAA"), "open_0936"]), 30.0)
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-07-05"), "AAA"), "exit_open"]), 31.0)
            self.assertAlmostEqual(float(tp.loc[(pd.Timestamp("2023-07-05"), "AAA"), "exit_minute"]), 956.0)

    def test_10_picks_command_no_pct_and_no_scoring_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            cache = Path(tmp) / "cache"
            (root / "daily").mkdir(parents=True)
            (root / "open").mkdir(parents=True)
            (root / "minute").mkdir(parents=True)

            dates = pd.bdate_range("2016-01-04", "2017-02-28")
            daily = _make_daily(["SPY", "AAA"], dates)
            daily.to_csv(root / "daily" / "000.csv.gz", index=False, compression="gzip")

            opens = _make_opens(["SPY", "AAA"], dates)
            opens.to_csv(root / "open" / "2016-01.csv.gz", index=False, compression="gzip")

            top = pd.DataFrame(
                [
                    {
                        "date": d,
                        "symbol": "AAA",
                        "seg": 0,
                        "rvol": 2.5,
                        "rank": 1,
                        "raw_open": 100.0,
                        "factor": 1.0,
                        "avg_volume": 2_000_000.0,
                        "atr": 2.0,
                    }
                    for d in dates[20:]
                ]
            )
            top.to_csv(root / "top.csv.gz", index=False, compression="gzip")

            # Minute bars for 2017-01
            m_rows = []
            for d in dates[20:]:
                ts_base = d.tz_localize("America/New_York")
                for mm, px in ((576, 100.0), (592, 100.5), (955, 102.0)):
                    ts_utc = (ts_base + pd.Timedelta(minutes=mm)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                    m_rows.append({"symbol": "AAA", "timestamp": ts_utc, "open": px})
            pd.DataFrame(m_rows).to_csv(root / "minute" / "2017-01.csv.gz", index=False, compression="gzip")

            # Fake SPY minute bars for session_days
            spy_idx = pd.DatetimeIndex(
                [d.tz_localize("America/New_York") + pd.Timedelta(minutes=955) for d in dates],
                name="timestamp",
            )
            spy_bars = pd.DataFrame({"open": 100.0}, index=spy_idx)

            def forbid(*args, **kwargs):
                raise AssertionError("scoring function must not be called during picks")

            buf = io.StringIO()
            with (
                mock.patch.object(runner, "load_minute", return_value=spy_bars),
                mock.patch.object(IP, "XGB_PARAMS", SMALL_XGB),
                mock.patch.object(IP, "simulate", side_effect=forbid),
                mock.patch.object(runner, "rank_ic_by_month", side_effect=forbid),
                mock.patch.object(IP, "prediction_groups", side_effect=forbid),
                contextlib.redirect_stdout(buf),
            ):
                picks_path = runner.run_picks(data_root=root, cache_dir=cache)

            out = buf.getvalue()
            self.assertNotIn("%", out)
            self.assertTrue(picks_path.exists())
            picks_df = pd.read_csv(picks_path)
            self.assertEqual(list(picks_df.columns), ["trial", "date", "symbol", "entry_time"])

    def test_11_planted_signal_learned(self):
        rng = np.random.default_rng(42)
        months = pd.period_range("2016-01", "2017-01", freq="M")
        records = []
        for m in months:
            for k in range(40):
                rvol = float(rng.uniform(-1.0, 2.0))
                records.append(
                    {
                        "date": m.to_timestamp() + pd.Timedelta(days=k % 25),
                        "symbol": f"S{k}",
                        "rank": (k % 20) + 1,
                        **{c: float(rng.normal()) for c in IP.FEATURE_COLUMNS},
                        "rvol": rvol,
                        "target_0936": 0.03 * rvol + float(rng.normal(0, 0.001)),
                    }
                )
        rows = pd.DataFrame(records)
        preds = IP.walk_forward(rows, "target_0936", "2017-01", "2017-01", params=SMALL_XGB, min_train_months=12)
        m_jan = rows["date"].dt.to_period("M") == "2017-01"
        p_jan = preds.loc[m_jan]
        y_jan = rows.loc[m_jan, "target_0936"]
        top_q = y_jan.loc[p_jan >= p_jan.quantile(0.75)].mean()
        self.assertGreater(float(top_q), float(y_jan.mean()))


if __name__ == "__main__":
    unittest.main()
