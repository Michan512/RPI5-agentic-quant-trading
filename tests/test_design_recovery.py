"""Unit tests for D3 recovery-leverage design stage (synthetic data only, no network)."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french
from research.design_round2 import recovery


def _zipped(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("factors_daily.CSV", text)
    return buf.getvalue()


def _passing_kill_inputs():
    all_five = list(recovery.FRENCH_PERIODS) + [recovery.SP_PERIOD_NAME]
    metrics = {
        v: {
            p: {"cagr": 0.10, "sharpe": 0.50, "max_drawdown": -0.45, "turnover_per_year": 0.50}
            for p in all_five
        }
        for v in ("rule", "market", "C1", "C2", "C3")
    }
    for p in all_five:
        metrics["rule"][p] = {"cagr": 0.12, "sharpe": 0.65, "max_drawdown": -0.40, "turnover_per_year": 0.80}
    metrics["C2"][recovery.FULL_PERIOD_NAME]["sharpe"] = 0.55
    metrics["C3"][recovery.FULL_PERIOD_NAME]["cagr"] = 0.105
    leave_out = {
        "1927-2005": {"passed": True, "cagr_without_best": 0.11, "market_cagr": 0.10},
        "1950-2005": {"passed": True, "cagr_without_best": 0.11, "market_cagr": 0.10},
    }
    stress_cagr = {
        recovery.FULL_PERIOD_NAME: 0.11,
        recovery.RECENT_PERIOD_NAME: 0.11,
    }
    return metrics, 0.0005, 0.0002, 0.01, leave_out, stress_cagr


class TestFrenchDaily(unittest.TestCase):
    def test_parse_daily_factors_trims_divides_and_masks(self):
        text = (
            "Daily Factors test file\r\n"
            "\r\n"
            ",Mkt-RF,SMB,HML,RF\r\n"
            "19260701,   0.09,  -0.25,  -0.27,  0.009\r\n"
            "19260702, -99.99, -999.0,   0.10,  0.010\r\n"
            "20051230,   1.00,   0.20,  -0.10,  0.020\r\n"
            "20060103,   2.00,   0.50,   0.30,  0.015\r\n"
            "\r\n"
            "Copyright 2026\r\n"
        )
        df = french.parse_daily_factors(text)
        self.assertEqual(list(df.columns), ["Mkt-RF", "SMB", "HML", "RF"])
        self.assertEqual(len(df), 3)
        self.assertEqual(df.index.max(), pd.Timestamp("2005-12-30"))
        self.assertAlmostEqual(df.loc[pd.Timestamp("1926-07-01"), "Mkt-RF"], 0.0009, places=12)
        self.assertAlmostEqual(df.loc[pd.Timestamp("1926-07-01"), "RF"], 0.00009, places=12)
        self.assertTrue(np.isnan(df.loc[pd.Timestamp("1926-07-02"), "Mkt-RF"]))
        self.assertTrue(np.isnan(df.loc[pd.Timestamp("1926-07-02"), "SMB"]))
        self.assertAlmostEqual(df.loc[pd.Timestamp("2005-12-30"), "Mkt-RF"], 0.01, places=12)

    def test_download_daily_writes_trimmed_only_and_skips_if_present(self):
        text = (
            "Header\r\n"
            ",Mkt-RF,SMB,HML,RF\r\n"
            "20051229, 0.50, 0.00, 0.00, 0.010\r\n"
            "20051230, 0.60, 0.00, 0.00, 0.010\r\n"
            "20060103, 9.99, 0.00, 0.00, 0.010\r\n"
        )
        blob = _zipped(text)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            # Monthly FILES untouched
            self.assertNotIn(french.DAILY_FACTORS_FILE, french.FILES)
            path = french.download_daily(dest=dest, fetch=lambda _name: blob)
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("2006-01-03", raw)
            self.assertIn("2005-12-30", raw)

            df = french.daily_factors(dest=dest)
            self.assertEqual(len(df), 2)
            self.assertEqual(df.index.max(), pd.Timestamp("2005-12-30"))

            def fail_fetch(_):
                raise AssertionError("should not re-download")

            french.download_daily(dest=dest, fetch=fail_fetch)


class TestArmedLevered(unittest.TestCase):
    def test_arm_recover_new_high_tie_and_shallow_fall(self):
        # 1. Shallow fall (19%): never arms
        dates_s = pd.date_range("1990-01-01", periods=10, freq="B")
        s_shallow = pd.Series([100, 100, 81, 85, 90, 95, 99, 100, 101, 102], index=dates_s, dtype=float)
        armed_s, lev_s = recovery.armed_levered(s_shallow, window=504, threshold=0.80, sma=3)
        self.assertFalse(armed_s.any())
        self.assertFalse(lev_s.any())

        # 2. Fall 25% -> arms; recover above SMA -> levered; tie at high -> disarms; new high -> disarms
        dates = pd.date_range("1990-01-01", periods=10, freq="B")
        vals = [100, 100, 75, 76, 80, 90, 95, 100, 99, 105]
        s = pd.Series(vals, index=dates, dtype=float)
        armed, lev = recovery.armed_levered(s, window=504, threshold=0.80, sma=3)
        # While SMA is NaN (first 2 rows), levered is False
        self.assertFalse(bool(lev.iloc[0]))
        self.assertFalse(bool(lev.iloc[1]))
        # At index 2 (val=75): armed=True, below SMA -> levered=False
        self.assertTrue(bool(armed.iloc[2]))
        self.assertFalse(bool(lev.iloc[2]))
        # At index 5 (val=90): SMA=(76+80+90)/3=82, val>SMA and armed=True -> levered=True
        self.assertTrue(bool(armed.iloc[5]))
        self.assertTrue(bool(lev.iloc[5]))
        # At index 7 (val=100, tie with high 100): d* moves to index 7 -> disarms!
        self.assertFalse(bool(armed.iloc[7]))
        self.assertFalse(bool(lev.iloc[7]))
        # At index 9 (val=105, new high): disarms!
        self.assertFalse(bool(armed.iloc[9]))
        self.assertFalse(bool(lev.iloc[9]))

    def test_tail_equivalence(self):
        rng = np.random.default_rng(42)
        n = 1000
        dates = pd.date_range("1990-01-01", periods=n, freq="B")
        rets = rng.normal(0.0003, 0.015, size=n)
        idx = pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates, dtype=float)

        window, sma = 504, 200
        armed_full, lev_full = recovery.armed_levered(idx, window=window, threshold=0.80, sma=sma)
        tail = idx.iloc[-(window + sma):]
        armed_tail, lev_tail = recovery.armed_levered(tail, window=window, threshold=0.80, sma=sma)

        self.assertEqual(bool(armed_full.iloc[-1]), bool(armed_tail.iloc[-1]))
        self.assertEqual(bool(lev_full.iloc[-1]), bool(lev_tail.iloc[-1]))


class TestWeeklyAndSimulator(unittest.TestCase):
    def test_weekly_decision_applies_next_day_no_lookahead(self):
        # Mon..Fri week 1, Mon..Fri week 2
        dates = pd.date_range("1995-01-02", periods=10, freq="B")  # 1995-01-02 is Mon, 01-06 is Fri
        sig = pd.Series(False, index=dates, dtype=bool)
        sig.iloc[2] = True   # Wednesday of week 1 -> ignored by weekly decision
        tgt1 = recovery.weekly_target_leverage(sig, lev=1.5, base=1.0)
        self.assertTrue((tgt1 == 1.0).all())

        sig.iloc[4] = True   # Friday of week 1 -> applies from Monday of week 2 (idx 5)
        tgt2 = recovery.weekly_target_leverage(sig, lev=1.5, base=1.0)
        self.assertTrue((tgt2.iloc[:5] == 1.0).all())
        self.assertTrue((tgt2.iloc[5:] == 1.5).all())

    def test_simulate_constant_m_and_drift_cost_hand_calc(self):
        dates = pd.date_range("1995-01-02", periods=4, freq="B")
        m = pd.Series([0.01, 0.01, 0.0, 0.0], index=dates, dtype=float)
        rf = pd.Series(0.0, index=dates, dtype=float)
        tgt = pd.Series(1.5, index=dates, dtype=float)
        reb = np.array([False, True, False, True])

        # Day 0: start at (0.5, 0.5), no cost -> r0=0.01, r1=0.02 -> net = 0.015
        # Drifted after day 0: v0=0.505, v1=0.510, tot=1.015 -> w0=0.505/1.015, w1=0.510/1.015
        # Day 1 (rebalance to 0.5/0.5): gross_turn = |0.5-w0| + |0.5-w1| = 2*(0.510/1.015 - 0.5)
        # Cost = 0.0006 * gross_turn; gross = 0.015; net = 0.015 - cost.
        res = recovery.simulate(m, rf, tgt, cost_c=0.0, cost_per_side=0.0006, rebalance_mask=reb)
        self.assertAlmostEqual(res["returns"].iloc[0], 0.015, places=12)
        expected_turn1 = abs(0.5 - 0.505 / 1.015) + abs(0.5 - 0.510 / 1.015)
        self.assertAlmostEqual(res["returns"].iloc[1], 0.015 - 0.0006 * expected_turn1, places=12)
        self.assertAlmostEqual(res["turnover"].iloc[1], expected_turn1 * 0.5, places=12)

    def test_calendar_day_cost_accrual_across_weekend(self):
        # Friday 1995-01-06 -> Monday 1995-01-09 (3 calendar days) -> Tuesday 1995-01-10 (1 day)
        dates = pd.DatetimeIndex(["1995-01-06", "1995-01-09", "1995-01-10"])
        m = pd.Series(0.0, index=dates, dtype=float)
        rf = pd.Series(0.0, index=dates, dtype=float)
        tgt = pd.Series(1.5, index=dates, dtype=float)
        c = 0.036525  # exactly 0.0001 per calendar day
        res = recovery.simulate(m, rf, tgt, cost_c=c, cost_per_side=0.0, rebalance_mask=np.zeros(3, dtype=bool))
        # Day 0: dt=0 -> 0.0
        # Day 1 (Mon): dt=3 -> 2x sleeve earns -0.0003, at 50% weight -> -0.00015
        # Day 2 (Tue): dt=1 -> 2x sleeve earns -0.0001, drifted slightly above 0.5/0.5
        self.assertAlmostEqual(res["returns"].iloc[0], 0.0, places=12)
        self.assertAlmostEqual(res["returns"].iloc[1], -0.5 * 0.0003, places=12)
        self.assertAlmostEqual(res["returns"].iloc[2], -(0.49985 / 0.99985) * 0.0001, places=12)

    def test_stress_cost_series_accepted(self):
        dates = pd.DatetimeIndex(["1989-12-29", "1990-01-02"])
        sc = recovery.stress_cost_series(dates)
        self.assertAlmostEqual(sc.iloc[0], recovery.SSO_COST_PER_YEAR + recovery.STRESS_ADD_PRE_1990)
        self.assertAlmostEqual(sc.iloc[1], recovery.SSO_COST_PER_YEAR + recovery.STRESS_ADD_FROM_1990)
        m = pd.Series(0.0, index=dates)
        rf = pd.Series(0.0, index=dates)
        res = recovery.simulate(m, rf, 1.5, cost_c=sc, cost_per_side=0.0)
        self.assertLess(res["returns"].iloc[1], 0.0)


class TestEpisodesNullAndKillTests(unittest.TestCase):
    def test_extract_episodes(self):
        dates = pd.date_range("1995-01-02", periods=7, freq="B")
        lev = pd.Series([False, True, True, False, True, False, True], index=dates)
        rule = pd.Series([0.0, 0.02, 0.03, 0.0, -0.01, 0.0, 0.05], index=dates)
        mkt = pd.Series([0.0, 0.01, 0.01, 0.0, 0.0, 0.0, 0.02], index=dates)
        eps = recovery.extract_episodes(lev, rule, mkt)
        self.assertEqual(len(eps), 3)
        self.assertEqual(eps[0]["days"], 2)
        self.assertAlmostEqual(eps[0]["mkt_return"], 1.01 * 1.01 - 1.0, places=12)
        self.assertAlmostEqual(eps[0]["rule_return"], 1.02 * 1.03 - 1.0, places=12)
        self.assertAlmostEqual(eps[0]["excess"], eps[0]["rule_return"] - eps[0]["mkt_return"], places=12)

    def test_null_reproducible_non_overlapping_and_weekly_matches_daily(self):
        rng = np.random.default_rng(7)
        dates = pd.date_range("1990-01-01", periods=100, freq="B")
        m = pd.Series(rng.normal(0.0005, 0.01, size=len(dates)), index=dates)
        rf = pd.Series(0.0001, index=dates)
        sig = pd.Series(False, index=dates)
        sig.iloc[5:15] = True
        sig.iloc[40:55] = True
        tl = recovery.weekly_target_leverage(sig)

        # Weekly-collapsed CAGR matches daily simulate() CAGR
        sim = recovery.simulate(m, rf, tl, recovery.SSO_COST_PER_YEAR, cost_per_side=recovery.COST_PER_SIDE)
        daily_cagr = recovery.compute_metrics(sim["returns"], rf)["cagr"]
        applied = recovery.applied_decision_mask(dates)
        segs = recovery._week_segments(dates, applied)
        dt = np.zeros(len(dates))
        dt[1:] = (dates[1:] - dates[:-1]).days
        r2x = 2.0 * m.to_numpy() - rf.to_numpy() - recovery.SSO_COST_PER_YEAR * dt / 365.25
        r0_w = np.array([np.prod(1.0 + m.to_numpy()[s : e + 1]) - 1.0 for s, e in segs])
        r1_w = np.array([np.prod(1.0 + r2x[s : e + 1]) - 1.0 for s, e in segs])
        lev_w = np.array([bool(tl.iloc[s] > 1.0) for s, _ in segs])
        years = (dates[-1] - dates[0]).days / 365.25
        wk_cagr = recovery._weekly_cagr(r0_w, r1_w, lev_w, years, recovery.COST_PER_SIDE)
        # The weekly null charges a switch cost on the week's end value, the daily simulator on its first day:
        # equal up to cost x week return (~1e-6 in CAGR), far below any kill-test margin.
        self.assertAlmostEqual(daily_cagr, wk_cagr, delta=2e-5)

        # Reproducible null
        n1 = recovery.random_placement_null(m, rf, tl, n_draws=50, seed=20261222)
        n2 = recovery.random_placement_null(m, rf, tl, n_draws=50, seed=20261222)
        np.testing.assert_array_equal(n1["draws"], n2["draws"])

        # Non-overlapping with >= 1 unlevered week gap
        rng_p = np.random.default_rng(123)
        for _ in range(50):
            mask = recovery.place_runs([3, 2, 4], 20, rng_p)
            self.assertEqual(int(mask.sum()), 9)
            lens = recovery._episode_lengths_bool(mask)
            self.assertEqual(sorted(lens), [2, 3, 4])

    def test_each_kill_test_fails_alone(self):
        # Baseline passes all 7
        base = _passing_kill_inputs()
        res = recovery.evaluate_kill_tests(*base)
        self.assertTrue(res["tests"]["passed"])
        self.assertEqual(res["candidate"], "D3")

        keys = [
            "test_1_cagr_beats_market",
            "test_2_drawdown",
            "test_3_pieces_add",
            "test_4_null_p90",
            "test_5_leave_best_out",
            "test_6_cost_stress",
            "test_7_turnover",
        ]

        # Test 1 alone
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        m["rule"][recovery.SP_PERIOD_NAME]["cagr"] = 0.09
        r = recovery.evaluate_kill_tests(m, er, ec, p90, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_1_cagr_beats_market"])
        self.assertIsNone(r["candidate"])

        # Test 2 alone
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        m["rule"]["1950-1979"]["max_drawdown"] = -0.50
        r = recovery.evaluate_kill_tests(m, er, ec, p90, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_2_drawdown"])

        # Test 3 alone (mean excess per levered day <= C2)
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        r = recovery.evaluate_kill_tests(m, 0.0001, 0.0002, p90, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_3_pieces_add"])

        # Test 4 alone
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        r = recovery.evaluate_kill_tests(m, er, ec, 0.05, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_4_null_p90"])

        # Test 5 alone
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        lo["1950-2005"]["passed"] = False
        r = recovery.evaluate_kill_tests(m, er, ec, p90, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_5_leave_best_out"])

        # Test 6 alone
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        sc[recovery.RECENT_PERIOD_NAME] = 0.09
        r = recovery.evaluate_kill_tests(m, er, ec, p90, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_6_cost_stress"])

        # Test 7 alone
        m, er, ec, p90, lo, sc = _passing_kill_inputs()
        m["rule"][recovery.FULL_PERIOD_NAME]["turnover_per_year"] = 3.01
        r = recovery.evaluate_kill_tests(m, er, ec, p90, lo, sc)
        self.assertEqual([k for k in keys if not r["tests"][k]], ["test_7_turnover"])


if __name__ == "__main__":
    unittest.main()
