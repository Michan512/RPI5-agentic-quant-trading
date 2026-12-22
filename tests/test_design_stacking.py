import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import gold
from research.design_round import stacking
from shared.universe import etf, ref


def _passing_inputs():
    """Hand-made metric dicts where both V1 and V2 pass all 5 kill tests."""
    all_p = list(stacking.PERIODS)
    market = {p: {"cagr": 0.10, "sharpe": 0.70, "max_drawdown": -0.45} for p in all_p}
    metrics = {}
    for name in (
        "V0", "V0B", "V1", "V2",
        "V1_no_gold", "V2_no_gold",
        "V1_stress", "V2_stress",
        "V1_gold_scaled", "V2_gold_scaled",
    ):
        metrics[name] = {p: {"cagr": 0.12, "sharpe": 0.85, "max_drawdown": -0.35} for p in all_p}
    # Controls slightly weaker than V1 / V2
    for ctrl in ("V0", "V0B"):
        metrics[ctrl]["1973-2005"] = {"cagr": 0.11, "sharpe": 0.75, "max_drawdown": -0.40}
    slot_contrib = {
        v: {
            "gold": {"1973-2005": 0.02, "1981-2005": 0.01},
            "treasury": {"1973-2005": 0.015, "1981-2005": 0.025},
        }
        for v in ("V1", "V2")
    }
    return metrics, slot_contrib, market


def _synthetic_monthly_data(n: int = 24):
    idx = pd.period_range("1972-01", periods=n, freq="M", name="month")
    sp = pd.Series(0.01, index=idx, dtype=float)
    sso = pd.Series(0.02, index=idx, dtype=float)
    bill = pd.Series(0.002, index=idx, dtype=float)
    tr = pd.Series(0.005, index=idx, dtype=float)
    g = pd.Series(0.008, index=idx, dtype=float)
    below = pd.Series(False, index=idx, dtype=bool)
    return {
        "sp_ret": sp,
        "sso_ret": sso,
        "sso_stress_ret": sso - 0.001,
        "bill_ret": bill,
        "treasury_ret": tr,
        "gold_ret": g,
        "sp_below_sma200": below,
    }


class TestDesignStacking(unittest.TestCase):
    def test_bey_from_discount(self):
        d = 0.05
        expected = 365.0 * d / (360.0 - 91.0 * d)
        self.assertAlmostEqual(stacking.bey_from_discount(d), expected, places=12)
        self.assertGreater(stacking.bey_from_discount(0.08), 0.08)

    def test_treasury_month_return_flat_and_rising_yield(self):
        for y in (0.03, 0.06, 0.12):
            expected = (1.0 + y / 2.0) ** (1.0 / 6.0) - 1.0
            self.assertAlmostEqual(stacking.treasury_month_return(y, y), expected, places=12)
        # Rising yield lowers bond return; falling yield raises it.
        flat = stacking.treasury_month_return(0.06, 0.06)
        up = stacking.treasury_month_return(0.06, 0.07)
        down = stacking.treasury_month_return(0.06, 0.05)
        self.assertLess(up, flat)
        self.assertGreater(down, flat)

    def test_synthetic_sso_daily(self):
        idx = pd.date_range("1995-01-02", periods=3, freq="B")
        sp = pd.Series([0.01, -0.02, 0.005], index=idx)
        bill = pd.Series([0.0002, 0.0002, 0.0003], index=idx)
        cost = 0.0163
        got = stacking.synthetic_sso_daily(sp, bill, cost)
        expected = 2.0 * sp - bill - cost / 252.0
        pd.testing.assert_series_equal(got, expected)

    def test_signal_timing_and_gold_extra_lag(self):
        data = _synthetic_monthly_data(24)
        base = stacking.compute_signals(data)

        # Pick month t = 1973-06; decision for month t+1 = 1973-07 must not use data after t.
        t_next = pd.Period("1973-07", "M")
        perturbed = {k: v.copy() for k, v in data.items()}
        for k in ("treasury_ret", "gold_ret", "bill_ret"):
            perturbed[k].loc[perturbed[k].index >= t_next] = -0.50
        perturbed["sp_below_sma200"].loc[perturbed["sp_below_sma200"].index >= t_next] = True
        after = stacking.compute_signals(perturbed)

        self.assertEqual(base["treasury_hold"].loc[t_next], after["treasury_hold"].loc[t_next])
        self.assertEqual(base["gold_hold"].loc[t_next], after["gold_hold"].loc[t_next])
        self.assertEqual(base["brake_on"].loc[t_next], after["brake_on"].loc[t_next])

        # Gold has one extra month lag: changing gold return in month t (1973-06) must NOT affect t+1 (1973-07),
        # whereas changing treasury return in month t MUST be able to affect t+1 (1973-07).
        t = pd.Period("1973-06", "M")
        p_t = {k: v.copy() for k, v in data.items()}
        p_t["gold_ret"].loc[t] = -0.90
        p_t["treasury_ret"].loc[t] = -0.90
        sig_t = stacking.compute_signals(p_t)
        self.assertTrue(bool(sig_t["gold_hold"].loc[t_next]))      # unaffected (extra lag)
        self.assertFalse(bool(sig_t["treasury_hold"].loc[t_next])) # flipped by month t

    def test_brake_switches_leg(self):
        data = _synthetic_monthly_data(4)
        idx = data["sp_ret"].index
        always_on = pd.Series(True, index=idx, dtype=bool)
        brake_off = pd.Series(False, index=idx, dtype=bool)
        brake_on = pd.Series(True, index=idx, dtype=bool)

        r_sso = stacking.simulate_portfolio(
            data, gold_hold=always_on, treasury_hold=always_on, brake_on=brake_off,
            cost_per_side=0.0, gold_fee_per_year=0.0, treasury_fee_per_year=0.0,
            start=str(idx[0]), end=str(idx[-1]),
        )
        r_sp = stacking.simulate_portfolio(
            data, gold_hold=always_on, treasury_hold=always_on, brake_on=brake_on,
            cost_per_side=0.0, gold_fee_per_year=0.0, treasury_fee_per_year=0.0,
            start=str(idx[0]), end=str(idx[-1]),
        )
        # Leg is 50% of portfolio: SSO (0.02) vs S&P (0.01) => 0.005/month difference.
        for m in idx:
            self.assertAlmostEqual(r_sso.loc[m] - r_sp.loc[m], 0.5 * (0.02 - 0.01), places=12)

    def test_costs_on_drifted_weight_changes(self):
        data = _synthetic_monthly_data(3)
        idx = data["sp_ret"].index
        # Zero returns except month 1 gold jumps +100% to make drifted weights explicit.
        for k in ("sp_ret", "sso_ret", "bill_ret", "treasury_ret", "gold_ret"):
            data[k] = pd.Series(0.0, index=idx, dtype=float)
        data["gold_ret"].iloc[0] = 1.0  # gold doubles in month 0

        gold_hold = pd.Series([True, False, False], index=idx, dtype=bool)
        treasury_hold = pd.Series(True, index=idx, dtype=bool)
        brake_on = pd.Series(False, index=idx, dtype=bool)

        r = stacking.simulate_portfolio(
            data, gold_hold=gold_hold, treasury_hold=treasury_hold, brake_on=brake_on,
            cost_per_side=0.0006, gold_fee_per_year=0.0, treasury_fee_per_year=0.0,
            start=str(idx[0]), end=str(idx[-1]),
        )
        # Month 0: start at target (0.5 sso, 0 sp, 0.25 gold, 0.25 tr, 0 bills), no cost.
        self.assertAlmostEqual(r.iloc[0], 0.25 * 1.0, places=12)
        # End of month 0 values: sso=0.5, gold=0.5, tr=0.25 => total=1.25.
        # Drifted weights: sso=0.4, gold=0.4, tr=0.2, bills=0.0.
        # Month 1 target: sso=0.5, gold=0.0, tr=0.25, bills=0.25.
        # Sum |delta w| = |0.5-0.4| + |0-0.4| + |0.25-0.2| + |0.25-0| = 0.80.
        self.assertAlmostEqual(r.iloc[1], -0.0006 * 0.80, places=12)
        # Month 2: zero returns in month 1 => drifted == target => 0 cost.
        self.assertAlmostEqual(r.iloc[2], 0.0, places=12)

    def test_kill_tests_each_fails_alone_and_candidate_order(self):
        # Baseline: both pass => candidate V2
        m, sc, mkt = _passing_inputs()
        res = stacking.evaluate_kill_tests(m, sc, mkt)
        self.assertTrue(res["tests"]["V1"]["passed"])
        self.assertTrue(res["tests"]["V2"]["passed"])
        self.assertEqual(res["candidate"], "V2")

        # V2 fails test 1 => candidate falls back to V1
        m, sc, mkt = _passing_inputs()
        m["V2"]["1990-2005"]["cagr"] = 0.09
        res = stacking.evaluate_kill_tests(m, sc, mkt)
        self.assertFalse(res["tests"]["V2"]["test_1_cagr_beats_market"])
        self.assertTrue(res["tests"]["V2"]["test_2_drawdown"])
        self.assertEqual(res["candidate"], "V1")

        # Test 2 alone (gold-scaled drawdown deeper than market)
        m, sc, mkt = _passing_inputs()
        m["V1_gold_scaled"]["1975-2005"]["max_drawdown"] = -0.50
        res = stacking.evaluate_kill_tests(m, sc, mkt)
        self.assertFalse(res["tests"]["V1"]["test_2_drawdown"])
        self.assertTrue(res["tests"]["V1"]["test_1_cagr_beats_market"])
        self.assertTrue(res["tests"]["V1"]["test_3_filter_adds"])
        self.assertTrue(res["tests"]["V1"]["test_4_cost_stress"])
        self.assertTrue(res["tests"]["V1"]["test_5_slots_and_no_gold"])

        # Test 3 alone (Sharpe not above control)
        m, sc, mkt = _passing_inputs()
        m["V2"]["1973-2005"]["sharpe"] = m["V0B"]["1973-2005"]["sharpe"]
        res = stacking.evaluate_kill_tests(m, sc, mkt)
        self.assertFalse(res["tests"]["V2"]["test_3_filter_adds"])
        self.assertEqual(res["candidate"], "V1")

        # Test 4 alone (stress SSO cost <= market)
        m, sc, mkt = _passing_inputs()
        m["V2_stress"]["1973-2005"]["cagr"] = 0.099
        res = stacking.evaluate_kill_tests(m, sc, mkt)
        self.assertFalse(res["tests"]["V2"]["test_4_cost_stress"])
        self.assertEqual(res["candidate"], "V1")

        # Test 5 alone (gold slot negative, or no_gold <= market)
        m, sc, mkt = _passing_inputs()
        sc["V1"]["gold"]["1981-2005"] = -0.001
        m["V2_no_gold"]["1973-2005"]["cagr"] = 0.09
        res = stacking.evaluate_kill_tests(m, sc, mkt)
        self.assertFalse(res["tests"]["V1"]["test_5_slots_and_no_gold"])
        self.assertFalse(res["tests"]["V2"]["test_5_slots_and_no_gold"])
        self.assertIsNone(res["candidate"])

    def test_gold_loader_trims_after_2005_12(self):
        fake_csv = b"Date,Price\n2005-11,476.6\n2005-12,510.1\n2006-01,549.9\n2020-08,1968.6\n"
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            out_path = gold.download(dest=dest, fetch=lambda _url: fake_csv)
            raw_text = out_path.read_text(encoding="utf-8")
            self.assertNotIn("2006-01", raw_text)
            self.assertNotIn("2020-08", raw_text)
            s = gold.gold_monthly(dest=dest)
            self.assertEqual(s.index.max(), pd.Period("2005-12", "M"))
            self.assertEqual(len(s), 2)
            self.assertAlmostEqual(float(s.loc[pd.Period("2005-12", "M")]), 510.1)

    def test_build_monthly_data_rejects_post_2005(self):
        dates = pd.date_range("2005-12-29", periods=3, freq="B")  # includes 2006-01-02
        close = pd.DataFrame(
            {etf("broad_index"): [100.0, 101.0, 102.0], ref("yield_3m"): 4.0, ref("yield_10y"): 4.5},
            index=dates,
        )
        g = pd.Series([500.0], index=pd.PeriodIndex(["2005-12"], freq="M"))
        with self.assertRaises(ValueError):
            stacking.build_monthly_data(close, g)


if __name__ == "__main__":
    unittest.main()
