"""Tests for profit payouts (live/payout.py, engine integration, study)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from live import payout
from live.broker.alpaca_adapter import PAPER_URL, AlpacaPaperBroker
from live.broker.fake import FakeBroker
from live.notify import summarize_run
from live.payout import DEFAULT_PAYOUT, PayoutSettings

MONTHLY = PayoutSettings(frequency="monthly")   # the mechanism is the same; monthly gives more test days
from live.report import build_report
from live.status import build_status
from research.data import dividends as div_data, splits
from research.run_payout_study import simulate
from tests.live_helpers import make, panel, replay, session


class PayoutUnit(unittest.TestCase):
    def test_decide(self):
        self.assertEqual(payout.decide(4900.0, 5000.0), 0.0)       # below floor
        self.assertEqual(payout.decide(5000.0, 5000.0), 0.0)       # at floor
        self.assertEqual(payout.decide(5019.99, 5000.0), 0.0)      # below min_payout (20)
        self.assertEqual(payout.decide(5020.0, 5000.0), 20.0)
        self.assertEqual(payout.decide(5123.459, 5000.0), 123.45)  # rounded down to cents
        self.assertEqual(
            payout.decide(5500.0, 5000.0, PayoutSettings(enabled=False)),
            0.0,
        )

    def test_floor_and_deposit(self):
        _, _, ledger = make(cash=5000.0)
        self.assertAlmostEqual(payout.floor(ledger), 5000.0)
        payout.record_payout(ledger, "2021-01-29", 100.0)
        self.assertAlmostEqual(payout.floor(ledger), 5000.0)      # payouts do not change floor
        self.assertAlmostEqual(payout.paid_total(ledger), 100.0)
        payout.record_deposit(ledger, "2021-02-01", 1000.0)
        self.assertAlmostEqual(payout.floor(ledger), 6000.0)      # deposits raise floor

    def test_flow_adjusted_history(self):
        # A payout after a peak must not look like a drawdown.
        hist = [("2021-01-28", 5500.0), ("2021-01-29", 5000.0)]
        flows = [("2020-01-01", 5000.0), ("2021-01-29", -500.0)]
        adj = payout.flow_adjusted_history(hist, flows, "2021-02-01")
        self.assertEqual(adj, [5000.0, 5000.0])

        # A deposit after a loss must not hide the drawdown.
        hist2 = [("2021-01-28", 5000.0)]
        flows2 = [("2020-01-01", 5000.0), ("2021-01-29", 1000.0)]
        adj2 = payout.flow_adjusted_history(hist2, flows2, "2021-02-01")
        self.assertEqual(adj2, [6000.0])

    def test_record_withdrawal(self):
        _, _, ledger = make(cash=5000.0)
        payout.record_payout(ledger, "2021-01-29", 250.0)
        flows_before = ledger.cash_flows()
        with self.assertRaises(ValueError):
            payout.record_withdrawal(ledger, "2021-02-02", 300.0)  # more than held
        with self.assertRaises(ValueError):
            payout.record_withdrawal(ledger, "2021-02-02", 0.0)
        payout.record_withdrawal(ledger, "2021-02-02", 150.0)
        self.assertAlmostEqual(payout.held(ledger), 100.0)
        self.assertEqual(ledger.cash_flows(), flows_before)        # no new cash flow

    def test_amount_due(self):
        # Above floor where profit > dividends -> profit
        self.assertEqual(payout.amount_due(5500.0, 100.0, 5000.0, 60.0), (500.0, "profit"))
        # Below floor with dividends 60 and cash 100 -> (60, "dividends")
        self.assertEqual(payout.amount_due(4900.0, 100.0, 5000.0, 60.0), (60.0, "dividends"))
        # Below floor with dividends 60 and cash 0 -> (0, "none") (never sells)
        self.assertEqual(payout.amount_due(4900.0, 0.0, 5000.0, 60.0), (0.0, "none"))
        # Dividends below min_payout -> none
        self.assertEqual(payout.amount_due(4900.0, 100.0, 5000.0, 15.0), (0.0, "none"))
        # pay_dividends=False -> profit only
        no_div = PayoutSettings(pay_dividends=False)
        self.assertEqual(payout.amount_due(4900.0, 100.0, 5000.0, 60.0, no_div), (0.0, "none"))
        self.assertEqual(payout.amount_due(5200.0, 100.0, 5000.0, 60.0, no_div), (200.0, "profit"))
        # disabled -> none
        off = PayoutSettings(enabled=False)
        self.assertEqual(payout.amount_due(5500.0, 100.0, 5000.0, 60.0, off), (0.0, "none"))

    def test_summarize_run_with_payout(self):
        engine, broker, ledger = make(strategy="buy_hold_index", cap_turnover=False)
        session(broker, "2021-01-04")
        res = engine.run("2021-01-04")
        payout.record_payout(ledger, "2021-01-04", 50.0)
        msg = summarize_run(res, ledger.events("2021-01-04"), [])
        self.assertIsNotNone(msg)
        self.assertIn("payout", msg.lower())


class PayoutEngine(unittest.TestCase):
    def test_monthly_payout_lifecycle_and_guards(self):
        # Replay Jan-Apr 2021 with payout disabled first so SPY builds a gain > $20
        # without earlier month-end payouts, then enable payouts before 2021-04-30.
        engine, broker, ledger = make(
            strategy="buy_hold_index",
            cap_turnover=False,
            payout=PayoutSettings(enabled=False),
        )
        replay(engine, broker, "2021-01-04", "2021-04-27")
        engine.payout = MONTHLY

        # Non-month-end days: no payout happens.
        replay(engine, broker, "2021-04-28", "2021-04-29")
        self.assertEqual(payout.payouts(ledger), [])
        self.assertAlmostEqual(payout.held(ledger), 0.0)

        # Month-end day (2021-04-30): payout is decided on that day's close.
        session(broker, "2021-04-30")
        pre_eq, pre_cash = broker.account().equity, broker.account().cash
        self.assertGreater(pre_eq, 5020.0)
        expected_amt = payout.decide(pre_eq, 5000.0)
        self.assertGreater(expected_amt, 150.0)  # > 3% of equity

        # Hard-stop headroom before payout: eq_eff - net_deposits.
        headroom_before = pre_eq - ledger.net_deposits()

        # Payout is recorded once and a sell order planned.
        res = engine.run("2021-04-30")
        self.assertEqual(res.status, "completed")
        plist = payout.payouts(ledger)
        self.assertEqual(len(plist), 1)
        self.assertEqual(plist[0][0], "2021-04-30")
        self.assertAlmostEqual(plist[0][1], expected_amt)
        self.assertAlmostEqual(payout.held(ledger), expected_amt)
        payout_events = [e for e in ledger.events("2021-04-30") if e["kind"] == "payout"]
        self.assertEqual(len(payout_events), 1)

        # Hard-stop maths unchanged by payout.
        eq_eff_after = broker.account().equity - payout.held(ledger)
        headroom_after = eq_eff_after - ledger.net_deposits()
        self.assertAlmostEqual(headroom_after, headroom_before, places=2)

        # Sell order planned for the part of the payout the spare cash doesn't cover.
        orders = ledger.orders_for("2021-04-30")
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["side"], "sell")
        self.assertEqual(orders[0]["ticker"], "SPY")
        spy_close = float(panel()["close"].loc["2021-04-30", "SPY"])
        self.assertAlmostEqual(orders[0]["qty"], (expected_amt - pre_cash) / spy_close, delta=0.01)

        # Running the same day again does not add a second payout.
        res_dup = engine.run("2021-04-30")
        self.assertEqual(res_dup.status, "duplicate")
        self.assertFalse(payout.record_payout(ledger, "2021-04-30", 10.0))
        self.assertEqual(len(payout.payouts(ledger)), 1)

        # Next trading day (2021-05-03): sell fills at open; no drawdown/daily-loss halt!
        session(broker, "2021-05-03")
        res_next = engine.run("2021-05-03")
        self.assertEqual(res_next.status, "completed")
        self.assertFalse(ledger.get_flag("paused"))
        last_eq_day, last_eq_val = ledger.equity_history()[-1]
        self.assertEqual(last_eq_day, "2021-05-03")
        self.assertAlmostEqual(
            last_eq_val,
            broker.account().equity - payout.held(ledger),
            places=2,
        )

        # Report & status include payout fields.
        rep = build_report(ledger, broker, pd.Timestamp("2021-05-03"))
        self.assertIn("Payouts:", rep)
        self.assertIn("held for you to withdraw", rep)
        st = build_status(
            ledger, broker, kill_switch=False, heartbeat=None, approved=[], shadows=[],
        )
        self.assertIn("payout", st)
        self.assertAlmostEqual(st["payout"]["held"], expected_amt, places=2)
        self.assertAlmostEqual(st["payout"]["paid_total"], expected_amt, places=2)

        # Below floor: deposit raises floor above equity -> no payout on 2021-05-28.
        payout.record_deposit(ledger, "2021-05-27", 2000.0)
        session(broker, "2021-05-28")
        engine.run("2021-05-28")
        self.assertEqual(len(payout.payouts(ledger)), 1)

    def test_paused_payout_skips_payout(self):
        engine, broker, ledger = make(
            strategy="buy_hold_index",
            cap_turnover=False,
            payout=PayoutSettings(enabled=False),
        )
        replay(engine, broker, "2021-01-04", "2021-04-29")
        engine.payout = MONTHLY
        ledger.set_flag("payout_paused", True)
        session(broker, "2021-04-30")
        res = engine.run("2021-04-30")
        self.assertEqual(res.status, "completed")
        self.assertEqual(payout.payouts(ledger), [])

    def test_shortfall_warning_does_not_stop_run(self):
        engine, broker, ledger = make(strategy="buy_hold_index", cap_turnover=False)
        session(broker, "2021-01-04")
        engine.run("2021-01-04")
        session(broker, "2021-01-05")
        engine.run("2021-01-05")
        # Pretend $60 is held for payout, but broker cash is ~$25 (invested in SPY). $60 is above the
        # $25 tolerance and below the 3% daily-loss halt, so only the warning path is exercised.
        ledger.set_value("payout_held", 60.0)
        session(broker, "2021-01-06")
        res = engine.run("2021-01-06")
        self.assertEqual(res.status, "completed")
        shortfalls = [e for e in ledger.events("2021-01-06") if e["kind"] == "payout_shortfall"]
        self.assertEqual(len(shortfalls), 1)
        self.assertEqual(shortfalls[0]["level"], "warning")


    def test_payout_during_capped_switch_keeps_trading(self):
        # Regression: a payout on a day the turnover cap binds must not produce holdings above 100%
        # (which failed every later run as "combined portfolio invalid").
        engine, broker, ledger = make(strategy="switcher", payout=PayoutSettings(frequency="monthly", min_payout=1.0))
        replay(engine, broker, "2021-03-01", "2021-04-14")
        self.assertTrue(payout.payouts(ledger), "expected at least one payout in the window")
        self.assertFalse([e for e in ledger.events() if e["kind"] == "invalid_weights"])
        eq_eff = broker.account().equity - payout.held(ledger)
        shy = broker.positions().get("SHY", 0) * panel()["close"].loc["2021-04-14", "SHY"] / eq_eff
        self.assertGreater(shy, 0.95)
        self.assertGreaterEqual(broker.account().cash, payout.held(ledger) - 1.0)

    def test_default_is_yearly_on_last_trading_day(self):
        self.assertEqual(DEFAULT_PAYOUT.frequency, "yearly")
        self.assertTrue(payout.is_payout_day(pd.Timestamp("2021-12-31"), DEFAULT_PAYOUT))
        self.assertTrue(payout.is_payout_day(pd.Timestamp("2022-12-30"), DEFAULT_PAYOUT))   # Dec 31 was a Saturday
        for d in ("2021-12-30", "2021-04-30", "2021-06-30", "2022-01-03"):
            self.assertFalse(payout.is_payout_day(pd.Timestamp(d), DEFAULT_PAYOUT), d)

    def test_simulate_yearly_pays_once_a_year(self):
        dates = pd.bdate_range("2019-01-02", "2021-06-30")
        rising = pd.Series(np.linspace(100.0, 160.0, len(dates)), index=dates)
        res = simulate(rising, rising, dates[0], dates[-1], initial=5000.0, frequency="yearly")
        self.assertEqual([d.year for d, _ in res["payouts"]], [2019, 2020])
        self.assertTrue(all(d.month == 12 for d, _ in res["payouts"]))

class PayoutStudy(unittest.TestCase):
    def test_simulate_rising_and_falling(self):
        dates = pd.bdate_range("2021-01-04", "2021-06-30")
        rising = pd.Series(np.linspace(100.0, 140.0, len(dates)), index=dates)
        res_up = simulate(rising, rising, dates[0], dates[-1], initial=5000.0, min_payout=20.0,
                          frequency="monthly")
        # Pays every month end, including the window's last day (Jan-Jun = 6).
        self.assertEqual(len(res_up["payouts"]), 6)
        # The last payout is taken off the final balance, so it ends at the floor.
        self.assertAlmostEqual(float(res_up["equity"].iloc[-1]), 5000.0, delta=1.0)

        falling = pd.Series(np.linspace(100.0, 70.0, len(dates)), index=dates)
        res_down = simulate(falling, falling, dates[0], dates[-1], initial=5000.0, min_payout=20.0,
                          frequency="monthly")
        self.assertEqual(res_down["payouts"], [])

    def test_simulate_with_dividends_flat_prices(self):
        dates = pd.bdate_range("2019-01-02", "2021-12-31")
        flat = pd.Series(100.0, index=dates)
        ex_dates = pd.to_datetime([
            "2019-03-15", "2019-06-14", "2019-09-20", "2019-12-20",
            "2020-03-20", "2020-06-19", "2020-09-18", "2020-12-18",
            "2021-03-19", "2021-06-18", "2021-09-17", "2021-12-17",
        ])
        divs = pd.DataFrame({"dividend": 0.50, "prev_close": 100.0, "yield": 0.005}, index=ex_dates)

        res_on = simulate(flat, flat, dates[0], dates[-1], initial=5000.0,
                          frequency="yearly", dividends=divs, pay_dividends=True, withholding=0.15)
        self.assertEqual([d.year for d, _ in res_on["payouts"]], [2019, 2020, 2021])
        # Value stays below the $5,000 floor (yields are uninvested and taxed at 15%); no shares sold.
        self.assertLess(float(res_on["equity"].iloc[-1]), 5000.0)
        for (_, amt), y in zip(res_on["payouts"], [2019, 2020, 2021]):
            self.assertAlmostEqual(amt, res_on["dividends_by_year"][y], delta=0.02)

        res_off = simulate(flat, flat, dates[0], dates[-1], initial=5000.0,
                           frequency="yearly", dividends=divs, pay_dividends=False, withholding=0.15)
        self.assertEqual(res_off["payouts"], [])


class DividendPayoutIntegration(unittest.TestCase):
    def test_below_floor_dividend_payout_no_orders(self):
        engine, broker, ledger = make(strategy="buy_hold_index", cap_turnover=False)
        replay(engine, broker, "2021-01-04", "2021-12-30")
        # Raise floor above equity without introducing a fake single-day drawdown.
        payout.record_deposit(ledger, "2020-01-01", 2000.0)
        self.assertLess(broker.account().equity, payout.floor(ledger))

        broker.credit_dividend("2021-06-15", "SPY", 60.0)
        session(broker, "2021-12-31")
        res = engine.run("2021-12-31")
        self.assertEqual(res.status, "completed")
        self.assertEqual(payout.payouts(ledger), [("2021-12-31", 60.0)])
        self.assertEqual(ledger.get_value("payout_last_source"), "dividends")
        self.assertAlmostEqual(payout.held(ledger), 60.0)
        self.assertEqual(ledger.orders_for("2021-12-31"), [])

    def test_below_floor_no_dividends_no_payout(self):
        engine, broker, ledger = make(strategy="buy_hold_index", cap_turnover=False)
        replay(engine, broker, "2021-01-04", "2021-12-30")
        payout.record_deposit(ledger, "2020-01-01", 2000.0)
        session(broker, "2021-12-31")
        res = engine.run("2021-12-31")
        self.assertEqual(res.status, "completed")
        self.assertEqual(payout.payouts(ledger), [])

    def test_broker_dividends_error_logs_warning_and_pays_profit(self):
        engine, broker, ledger = make(strategy="buy_hold_index", cap_turnover=False)
        replay(engine, broker, "2021-01-04", "2021-12-30")
        session(broker, "2021-12-31")
        expected_profit = payout.decide(broker.account().equity, payout.floor(ledger))
        self.assertGreater(expected_profit, 0.0)

        def boom(start, end):
            raise RuntimeError("api down")

        broker.dividends = boom
        res = engine.run("2021-12-31")
        self.assertEqual(res.status, "completed")
        warnings = [e for e in ledger.events("2021-12-31") if e["kind"] == "dividends_unavailable"]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["level"], "warning")
        self.assertEqual(payout.payouts(ledger), [("2021-12-31", expected_profit)])

    def test_profit_year_beats_dividends(self):
        engine, broker, ledger = make(strategy="buy_hold_index", cap_turnover=False)
        replay(engine, broker, "2021-01-04", "2021-12-30")
        broker.credit_dividend("2021-06-15", "SPY", 60.0)
        session(broker, "2021-12-31")
        expected_profit = payout.decide(broker.account().equity, payout.floor(ledger))
        self.assertGreater(expected_profit, 60.0)
        res = engine.run("2021-12-31")
        self.assertEqual(res.status, "completed")
        self.assertEqual(ledger.get_value("payout_last_source"), "profit")
        self.assertEqual(payout.payouts(ledger), [("2021-12-31", expected_profit)])

    def test_fake_broker_save_load_dividends_and_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "broker.json"
            b = FakeBroker(cash=1000.0)
            b.credit_dividend("2021-06-15", "SPY", 25.50)
            b.save(p)
            loaded = FakeBroker.load(p)
            self.assertAlmostEqual(loaded.cash, 1025.50)
            self.assertEqual(loaded.dividends("2021-01-01", "2021-12-31"),
                             [{"date": "2021-06-15", "symbol": "SPY", "net_amount": 25.50}])

            legacy_path = Path(tmp) / "legacy.json"
            legacy_path.write_text(json.dumps({
                "cash": 500.0, "holdings": {}, "orders": {}, "marks": {}, "last_session": None,
            }))
            legacy = FakeBroker.load(legacy_path)
            self.assertEqual(legacy.dividends("2021-01-01", "2021-12-31"), [])

    def test_alpaca_adapter_dividends_pagination(self):
        page1 = [
            {"id": f"id-{i}", "activity_type": "DIV", "date": "2021-06-15", "symbol": "SPY", "net_amount": "1.00"}
            for i in range(100)
        ]
        page2 = [
            {"id": "id-100", "activity_type": "DIV", "date": "2021-09-15", "symbol": "SPY", "net_amount": "20.00"},
            {"id": "id-101", "activity_type": "DIVNRA", "date": "2021-09-15", "symbol": "SPY", "net_amount": "-3.00"},
        ]

        class StubClient:
            _base_url = PAPER_URL

            def __init__(self):
                self.calls = []

            def get(self, path, data):
                self.calls.append((path, dict(data)))
                return page1 if "page_token" not in data else page2

        stub = StubClient()
        broker = AlpacaPaperBroker("key", "secret", client=stub)
        items = broker.dividends("2021-01-01", "2021-12-31")
        self.assertEqual(len(items), 102)
        self.assertEqual(len(stub.calls), 2)
        self.assertNotIn("page_token", stub.calls[0][1])
        self.assertEqual(stub.calls[1][1]["page_token"], "id-99")
        self.assertAlmostEqual(sum(x["net_amount"] for x in items), 117.0)

    def test_dividends_data_load_respects_holdout_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "SPY.csv"
            p.write_text(
                "ex_date,dividend,prev_close,yield\n"
                "2023-12-15,1.50,470.0,0.00319\n"
                "2024-03-15,1.60,510.0,0.00314\n",
                encoding="utf-8",
            )
            df = div_data.load("SPY", div_dir=Path(tmp))
            self.assertEqual(len(df), 1)
            self.assertLessEqual(df.index.max(), splits.LAST_VISIBLE_DATE)


if __name__ == "__main__":
    unittest.main()
