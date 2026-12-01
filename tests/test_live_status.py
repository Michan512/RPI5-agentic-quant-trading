"""Tests for live/status.py and Ledger.read_only."""

import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from live.broker.fake import FakeBroker
from live.ledger.db import Ledger
from live.status import build_status, next_run

NY = ZoneInfo("America/New_York")


class _BrokenBroker:
    def account(self):
        raise RuntimeError("network down")

    def positions(self):
        raise RuntimeError("network down")


class LiveStatusTests(unittest.TestCase):
    def _seed_ledger(self, path: Path) -> None:
        l = Ledger(path)
        l.add_cash_flow("2026-11-25", 5000.0, "initial deposit")
        l.record_equity("2026-11-26", 5200.0, 200.0)
        l.record_equity("2026-11-27", 5100.0, 200.0)
        l.start_run("2026-11-27")
        l.save_plan(
            "2026-11-27",
            {"buy_hold_index": {"SPY": 1.0}},
            [{"client_order_id": "20261127-portfolio-SPY-buy", "ticker": "SPY", "side": "buy", "notional": 3000.0}],
            True,
        )
        l.mark_order("20261127-portfolio-SPY-buy", "submitted", "ord-1")
        l.finish_run("2026-11-27", "completed", "rebalanced (turnover capped)")
        l.log_event("2026-11-26", "info", "first", "first event")
        l.log_event("2026-11-27", "warning", "second", "second event")
        l.save_shadow_targets("2026-11-26", {"trend_sma200": {"SPY": 1.0}})
        l.save_shadow_targets("2026-11-27", {"trend_sma200": {"SPY": 1.0}})
        l.close()

    def test_pl_maths_and_read_only(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ledger.db"
            self._seed_ledger(db_path)

            ro = Ledger.read_only(db_path)
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    ro.log_event("2026-11-28", "info", "x", "should fail")

                b = FakeBroker(cash=2000.0)
                b.holdings["SPY"] = 4.0
                b.marks["SPY"] = 760.0  # equity = 2000 + 3040 = 5040

                st = build_status(
                    ro, b,
                    kill_switch=False,
                    heartbeat={"run_date": "2026-11-27", "status": "completed", "written_utc": "2026-11-27T21:45:00+00:00"},
                    approved=[{"strategy": "buy_hold_index", "allocation": 1.0}],
                    shadows=["trend_sma200"],
                    now=datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc),
                    version="live-v6",
                )
                acct = st["account"]
                self.assertEqual(acct["source"], "broker")
                self.assertAlmostEqual(acct["equity"], 5040.0)
                self.assertAlmostEqual(acct["total_pl"], 40.0)
                self.assertAlmostEqual(acct["total_pl_pct"], 40.0 / 5000.0)
                self.assertAlmostEqual(acct["peak_equity"], 5200.0)
                self.assertAlmostEqual(acct["drawdown_pct"], 5040.0 / 5200.0 - 1.0)
                self.assertAlmostEqual(acct["hard_stop_headroom"], 5040.0)
                self.assertAlmostEqual(acct["invested_pct"], 1.0 - 2000.0 / 5040.0)
                self.assertEqual(st["state"]["level"], "ok")
                self.assertTrue(st["state"]["transition_pending"])
                self.assertEqual(st["events"][0]["kind"], "second")
                self.assertEqual(len(st["shadows"]), 1)
                self.assertEqual(st["shadows"][0]["days"], 2)
            finally:
                ro.close()

    def test_status_lights_and_broker_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ledger.db"
            self._seed_ledger(db_path)

            l = Ledger(db_path)
            l.set_flag("paused", True)
            st = build_status(l, FakeBroker(5000.0), kill_switch=False, heartbeat=None,
                              approved=[], shadows=[])
            self.assertEqual(st["state"]["level"], "warn")

            st_kill = build_status(l, FakeBroker(5000.0), kill_switch=True, heartbeat=None,
                                   approved=[], shadows=[])
            self.assertEqual(st_kill["state"]["level"], "bad")

            l.set_flag("disabled", True)
            st_dis = build_status(l, FakeBroker(5000.0), kill_switch=False, heartbeat=None,
                                  approved=[], shadows=[])
            self.assertEqual(st_dis["state"]["level"], "bad")
            l.close()

            # Failed last run + broken broker
            l2 = Ledger(db_path)
            l2.set_flag("paused", False)
            l2.set_flag("disabled", False)
            l2.start_run("2026-11-28")
            l2.finish_run("2026-11-28", "failed", "order_failed")
            st_fail = build_status(l2, _BrokenBroker(), kill_switch=False, heartbeat=None,
                                   approved=[], shadows=[])
            self.assertEqual(st_fail["state"]["level"], "bad")
            self.assertEqual(st_fail["account"]["source"], "ledger")
            self.assertAlmostEqual(st_fail["account"]["equity"], 5100.0)
            self.assertIn("RuntimeError", st_fail["broker_error"])

            # Clear failed run -> broker_error triggers warn
            l2.finish_run("2026-11-28", "completed", "ok")
            st_brk = build_status(l2, _BrokenBroker(), kill_switch=False, heartbeat=None,
                                  approved=[], shadows=[])
            self.assertEqual(st_brk["state"]["level"], "warn")
            l2.close()

    def test_order_enrichment_from_broker(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ledger.db"
            self._seed_ledger(db_path)
            b = FakeBroker(cash=5000.0)
            b.submit_order("SPY", "buy", "20261127-portfolio-SPY-buy", notional=3000.0)
            b.open_session({"SPY": 750.0}, session="2026-11-28")

            ro = Ledger.read_only(db_path)
            try:
                st = build_status(ro, b, kill_switch=False, heartbeat=None, approved=[], shadows=[])
                self.assertEqual(len(st["orders"]), 1)
                o = st["orders"][0]
                self.assertEqual(o["status"], "filled")
                self.assertEqual(o["source"], "broker")
                self.assertAlmostEqual(o["filled_qty"], 4.0)
                self.assertAlmostEqual(o["filled_price"], 750.0)
            finally:
                ro.close()

    def test_next_run_weekends_and_holidays(self):
        fri = datetime(2026, 12, 4, 17, 0, tzinfo=NY)
        nr_fri = next_run(fri)
        self.assertEqual(datetime.fromisoformat(nr_fri["utc"]).astimezone(NY).date().isoformat(), "2026-12-07")
        self.assertTrue(nr_fri["is_trading_day"])

        thanksgiving = datetime(2026, 11, 26, 10, 0, tzinfo=NY)
        nr_tg = next_run(thanksgiving)
        self.assertEqual(datetime.fromisoformat(nr_tg["utc"]).astimezone(NY).date().isoformat(), "2026-11-26")
        self.assertFalse(nr_tg["is_trading_day"])

        tue = datetime(2026, 12, 1, 15, 0, tzinfo=NY)
        nr_tue = next_run(tue)
        self.assertEqual(datetime.fromisoformat(nr_tue["utc"]).astimezone(NY).date().isoformat(), "2026-12-01")
        self.assertTrue(nr_tue["is_trading_day"])

    def test_json_serializable_and_no_secrets(self):
        old = os.environ.get("ALPACA_SECRET_KEY")
        os.environ["ALPACA_SECRET_KEY"] = "SECRET-XYZ"
        try:
            with tempfile.TemporaryDirectory() as td:
                db_path = Path(td) / "ledger.db"
                self._seed_ledger(db_path)
                ro = Ledger.read_only(db_path)
                try:
                    raw = json.dumps(build_status(ro, FakeBroker(5000.0), kill_switch=False,
                                                  heartbeat=None, approved=[], shadows=[]))
                    self.assertNotIn("SECRET-XYZ", raw)
                finally:
                    ro.close()
        finally:
            if old is None:
                os.environ.pop("ALPACA_SECRET_KEY", None)
            else:
                os.environ["ALPACA_SECRET_KEY"] = old


if __name__ == "__main__":
    unittest.main()
