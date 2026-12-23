"""Offline tests for live/intraday using synthetic bars and FakeMarketBroker."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

from live.intraday.broker import intraday_broker
from live.intraday.engine import IntradayEngine
from live.intraday.fake import FakeClock, FakeMarketBroker, SimulatedCrash
from live.intraday.ledger import IntradayLedger
from live.intraday.market import FULL_CLOSE_MINUTE
from live.intraday.report import build_report
from live.intraday.run import CRASH_ALERT_EVERY_S, DryRunIntradayBroker, crash_alert_due, file_lock
from shared.noise_area import CHECKS, FLAT_MINUTE, OPEN_MINUTE, SYMBOL, Session, decide, profile

REPO = Path(__file__).resolve().parents[1]


def _make_session(
    prices: np.ndarray,
    open_m: int = OPEN_MINUTE,
    close_m: int = FULL_CLOSE_MINUTE,
    volume: float = 1000.0,
) -> Session:
    n = close_m - open_m
    assert len(prices) == n
    mins = np.arange(open_m, close_m, dtype=int)
    opens = prices.astype(float)
    closes = np.roll(opens, -1)
    closes[-1] = opens[-1]
    highs = np.maximum(opens, closes) + 0.01
    lows = np.minimum(opens, closes) - 0.01
    vols = np.full(n, volume, dtype=float)
    return Session(mins, opens, highs, lows, closes, vols)


def _trading_dates(start: date, count: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _base_history(n_days: int = 16, base: float = 100.0) -> tuple[dict[str, Session], list[str]]:
    days = _trading_dates(date(2025, 1, 2), n_days)
    sessions: dict[str, Session] = {}
    n_min = FULL_CLOSE_MINUTE - OPEN_MINUTE
    for i, d in enumerate(days):
        start_px = base + (i % 2) * 0.2
        wave = 0.1 * np.sin(np.linspace(0, 2 * np.pi, n_min))
        sessions[d] = _make_session(start_px + wave)
    return sessions, days


def _timer_minutes() -> list[int]:
    return list(range(9 * 60 + 35, 16 * 60, 5)) + [15 * 60 + 56, 15 * 60 + 57, 15 * 60 + 58, 15 * 60 + 59]


def _make_engine(
    sessions: dict[str, Session],
    day: str,
    minute: int = 9 * 60 + 35,
    cash: float = 5000.0,
    cost_bps: float = 0.0,
    calendar: dict[str, tuple[int, int]] | None = None,
    kill_path: Path | None = None,
    ledger: IntradayLedger | None = None,
):
    clock = FakeClock()
    clock.set_ny(day, minute)
    broker = FakeMarketBroker(sessions, clock, cash=cash, cost_bps=cost_bps, calendar=calendar)
    led = ledger or IntradayLedger(":memory:")
    notes: list[str] = []
    eng = IntradayEngine(
        broker=broker,
        market=broker,
        ledger=led,
        clock=clock,
        sleep=clock.sleep,
        kill_switch_path=kill_path,
        notify=lambda m: (notes.append(m), True)[1],
    )
    return eng, broker, led, clock, notes


def _ramp_day(open_px: float = 100.0, peak_px: float = 103.0, drop_after: int | None = None) -> Session:
    """Ramps up from 09:30 to peak, optionally dropping back down after `drop_after` minutes."""
    n = FULL_CLOSE_MINUTE - OPEN_MINUTE
    t = np.linspace(0, 1, n)
    px = open_px + (peak_px - open_px) * t
    if drop_after is not None:
        k = drop_after - OPEN_MINUTE
        px[k:] = open_px - 0.5
    return _make_session(px)


def _replay_day(eng: IntradayEngine, clock: FakeClock, day: str) -> None:
    for m in _timer_minutes():
        clock.set_ny(day, m)
        eng.tick()


class IntradayReplayAndParity(unittest.TestCase):
    def test_full_day_replay_opens_closes_ends_flat(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, clock, notes = _make_engine(sessions, trade_day, cost_bps=1.0)
        _replay_day(eng, clock, trade_day)

        orders = ledger.orders_for(trade_day)
        self.assertGreaterEqual(len(orders), 2)
        self.assertEqual(orders[0]["side"], "buy")
        self.assertEqual(orders[-1]["side"], "sell")
        self.assertEqual(orders[-1]["reason"], "flat_time")
        self.assertEqual(broker.positions(), {})
        day_row = ledger.get_day(trade_day)
        self.assertIsNotNone(day_row["end_equity"])
        self.assertTrue(any("summary" in n for n in notes))
        rep = build_report(ledger, days=30)
        self.assertIn(trade_day, rep)

    def test_parity_with_shared_decide_over_three_days(self):
        sessions, hist_days = _base_history(16)
        trade_days = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 3)
        sessions[trade_days[0]] = _ramp_day(100.0, 103.5)
        sessions[trade_days[1]] = _ramp_day(100.2, 104.0, drop_after=12 * 60 + 15)
        sessions[trade_days[2]] = _ramp_day(100.0, 103.0)

        eng, broker, ledger, clock, _notes = _make_engine(sessions, trade_days[0], cost_bps=0.0)
        for td in trade_days:
            # Expected entries/exits computed directly from shared.noise_area.decide.
            prev_days = sorted(d for d in sessions if d < td)
            profiles = [profile(sessions[d]) for d in prev_days]
            profiles = [p for p in profiles if p is not None]
            prev_close = float(sessions[prev_days[-1]].close[-1])
            s_td = sessions[td]

            expected_events: list[tuple[int, str, float]] = []
            holding = False
            for t in CHECKS:
                sub = Session(
                    s_td.minute[s_td.minute < t],
                    s_td.open[s_td.minute < t],
                    s_td.high[s_td.minute < t],
                    s_td.low[s_td.minute < t],
                    s_td.close[s_td.minute < t],
                    s_td.volume[s_td.minute < t],
                )
                d = decide(sub, prev_close, profiles, t)
                idx = int(np.searchsorted(s_td.minute, t, side="left"))
                fill_px = float(s_td.open[idx])
                if d.signal == "long" and not holding:
                    expected_events.append((t, "buy", fill_px))
                    holding = True
                elif d.signal == "flat" and holding:
                    expected_events.append((t, "sell", fill_px))
                    holding = False
            if holding:
                idx = int(np.searchsorted(s_td.minute, FLAT_MINUTE, side="left"))
                expected_events.append((FLAT_MINUTE, "sell", float(s_td.open[idx])))

            _replay_day(eng, clock, td)
            actual = [(o["minute"], o["side"], o["filled_price"]) for o in ledger.orders_for(td)]
            self.assertEqual(len(actual), len(expected_events), f"day {td}: {actual} vs {expected_events}")
            for (am, aside, apx), (em, eside, epx) in zip(actual, expected_events):
                self.assertEqual((am, aside), (em, eside), f"day {td}")
                self.assertAlmostEqual(apx, epx, places=6, msg=f"day {td}")


class IntradayGuardsAndFailures(unittest.TestCase):
    def test_skipped_times_holidays_and_early_close_send_no_entry(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        early_end = 13 * 60
        sessions[trade_day] = _make_session(np.linspace(100.0, 104.0, early_end - OPEN_MINUTE), close_m=early_end)
        cal = {d: (OPEN_MINUTE, FULL_CLOSE_MINUTE) for d in hist_days}
        cal[trade_day] = (OPEN_MINUTE, early_end)

        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=9 * 60 + 25, calendar=cal)
        self.assertEqual(eng.tick().status, "skipped")
        # Holiday check (date absent from calendar).
        clock.set_ny("2025-12-25", 10 * 60)
        self.assertEqual(eng.tick().status, "skipped")
        # Early-close day: never enter.
        for m in range(9 * 60 + 35, early_end, 5):
            clock.set_ny(trade_day, m)
            eng.tick()
        self.assertEqual(ledger.orders_for(trade_day), [])

    def test_same_tick_twice_sends_one_order(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        r1 = eng.tick()
        self.assertEqual(len(r1.orders), 1)
        clock.set_ny(trade_day, 10 * 60)
        r2 = eng.tick()
        self.assertEqual(r2.orders, [])
        self.assertEqual(len(ledger.orders_for(trade_day)), 1)

    def test_crash_after_acceptance_no_duplicate(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        broker.fail_on_submit(1, "crash")
        with self.assertRaises(SimulatedCrash):
            eng.tick()
        # Re-run same minute: should reconcile the accepted order, never submit a duplicate.
        clock.set_ny(trade_day, 10 * 60)
        eng.tick()
        orders = ledger.orders_for(trade_day)
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["status"], "filled")

    def test_timeout_before_and_after_acceptance(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)

        # Timeout before acceptance: retry succeeds with same cid.
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        broker.fail_on_submit(1, "timeout_before")
        r = eng.tick()
        self.assertEqual(len(r.orders), 1)
        self.assertEqual(ledger.orders_for(trade_day)[0]["status"], "filled")

        # Timeout after acceptance: lookup finds it and marks submitted/filled without duplicate.
        eng2, broker2, ledger2, _clock2, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        broker2.fail_on_submit(1, "timeout_after")
        r2 = eng2.tick()
        self.assertEqual(len(r2.orders), 1)
        self.assertEqual(len(broker2.orders), 1)
        self.assertEqual(ledger2.orders_for(trade_day)[0]["status"], "filled")

    def test_rejection_records_error_and_notifies(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, _clock, notes = _make_engine(sessions, trade_day, minute=10 * 60)
        broker.fail_on_submit(1, "reject")
        eng.tick()
        self.assertEqual(ledger.orders_for(trade_day)[0]["status"], "rejected")
        self.assertTrue(any(e["kind"] == "order_rejected" for e in ledger.events_for(trade_day)))
        self.assertTrue(any("rejected" in n for n in notes))

    def test_partial_fill_canceled_then_exit_sells_held_qty(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        broker.fail_on_submit(1, "partial")
        eng.tick()
        held_after_partial = broker.positions()[SYMBOL]
        self.assertGreater(held_after_partial, 0)
        # Before stale timeout: waits.
        clock.set_ny(trade_day, 10 * 60, second=30)
        self.assertEqual(eng.tick().status, "waiting")
        # After stale timeout (60s): cancels open remainder.
        clock.set_ny(trade_day, 10 * 60 + 2)
        eng.tick()
        # At flat time: sells exactly the held quantity.
        clock.set_ny(trade_day, FLAT_MINUTE)
        eng.tick()
        sells = [o for o in ledger.orders_for(trade_day) if o["side"] == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertAlmostEqual(sells[0]["qty"], held_after_partial, places=6)
        self.assertEqual(broker.positions(), {})

    def test_leftover_position_closed_on_first_tick(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 101.0)
        eng, broker, ledger, _clock, _ = _make_engine(sessions, trade_day, minute=9 * 60 + 35)
        broker.holdings[SYMBOL] = 10.0
        r = eng.tick()
        self.assertEqual(r.status, "exited")
        self.assertEqual(ledger.orders_for(trade_day)[0]["reason"], "leftover")
        self.assertEqual(broker.positions(), {})

    def test_loss_stop_exits_and_blocks_reentry(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        # Ramps up so 10:00 buys, then drops sharply (>2% loss).
        n = FULL_CLOSE_MINUTE - OPEN_MINUTE
        px = np.linspace(100.0, 110.0, n)
        px[(10 * 60 + 5 - OPEN_MINUTE) :] = 95.0
        sessions[trade_day] = _make_session(px)
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
        clock.set_ny(trade_day, 10 * 60 + 10)
        r = eng.tick()
        self.assertEqual(r.status, "exited")
        self.assertEqual(broker.positions(), {})
        self.assertEqual(ledger.get_day(trade_day)["stopped"], 1)
        # Re-entry stays blocked even if price jumps back up.
        sessions[trade_day].close[(10 * 60 + 25 - OPEN_MINUTE) :] = 110.0
        clock.set_ny(trade_day, 10 * 60 + 30)
        eng.tick()
        self.assertEqual(broker.positions(), {})

    def test_drawdown_pause_persists_to_next_day_until_resume(self):
        sessions, hist_days = _base_history(16)
        d1, d2 = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 2)
        sessions[d1] = _ramp_day(100.0, 100.1)
        sessions[d2] = _ramp_day(100.0, 110.0)
        eng, broker, ledger, clock, _ = _make_engine(sessions, d1, minute=9 * 60 + 35)
        eng.tick()
        broker.cash = 4000.0  # -20% from $5,000 peak
        clock.set_ny(d1, 9 * 60 + 40)
        eng.tick()
        self.assertTrue(ledger.get_state("paused"))
        # Next day stays paused: no entry.
        clock.set_ny(d2, 10 * 60)
        eng.tick()
        self.assertEqual(ledger.orders_for(d2), [])
        # Resume clears pause and resets peak.
        ledger.set_state("paused", False)
        ledger.set_state("peak_equity", broker.account().equity)
        clock.set_ny(d2, 10 * 60 + 30)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)

    # ---- planner's review (2026-12-23): each of these failed or was untested before the fix ----
    def _bought(self, px_after: float = 110.0):
        """A day that buys at 10:00; returns the engine parts right after the buy."""
        sessions, hist = _base_history(16)
        day = _trading_dates(date.fromisoformat(hist[-1]) + timedelta(days=1), 1)[0]
        sessions[day] = _ramp_day(100.0, px_after)
        eng, broker, ledger, clock, notes = _make_engine(sessions, day, minute=10 * 60)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
        return sessions, day, eng, broker, ledger, clock, notes

    def test_rejected_signal_exit_is_retried_on_the_next_tick(self):
        sessions, day, eng, broker, ledger, clock, _ = self._bought()
        sessions[day].close[10 * 60 + 20 - OPEN_MINUTE:] = 100.2       # back inside the band, loss below 2%
        broker.fail_on_submit(broker._submits + 1, "reject")
        clock.set_ny(day, 10 * 60 + 30)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)   # the sale was refused
        clock.set_ny(day, 10 * 60 + 35)
        eng.tick()
        self.assertEqual(broker.positions(), {})
        self.assertEqual(ledger.orders_for(day)[-1]["reason"], "retry_exit")

    def test_loss_stop_stays_on_after_a_failed_sale_and_a_recovery(self):
        sessions, day, eng, broker, ledger, clock, _ = self._bought()
        sessions[day].close[10 * 60 + 4 - OPEN_MINUTE] = 95.0
        broker.fail_on_submit(broker._submits + 1, "reject")
        clock.set_ny(day, 10 * 60 + 5)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
        clock.set_ny(day, 10 * 60 + 10)                                # the price is back up by now
        eng.tick()
        self.assertEqual(broker.positions(), {})
        self.assertEqual(ledger.orders_for(day)[-1]["reason"], "loss_stop")

    def test_resent_sell_never_exceeds_the_holding(self):
        _, day, eng, broker, ledger, clock, _ = self._bought()
        held = broker.positions()[SYMBOL]
        ledger.add_planned_order("ia-x-sell-1", day, 10 * 60 + 1, "sell", None, held * 3, "signal_flat")
        clock.set_ny(day, 10 * 60 + 5)
        eng.tick()
        self.assertGreaterEqual(min([0.0, *broker.positions().values()]), 0.0)
        self.assertAlmostEqual(broker.orders["ia-x-sell-1"]["qty"], held)
        ledger.add_planned_order("ia-x-sell-2", day, 10 * 60 + 6, "sell", None, held, "signal_flat")
        clock.set_ny(day, 10 * 60 + 10)
        eng.tick()
        self.assertNotIn("ia-x-sell-2", broker.orders)                 # nothing held: dropped, not sent

    def test_leftover_sale_is_retried_after_a_rejection(self):
        sessions, hist = _base_history(16)
        day = _trading_dates(date.fromisoformat(hist[-1]) + timedelta(days=1), 1)[0]
        sessions[day] = _ramp_day(100.0, 100.1)
        eng, broker, _, clock, _ = _make_engine(sessions, day, minute=9 * 60 + 35)
        broker.holdings[SYMBOL] = 10.0
        broker.fail_on_submit(1, "reject")
        eng.tick()
        self.assertEqual(broker.positions(), {SYMBOL: 10.0})
        clock.set_ny(day, 9 * 60 + 40)
        eng.tick()
        self.assertEqual(broker.positions(), {})

    def test_stuck_closing_sale_is_replaced_before_the_close(self):
        _, day, eng, broker, _, clock, _ = self._bought()
        broker.fail_on_submit(broker._submits + 1, "partial")          # half fills, the rest hangs
        for m in (955, 956, 957, 958, 959):
            clock.set_ny(day, m)
            eng.tick()
        self.assertEqual(broker.positions(), {})

    # ---- Gemini Neon's code review (2026-12-23) ----
    def test_crash_while_an_order_is_partly_filled_does_not_freeze_the_engine(self):
        """The order reached the broker but its send time was never saved: it must still be cancelled and closed out."""
        _, day, eng, broker, ledger, clock, _ = self._bought()
        held = broker.positions()[SYMBOL]
        ledger.add_planned_order("ia-x-sell-1", day, 10 * 60 + 30, "sell", None, held, "signal_flat",
                                 ts_utc=clock().isoformat(timespec="seconds"))
        broker.fail_on_submit(broker._submits + 1, "partial")
        broker.submit_order(SYMBOL, "sell", "ia-x-sell-1", qty=held)
        self.assertIsNone(ledger.get_order("ia-x-sell-1")["submitted_utc"])
        for m in (955, 956, 957, 958, 959):
            clock.set_ny(day, m)
            eng.tick()
        self.assertEqual(broker.positions(), {})

    def test_slow_cancel_at_the_close_still_ends_flat(self):
        _, day, eng, broker, _, clock, _ = self._bought()
        broker.cancel_delay = 3
        for k in (1, 2, 3):                                           # three partial fills in a row
            broker.fail_on_submit(broker._submits + k, "partial")
        for m in (955, 956, 957, 958, 959):
            clock.set_ny(day, m)
            eng.tick()
        self.assertEqual(broker.positions(), {})

    def test_alarm_when_an_order_is_still_open_at_the_last_call(self):
        _, day, eng, broker, ledger, clock, notes = self._bought()
        broker.cancel_delay = 10_000                                  # the cancel never completes
        broker.fail_on_submit(broker._submits + 1, "partial")
        for m in (955, 956, 957, 958, 959):
            clock.set_ny(day, m)
            eng.tick()
        self.assertIn("unclosed_at_close", [e["kind"] for e in ledger.events_for(day)])
        self.assertTrue(any("CRITICAL still holding" in n for n in notes))

    def test_resume_works_on_the_same_day(self):
        sessions, hist = _base_history(16)
        day = _trading_dates(date.fromisoformat(hist[-1]) + timedelta(days=1), 1)[0]
        sessions[day] = _ramp_day(100.0, 100.1)
        eng, broker, ledger, clock, _ = _make_engine(sessions, day, minute=9 * 60 + 35)
        eng.tick()
        broker.cash = 4000.0
        clock.set_ny(day, 9 * 60 + 40)
        eng.tick()
        self.assertTrue(ledger.get_state("paused"))
        ledger.set_state("paused", False)                             # what --resume does
        ledger.set_state("peak_equity", broker.account().equity)
        clock.set_ny(day, 9 * 60 + 45)
        eng.tick()
        self.assertFalse(ledger.get_state("paused"))

    def test_calendar_is_asked_once_a_day(self):
        _, day, eng, broker, _, clock, _ = self._bought()
        broker.calendar = mock.Mock(side_effect=RuntimeError("calendar is down"))
        clock.set_ny(day, 955)
        eng.tick()
        self.assertEqual(broker.positions(), {})

    def test_network_timeout_is_set_on_every_request(self):
        import requests
        from live.intraday.broker import with_timeout
        client = mock.Mock(_session=requests.Session())
        with_timeout(client, 3.5)
        with mock.patch("requests.adapters.HTTPAdapter.send", side_effect=requests.ConnectTimeout) as send:
            with self.assertRaises(requests.Timeout):
                client._session.get("https://example.invalid/")
        self.assertEqual(send.call_args.kwargs["timeout"], 3.5)

    def test_history_is_loaded_before_the_first_check(self):
        sessions, hist = _base_history(16)
        day = _trading_dates(date.fromisoformat(hist[-1]) + timedelta(days=1), 1)[0]
        sessions[day] = _ramp_day(100.0, 110.0)
        eng, _, ledger, _, _ = _make_engine(sessions, day, minute=9 * 60 + 35)
        eng.tick()
        self.assertIsNotNone(ledger.get_state(f"history:{day}"))

    def test_crash_alerts_at_most_once_an_hour(self):
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "m"
            self.assertTrue(crash_alert_due(marker, 1000.0))
            self.assertFalse(crash_alert_due(marker, 1000.0 + CRASH_ALERT_EVERY_S - 1))
            self.assertTrue(crash_alert_due(marker, 1000.0 + CRASH_ALERT_EVERY_S + 1))

    def test_kill_switch_closes_position(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        with tempfile.TemporaryDirectory() as td:
            kill = Path(td) / "KILL"
            eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60, kill_path=kill)
            eng.tick()
            self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
            kill.write_text("stop\n")
            clock.set_ny(trade_day, 10 * 60 + 5)
            r = eng.tick()
            self.assertEqual(r.status, "exited")
            self.assertEqual(ledger.orders_for(trade_day)[-1]["reason"], "kill")
            self.assertEqual(broker.positions(), {})

    def test_data_outage_no_entry_and_exit_after_two_missed_checks(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        # Enter cleanly at 10:00.
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
        # Outage during 10:20..11:30 causes 10:30 and 11:00 checks to be no_price.
        broker.data_outage = (10 * 60 + 20, 11 * 60 + 30)
        clock.set_ny(trade_day, 10 * 60 + 30)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
        clock.set_ny(trade_day, 11 * 60)
        r = eng.tick()
        self.assertEqual(r.status, "exited")
        self.assertEqual(broker.positions(), {})

    def test_exits_work_while_market_data_raises(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        eng.tick()
        self.assertGreater(broker.positions().get(SYMBOL, 0.0), 0.0)
        broker.data_error = True
        clock.set_ny(trade_day, FLAT_MINUTE)
        r = eng.tick()
        self.assertEqual(r.status, "exited")
        self.assertEqual(broker.positions(), {})

    def test_never_short_and_never_over_100pct_invested(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, _clock, _ = _make_engine(sessions, trade_day, minute=10 * 60, cash=5000.0)
        eng.tick()
        self.assertGreaterEqual(broker.cash, 0.0)
        self.assertGreaterEqual(broker.positions().get(SYMBOL, 0.0), 0.0)
        buy = ledger.orders_for(trade_day)[0]
        self.assertLessEqual(buy["notional"], 5000.0)

    def test_decision_uses_no_bar_at_or_after_T(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        s = _ramp_day(100.0, 101.0)
        # Spike bars at and after 10:00: must not affect the 10:00 decision.
        k = 10 * 60 - OPEN_MINUTE
        s.close[k:] = 150.0
        s.high[k:] = 150.0
        sessions[trade_day] = s
        eng, _broker, ledger, _clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        eng.tick()
        dec = ledger.get_decision(trade_day, 10 * 60)
        self.assertIsNotNone(dec)
        self.assertLess(dec["price"], 105.0)

    def test_other_symbols_never_sold_and_entries_blocked(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        eng, broker, ledger, _clock, _ = _make_engine(sessions, trade_day, minute=10 * 60)
        broker.holdings["SPY"] = 3.0
        eng.tick()
        self.assertEqual(broker.positions().get("SPY"), 3.0)
        self.assertEqual(ledger.orders_for(trade_day), [])
        self.assertTrue(any(e["kind"] == "unexpected_symbol" for e in ledger.events_for(trade_day)))


class IntradayOpsAndConfig(unittest.TestCase):
    def test_missing_or_equal_keys_refused_without_leaking(self):
        secret = "SUPER_SECRET_TEST_KEY_999"
        with mock.patch("live.intraday.broker.load_pi_env"):
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    intraday_broker()
                self.assertIn("missing", str(ctx.exception).lower())
            env = {
                "ALPACA_API_KEY": secret,
                "ALPACA_INTRADAY_API_KEY": secret,
                "ALPACA_INTRADAY_SECRET_KEY": "OTHER_SECRET_888",
            }
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    intraday_broker()
                self.assertNotIn(secret, str(ctx.exception))
                self.assertNotIn("OTHER_SECRET_888", str(ctx.exception))

    def test_lock_blocks_and_replaces_stale(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "intraday.lock"
            with file_lock(lock) as ok1:
                self.assertTrue(ok1)
                with file_lock(lock) as ok2:
                    self.assertFalse(ok2)
            # A lock older than the 50 s run limit is replaced.
            lock.write_text("999 0\n", encoding="utf-8")
            old = time.time() - 300
            os.utime(lock, (old, old))
            with file_lock(lock) as ok3:
                self.assertTrue(ok3)
            if os.name == "nt":                      # with flock (the Pi) the empty file stays, by design
                self.assertFalse(lock.exists())

    def test_dry_run_sends_nothing(self):
        sessions, hist_days = _base_history(16)
        trade_day = _trading_dates(date.fromisoformat(hist_days[-1]) + timedelta(days=1), 1)[0]
        sessions[trade_day] = _ramp_day(100.0, 104.0)
        clock = FakeClock()
        clock.set_ny(trade_day, 10 * 60)
        real_broker = FakeMarketBroker(sessions, clock)
        dry_broker = DryRunIntradayBroker(real_broker, real_broker)
        ledger = IntradayLedger(":memory:")
        eng = IntradayEngine(dry_broker, real_broker, ledger, clock, clock.sleep, kill_switch_path=None)
        eng.tick()
        self.assertEqual(real_broker.orders, {})
        self.assertEqual(real_broker.positions(), {})

    def test_timer_file_has_expected_oncalendar_and_persistent_false(self):
        text = (REPO / "deploy" / "systemd" / "trading-intraday.timer").read_text(encoding="utf-8")
        self.assertIn("Persistent=false", text)
        self.assertIn("AccuracySec=1s", text)
        self.assertIn("America/New_York", text)
        self.assertIn("09:35,40,45,50,55:00", text)
        self.assertIn("10..15:00/5:00", text)
        self.assertIn("15:56,57,58,59:00", text)


if __name__ == "__main__":
    unittest.main()
