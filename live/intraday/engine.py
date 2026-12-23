"""The intraday QQQ noise-area execution engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np

from live.broker.base import BrokerTimeout, DuplicateOrder, OrderRejected
from live.intraday.ledger import FINAL_STATUSES, IntradayLedger, normalize_status
from live.intraday.market import FULL_CLOSE_MINUTE, StaleData
from live.intraday.settings import DEFAULT, IntradaySettings
from shared.noise_area import (
    CHECKS,
    DAILY_LOSS_STOP,
    FLAT_MINUTE,
    SYMBOL,
    Decision,
    decide,
    position_size,
)

NY = ZoneInfo("America/New_York")


@dataclass
class TickResult:
    """Outcome of a single timer invocation."""

    status: str  # skipped | waiting | ok | exited | error
    message: str = ""
    orders: list[str] = field(default_factory=list)


def _fmt_hhmm(minute: int) -> str:
    return f"{minute // 60:02d}{minute % 60:02d}"


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class IntradayEngine:
    """Runs one timer tick of the frozen QQQ noise-area rule."""

    def __init__(
        self,
        broker,
        market,
        ledger: IntradayLedger,
        clock: Callable[[], datetime],
        sleep: Callable[[float], None],
        kill_switch_path: Path | None,
        settings: IntradaySettings = DEFAULT,
        notify: Callable[[str], bool] | None = None,
    ):
        self.broker = broker
        self.market = market
        self.ledger = ledger
        self.clock = clock
        self.sleep = sleep
        self.kill_switch_path = kill_switch_path
        self.settings = settings
        self.notify = notify or (lambda _msg: False)

    def _now_ny(self) -> tuple[datetime, datetime, str, int]:
        now_utc = self.clock()
        now_ny = now_utc.astimezone(NY)
        day = now_ny.date().isoformat()
        minute = now_ny.hour * 60 + now_ny.minute
        return now_utc, now_ny, day, minute

    def tick(self) -> TickResult:
        """Execute one scheduled tick safely: exits never depend on market data."""
        now_utc, now_ny, day, minute = self._now_ny()
        now_iso = now_utc.isoformat(timespec="seconds")

        # 1. Broker calendar check.
        cal_start = (now_ny.date() - timedelta(days=45)).isoformat()
        cal = self._calendar(cal_start, day)
        session_hours = cal.get(day)
        if session_hours is None:
            return TickResult("skipped", f"{day}: market closed")
        open_m, close_m = session_hours
        if not (open_m <= minute < close_m):
            return TickResult("skipped", f"{day}: outside session ({minute})")
        flat_time = min(FLAT_MINUTE, close_m - 5)

        # 2. Refresh non-final orders before doing anything else.
        sent = self._refresh_open_orders(day, minute, now_utc, now_iso, closing=minute >= flat_time)
        still_open = self.ledger.non_final_orders()
        if still_open:
            if minute >= close_m - 1:
                self._maybe_eod(day, minute, flat_time, close_m)     # raises the alarm if still holding
            return TickResult("waiting", f"waiting on {len(still_open)} open order(s)", orders=sent)

        # 3. Position sanity checks (never hold shorts; never touch other symbols).
        pos = self.broker.positions()
        entries_blocked = False
        other_syms = sorted(s for s, q in pos.items() if s != SYMBOL and abs(q) > 1e-12)
        if other_syms:
            entries_blocked = True
            warn_key = f"other_sym_warned:{day}"
            if not self.ledger.get_state(warn_key):
                msg = f"unexpected non-{SYMBOL} position(s): {', '.join(other_syms)}; entries blocked"
                self.ledger.log_event(day, "error", "unexpected_symbol", msg, ts_utc=now_iso)
                self.notify(f"Intraday {day}: ERROR {msg}")
                self.ledger.set_state(warn_key, True)

        qqq_qty = float(pos.get(SYMBOL, 0.0))
        if qqq_qty < -1e-12:
            cover_qty = abs(qqq_qty)
            msg = f"unexpected short {SYMBOL} position ({qqq_qty}); covering {cover_qty}"
            self.ledger.log_event(day, "critical", "short_position", msg, ts_utc=now_iso)
            self.notify(f"Intraday {day}: CRITICAL {msg}")
            self.ledger.set_day_stopped(day, True, "short_position")
            cid = self._sell_or_cover_cid(day, minute, "cover")
            if self._place_order(day, minute, cid, "buy", None, cover_qty, "cover_short"):
                sent.append(cid)
            return TickResult("exited", msg, orders=sent)

        # 4. Start/peak equity (first tick of the day), then any position that wasn't bought today.
        acct = self.broker.account()
        day_row = self.ledger.get_day(day)
        bought_today = any(
            o["side"] == "buy" and (o["filled_qty"] or 0.0) > 0.0 for o in self.ledger.orders_for(day)
        )
        is_first_tick = day_row is None or day_row["start_equity"] is None
        if is_first_tick:
            self.ledger.ensure_day(day, start_equity=acct.equity)
            self.ledger.set_start_equity(day, acct.equity)
            start_equity = acct.equity
        else:
            start_equity = float(day_row["start_equity"])

        peak = float(self.ledger.get_state("peak_equity", 0.0) or 0.0)
        if is_first_tick or peak <= 0:         # not on later ticks: --resume resets the peak during a day
            peak = max(peak, start_equity)
            self.ledger.set_state("peak_equity", peak)

        if qqq_qty > 1e-12 and not bought_today:
            # Checked on every tick, so a leftover whose first sale failed is tried again.
            msg = f"leftover {SYMBOL} position ({qqq_qty:.6f} sh) not bought today; selling"
            self.ledger.log_event(day, "warning", "leftover_position", msg, ts_utc=now_iso)
            if not self.ledger.get_state(f"leftover_warned:{day}"):
                self.notify(f"Intraday {day}: WARNING {msg}")
                self.ledger.set_state(f"leftover_warned:{day}", True)
            cid = self._exit_cid(day, minute)
            if self._place_order(day, minute, cid, "sell", None, qqq_qty, "leftover"):
                sent.append(cid)
            self._maybe_eod(day, minute, flat_time, close_m)
            return TickResult("exited", msg, orders=sent)

        # 5. Exit-everything conditions (independent of market data).
        exit_reason = self._exit_condition(day, minute, flat_time, acct.equity, start_equity, peak, now_iso)
        if exit_reason is not None:
            if qqq_qty > 1e-12:
                cid = self._exit_cid(day, minute)
                if self._place_order(day, minute, cid, "sell", None, qqq_qty, exit_reason):
                    sent.append(cid)
                self._maybe_eod(day, minute, flat_time, close_m)
                return TickResult("exited", f"exit ({exit_reason})", orders=sent)
            self._maybe_eod(day, minute, flat_time, close_m)
            status = "ok" if exit_reason == "flat_time" else "skipped"
            return TickResult(status, f"flat ({exit_reason})", orders=sent)

        # 6. A sale the last decision asked for but that didn't (fully) happen: try again now, not at the next check.
        decisions = self.ledger.decisions_for(day)
        if qqq_qty > 1e-12 and decisions and decisions[-1]["action"] in ("sell", "sell_no_price"):
            cid = self._exit_cid(day, minute)
            if self._place_order(day, minute, cid, "sell", None, qqq_qty, "retry_exit"):
                sent.append(cid)
            return TickResult("exited", "exit (retry of an unfinished sale)", orders=sent)

        # 7. Missed-checks exit and active check decision.
        due_checks = [t for t in CHECKS if t + self.settings.decide_window_min <= minute]
        if qqq_qty > 1e-12 and len(due_checks) >= 2:
            if all(self._is_unusable_decision(day, t) for t in due_checks[-2:]):
                cid = self._exit_cid(day, minute)
                self.ledger.log_event(
                    day,
                    "warning",
                    "missed_checks_exit",
                    f"last two due checks ({due_checks[-2]}, {due_checks[-1]}) unusable; exiting",
                    ts_utc=now_iso,
                )
                if self._place_order(day, minute, cid, "sell", None, qqq_qty, "no_price"):
                    sent.append(cid)
                return TickResult("exited", "exit (two missed/no_price checks)", orders=sent)

        active_t = next(
            (
                t
                for t in CHECKS
                if t <= minute < t + self.settings.decide_window_min and self.ledger.get_decision(day, t) is None
            ),
            None,
        )
        if active_t is None:
            if minute < CHECKS[-1]:
                try:                       # download the history early, so the first check isn't slowed by it
                    self._load_history(day, cal)
                except Exception:
                    pass                   # the check itself tries again and records the problem
            return TickResult("ok", "no check due", orders=sent)

        return self._run_check(
            day=day,
            minute=minute,
            now_ny=now_ny,
            active_t=active_t,
            cal=cal,
            close_m=close_m,
            qqq_qty=qqq_qty,
            acct=acct,
            entries_blocked=entries_blocked,
            sent=sent,
        )

    # ------------------------------------------------------------------
    def _calendar(self, start: str, day: str) -> dict[str, tuple[int, int]]:
        """The broker's calendar, asked for once a day, so a slow answer later can't hold up an exit."""
        key = f"calendar:{day}"
        cached = self.ledger.get_state(key)
        if cached is None:
            cached = {d: [int(o), int(c)] for d, (o, c) in self.broker.calendar(start, day).items()}
            if cached:
                self.ledger.set_state(key, cached)
        return {d: (hrs[0], hrs[1]) for d, hrs in cached.items()}

    def _refresh_open_orders(
        self, day: str, minute: int, now_utc: datetime, now_iso: str, closing: bool = False
    ) -> list[str]:
        """Bring every unfinished order up to date; cancel one that is stuck (sooner near the close)."""
        max_age = self.settings.stale_order_seconds_closing if closing else self.settings.stale_order_seconds
        sent: list[str] = []
        for o in self.ledger.non_final_orders():
            cid = o["cid"]
            found = self.broker.get_order(cid)
            if found is None:
                if o["status"] == "planned":
                    held = float(self.broker.positions().get(SYMBOL, 0.0))
                    if o["side"] == "sell" and held > 1e-12 and o["qty"] is not None:
                        # Never more than is held now: selling too much would open a short.
                        if self._submit_and_poll(cid, o["day"], "sell", None, min(float(o["qty"]), held)):
                            sent.append(cid)
                    else:
                        self.ledger.update_order_status(cid, "missing", ts_utc=now_iso)
                        self.ledger.log_event(
                            day, "warning", "order_missing", f"planned {o['side']} {cid} never reached the broker; dropped", ts_utc=now_iso
                        )
                else:
                    self.ledger.update_order_status(cid, "missing", ts_utc=now_iso)
                    self.ledger.log_event(
                        day, "error", "order_missing", f"submitted order {cid} unknown at broker", ts_utc=now_iso
                    )
                continue

            st = normalize_status(found.get("status", ""))
            broker_id = found.get("id")
            submitted_utc = o.get("submitted_utc")
            if not submitted_utc:              # a crash between sending and saving: count from when it was planned
                submitted_utc = o["updated_utc"]
                self.ledger.mark_order_submitted(cid, broker_id, ts_utc=submitted_utc)
            self.ledger.update_order_status(
                cid,
                st,
                broker_id=broker_id,
                filled_qty=found.get("filled_qty"),
                filled_price=found.get("filled_price"),
                ts_utc=now_iso,
            )
            if st not in FINAL_STATUSES:
                age = (now_utc - _parse_iso(submitted_utc)).total_seconds()
                if age >= max_age:
                    if broker_id:
                        try:
                            self.broker.cancel_order(broker_id)
                        except Exception as e:
                            self.ledger.log_event(
                                day,
                                "warning",
                                "cancel_failed",
                                f"cancel {cid} ({broker_id}) failed: {type(e).__name__}: {e}",
                                ts_utc=now_iso,
                            )
                    self.ledger.log_event(
                        day,
                        "warning",
                        "stale_order_cancel",
                        f"canceled stale order {cid} after {age:.0f}s",
                        ts_utc=now_iso,
                    )
                    for attempt in range(self.settings.cancel_poll_seconds + 1):     # cancelling takes a moment
                        if attempt:
                            self.sleep(1.0)
                        again = self.broker.get_order(cid)
                        if again is None:
                            continue
                        again_st = normalize_status(again.get("status", ""))
                        self.ledger.update_order_status(
                            cid,
                            again_st,
                            broker_id=again.get("id"),
                            filled_qty=again.get("filled_qty"),
                            filled_price=again.get("filled_price"),
                            ts_utc=self.clock().isoformat(timespec="seconds"),
                        )
                        if again_st in FINAL_STATUSES:
                            break
        return sent

    def _exit_condition(
        self,
        day: str,
        minute: int,
        flat_time: int,
        equity: float,
        start_equity: float,
        peak: float,
        now_iso: str,
    ) -> str | None:
        if self.kill_switch_path is not None and self.kill_switch_path.exists():
            return "kill"
        if self.ledger.get_state("paused", False):
            return "paused"
        if peak > 0 and equity <= peak * (1.0 - self.settings.drawdown_pause):
            self.ledger.set_state("paused", True)
            msg = f"equity ${equity:,.2f} <= drawdown pause level ${peak * (1.0 - self.settings.drawdown_pause):,.2f}"
            self.ledger.log_event(day, "critical", "drawdown_pause", msg, ts_utc=now_iso)
            self.notify(f"Intraday {day}: CRITICAL drawdown pause: {msg}")
            return "drawdown_pause"
        stopped = bool((self.ledger.get_day(day) or {}).get("stopped"))
        if stopped or (start_equity > 0 and (equity / start_equity - 1.0) <= DAILY_LOSS_STOP):
            if not stopped:                # once stopped, the day stays stopped even if the price recovers
                msg = f"daily loss {equity / start_equity - 1.0:.2%} hit stop {DAILY_LOSS_STOP:.2%}"
                self.ledger.set_day_stopped(day, True, "loss_stop")
                self.ledger.log_event(day, "warning", "loss_stop", msg, ts_utc=now_iso)
                self.notify(f"Intraday {day}: WARNING {msg}")
            return "loss_stop"
        if minute >= flat_time:
            return "flat_time"
        return None

    def _is_unusable_decision(self, day: str, check_minute: int) -> bool:
        d = self.ledger.get_decision(day, check_minute)
        return d is None or d["signal"] == "no_price"

    def _load_history(self, day: str, cal: dict[str, tuple[int, int]]) -> tuple[list[np.ndarray], list[float]]:
        cache_key = f"history:{day}"
        cached = self.ledger.get_state(cache_key)
        if cached is not None:
            profiles = [np.asarray(p, dtype=float) for p in cached["profiles"]]
            closes = [float(c) for c in cached["closes"]]
            return profiles, closes
        profiles, closes = self.market.history(day, cal)
        self.ledger.set_state(
            cache_key,
            {"profiles": [p.tolist() for p in profiles], "closes": [float(c) for c in closes]},
        )
        return profiles, closes

    def _run_check(
        self,
        day: str,
        minute: int,
        now_ny: datetime,
        active_t: int,
        cal: dict[str, tuple[int, int]],
        close_m: int,
        qqq_qty: float,
        acct,
        entries_blocked: bool,
        sent: list[str],
    ) -> TickResult:
        # Wait until T + settle_seconds so the T-1 bar is complete.
        d_obj = date.fromisoformat(day)
        target_utc = datetime(
            d_obj.year, d_obj.month, d_obj.day, active_t // 60, active_t % 60, self.settings.settle_seconds, tzinfo=NY
        ).astimezone(timezone.utc)
        wait_s = (target_utc - self.clock()).total_seconds()
        if wait_s > 0:
            self.sleep(wait_s)
            _, now_ny, day, minute = self._now_ny()

        now_iso = self.clock().isoformat(timespec="seconds")
        gap_ok = True
        size: float | None = None
        try:
            profiles, closes = self._load_history(day, cal)
            session = self.market.today(day, active_t)
            prev_close = closes[-1] if closes else None
            dec = decide(session, prev_close, profiles, active_t)
            size = position_size(closes)
            open_px = session.open_price
            if open_px is not None and prev_close is not None and prev_close > 0:
                if abs(open_px / prev_close - 1.0) > self.settings.max_open_gap:
                    gap_ok = False
                    warn_key = f"open_gap_warned:{day}"
                    if not self.ledger.get_state(warn_key):
                        msg = (
                            f"open gap {open_px / prev_close - 1.0:+.1%} exceeds "
                            f"{self.settings.max_open_gap:.0%}; possible split, entries blocked"
                        )
                        self.ledger.log_event(day, "warning", "open_gap", msg, ts_utc=now_iso)
                        self.notify(f"Intraday {day}: WARNING {msg}")
                        self.ledger.set_state(warn_key, True)
        except StaleData as e:
            self.ledger.log_event(day, "warning", "stale_data", str(e), ts_utc=now_iso)
            dec = Decision(active_t, "no_price")
            gap_ok = False
        except Exception as e:
            self.ledger.log_event(day, "warning", "data_error", f"{type(e).__name__}: {e}", ts_utc=now_iso)
            dec = Decision(active_t, "no_price")
            gap_ok = False

        day_stopped = bool((self.ledger.get_day(day) or {}).get("stopped", 0))
        is_full_session = close_m == FULL_CLOSE_MINUTE
        action = "hold"
        order_spec: tuple[str, str, float | None, float | None, str] | None = None

        if dec.signal == "long" and qqq_qty <= 1e-12:
            if (
                not day_stopped
                and not entries_blocked
                and is_full_session
                and gap_ok
                and size is not None
                and minute < FLAT_MINUTE
            ):
                notional = math.floor(size * min(acct.equity, acct.cash) * (1.0 - self.settings.cash_buffer) * 100.0)
                notional /= 100.0
                if notional >= self.settings.min_order_value:
                    cid = f"ia-{day.replace('-', '')}-{_fmt_hhmm(active_t)}-buy"
                    action = "buy"
                    order_spec = (cid, "buy", notional, None, "signal_long")
                else:
                    action = "skip_small"
            else:
                action = "blocked"
        elif dec.signal == "flat" and qqq_qty > 1e-12:
            cid = self._exit_cid(day, minute)
            action = "sell"
            order_spec = (cid, "sell", None, qqq_qty, "signal_flat")
        elif dec.signal == "no_price" and qqq_qty > 1e-12:
            idx = CHECKS.index(active_t)
            if idx > 0 and self._is_unusable_decision(day, CHECKS[idx - 1]):
                cid = self._exit_cid(day, minute)
                action = "sell_no_price"
                order_spec = (cid, "sell", None, qqq_qty, "no_price")
            else:
                action = "hold_no_price"

        # Save decision before submitting so a crash after acceptance never re-decides.
        self.ledger.record_decision(
            day=day,
            check_minute=active_t,
            signal=dec.signal,
            price=dec.price,
            upper=dec.upper,
            lower=dec.lower,
            vwap=dec.vwap,
            sigma=dec.sigma,
            size=size,
            action=action,
            ts_utc=now_iso,
        )

        if order_spec is not None:
            cid, side, notional, qty, reason = order_spec
            if self._place_order(day, minute, cid, side, notional, qty, reason):
                sent.append(cid)
            status = "exited" if side == "sell" else "ok"
            return TickResult(status, f"check {_fmt_hhmm(active_t)}: {dec.signal} -> {action}", orders=sent)

        return TickResult("ok", f"check {_fmt_hhmm(active_t)}: {dec.signal} -> {action}", orders=sent)

    # ------------------------------------------------------------------
    def _exit_cid(self, day: str, minute: int) -> str:
        n = self.ledger.exit_order_count(day) + 1
        return f"ia-{day.replace('-', '')}-{_fmt_hhmm(minute)}-sell-{n}"

    def _sell_or_cover_cid(self, day: str, minute: int, suffix: str) -> str:
        n = len(self.ledger.orders_for(day)) + 1
        return f"ia-{day.replace('-', '')}-{_fmt_hhmm(minute)}-{suffix}-{n}"

    def _place_order(
        self,
        day: str,
        minute: int,
        cid: str,
        side: str,
        notional: float | None,
        qty: float | None,
        reason: str,
    ) -> bool:
        if side == "buy" and reason != "cover_short" and minute >= FLAT_MINUTE:
            return False
        bid = ask = None
        try:
            q = self.market.quote()
            if q is not None:
                bid, ask = q
        except Exception:
            pass
        now_iso = self.clock().isoformat(timespec="seconds")
        self.ledger.add_planned_order(
            cid=cid,
            day=day,
            minute=minute,
            side=side,
            notional=notional,
            qty=qty,
            reason=reason,
            bid=bid,
            ask=ask,
            ts_utc=now_iso,
        )
        return self._submit_and_poll(cid, day, side, notional, qty)

    def _submit_and_poll(
        self,
        cid: str,
        day: str,
        side: str,
        notional: float | None,
        qty: float | None,
    ) -> bool:
        kwargs = {"notional": notional} if notional is not None else {"qty": qty}
        submitted = False
        last_err = ""
        for _attempt in (1, 2):
            now_iso = self.clock().isoformat(timespec="seconds")
            try:
                ack = self.broker.submit_order(SYMBOL, side, cid, **kwargs)
                self.ledger.mark_order_submitted(cid, ack.get("id"), ts_utc=now_iso)
                submitted = True
                break
            except DuplicateOrder:
                found = self.broker.get_order(cid)
                self.ledger.mark_order_submitted(cid, found.get("id") if found else None, ts_utc=now_iso)
                submitted = True
                break
            except BrokerTimeout as e:
                found = self.broker.get_order(cid)
                if found is not None:
                    self.ledger.mark_order_submitted(cid, found.get("id"), ts_utc=now_iso)
                    submitted = True
                    break
                last_err = str(e)
            except OrderRejected as e:
                self.ledger.update_order_status(cid, "rejected", ts_utc=now_iso)
                self.ledger.log_event(day, "error", "order_rejected", f"{cid}: {e}", ts_utc=now_iso)
                self.notify(f"Intraday {day}: ERROR order rejected {cid}: {e}")
                return False

        if not submitted:
            now_iso = self.clock().isoformat(timespec="seconds")
            self.ledger.log_event(day, "error", "order_timeout", f"{cid}: {last_err}", ts_utc=now_iso)
            self.notify(f"Intraday {day}: ERROR order timeout {cid}: {last_err}")
            return False

        # Poll for fills up to fill_poll_seconds in 1-second steps.
        waited = 0
        while True:
            found = self.broker.get_order(cid)
            if found is not None:
                st = normalize_status(found.get("status", ""))
                self.ledger.update_order_status(
                    cid,
                    st,
                    broker_id=found.get("id"),
                    filled_qty=found.get("filled_qty"),
                    filled_price=found.get("filled_price"),
                    ts_utc=self.clock().isoformat(timespec="seconds"),
                )
                if st in FINAL_STATUSES:
                    break
            if waited >= self.settings.fill_poll_seconds:
                break
            self.sleep(1.0)
            waited += 1
        return True

    def _maybe_eod(self, day: str, minute: int, flat_time: int, close_m: int) -> None:
        pos = self.broker.positions()
        qqq_qty = float(pos.get(SYMBOL, 0.0))
        now_iso = self.clock().isoformat(timespec="seconds")

        if qqq_qty <= 1e-12 and minute >= flat_time:
            eod_key = f"eod_done:{day}"
            if not self.ledger.get_state(eod_key):
                acct = self.broker.account()
                self.ledger.set_end_equity(day, acct.equity)
                peak = max(float(self.ledger.get_state("peak_equity", 0.0) or 0.0), acct.equity)
                self.ledger.set_state("peak_equity", peak)
                day_row = self.ledger.get_day(day) or {}
                start_eq = float(day_row.get("start_equity") or acct.equity)
                pnl = acct.equity - start_eq
                pct = (pnl / start_eq * 100.0) if start_eq > 0 else 0.0
                orders = self.ledger.orders_for(day)
                filled = [o for o in orders if (o["filled_qty"] or 0.0) > 0.0]
                costs = _measured_costs_bp(filled)
                cost_str = f"{sum(costs) / len(costs):.1f} bp" if costs else "n/a"
                msg = (
                    f"Intraday {day} summary: result ${pnl:+,.2f} ({pct:+.2f}%), "
                    f"fills {len(filled)}, avg cost/side {cost_str}, end equity ${acct.equity:,.2f}"
                )
                self.ledger.log_event(day, "info", "eod_summary", msg, ts_utc=now_iso)
                self.notify(msg)
                self.ledger.set_state(eod_key, True)
        elif qqq_qty > 1e-12 and minute >= close_m - 1:
            alert_key = f"unclosed_alert:{day}"
            if not self.ledger.get_state(alert_key):
                msg = f"still holding {qqq_qty:.6f} {SYMBOL} at minute {minute} (close {close_m})"
                self.ledger.log_event(day, "critical", "unclosed_at_close", msg, ts_utc=now_iso)
                self.notify(f"Intraday {day}: CRITICAL {msg}")
                self.ledger.set_state(alert_key, True)


def _measured_costs_bp(orders: list[dict]) -> list[float]:
    out: list[float] = []
    for o in orders:
        fp, bid, ask = o.get("filled_price"), o.get("bid"), o.get("ask")
        if fp is None or bid is None or ask is None:
            continue
        mid = (bid + ask) / 2.0
        if mid <= 0:
            continue
        if o["side"] == "buy":
            out.append((fp / mid - 1.0) * 1e4)
        else:
            out.append((1.0 - fp / mid) * 1e4)
    return out
