"""In-memory broker + market-data simulator for intraday tests."""

from __future__ import annotations

import itertools
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from live.broker.base import Account, BrokerTimeout, DuplicateOrder, OrderRejected
from live.intraday.market import FULL_CLOSE_MINUTE, StaleData
from shared.noise_area import OPEN_MINUTE, SYMBOL, Session, profile

NY = ZoneInfo("America/New_York")


class SimulatedCrash(BaseException):
    """Stands in for the process dying (BaseException so the engine cannot catch it)."""


class FakeClock:
    """Injectable UTC clock whose sleep() advances time immediately."""

    def __init__(self, now_utc: datetime | None = None):
        self.now = now_utc or datetime(2025, 1, 2, 14, 30, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=float(seconds))

    def set_ny(self, day: str, minute: int, second: int = 0) -> None:
        d = date.fromisoformat(day)
        self.now = datetime(d.year, d.month, d.day, minute // 60, minute % 60, second, tzinfo=NY).astimezone(
            timezone.utc
        )

    def ny_day_minute(self) -> tuple[str, int]:
        n = self.now.astimezone(NY)
        return n.date().isoformat(), n.hour * 60 + n.minute


class FakeMarketBroker:
    """Implements Broker (+ calendar, cancel_order) and MarketData over synthetic 1-minute bars."""

    is_paper = True

    def __init__(
        self,
        sessions: dict[str, Session],
        clock: FakeClock,
        cash: float = 5000.0,
        cost_bps: float = 0.0,
        calendar: dict[str, tuple[int, int]] | None = None,
        spread_bps: float = 2.0,
        partial_fraction: float = 0.5,
    ):
        self.sessions = dict(sessions)
        self.clock = clock
        self.cash = float(cash)
        self.cost_rate = float(cost_bps) / 1e4
        self.spread_rate = float(spread_bps) / 1e4
        self.partial_fraction = float(partial_fraction)
        if calendar is None:
            self.calendar_map: dict[str, tuple[int, int]] = {
                d: (OPEN_MINUTE, FULL_CLOSE_MINUTE) for d in sorted(sessions)
            }
        else:
            self.calendar_map = dict(calendar)

        self.holdings: dict[str, float] = {}
        self.orders: dict[str, dict] = {}
        self.failures: dict[int, str] = {}
        self.unknown_cids: set[str] = set()
        self.data_outage: tuple[int, int] | None = None
        self.data_error: bool = False
        self.quote_error: bool = False
        self.quote_override: tuple[float, float] | None = None
        self.force_stale_history: bool = False
        self.cancel_delay = 0          # get_order calls that still say pending_cancel after a cancel (Alpaca is asynchronous)
        self._cancelling: dict[str, int] = {}
        self._submits = 0
        self._ids = itertools.count(1)
        self._partial_orders: dict[str, dict] = {}  # cid -> {side, symbol, fill_px, rem_qty, filled_qty}

    # ---- failure injection -------------------------------------------------
    def fail_on_submit(self, call_number: int, mode: str) -> None:
        """mode: 'timeout_before' | 'timeout_after' | 'reject' | 'crash' | 'partial' (1-based)."""
        self.failures[call_number] = mode

    # ---- helpers -----------------------------------------------------------
    def _last_close_before(self, day: str, minute: int) -> float | None:
        sess = self.sessions.get(day)
        if sess is not None and len(sess.minute) > 0:
            i = int(np.searchsorted(sess.minute, minute, side="left")) - 1
            if i >= 0:
                p = float(sess.close[i])
                if np.isfinite(p) and p > 0:
                    return p
            if sess.open_price is not None:
                return sess.open_price
        prev_days = sorted(d for d in self.sessions if d < day)
        for pd_str in reversed(prev_days):
            s = self.sessions[pd_str]
            if len(s.close) > 0:
                p = float(s.close[-1])
                if np.isfinite(p) and p > 0:
                    return p
        return None

    def _fill_price_at_or_after(self, day: str, minute: int, side: str) -> float | None:
        sess = self.sessions.get(day)
        if sess is None or len(sess.minute) == 0:
            return None
        i = int(np.searchsorted(sess.minute, minute, side="left"))
        if i >= len(sess.minute):
            return None
        raw = float(sess.open[i])
        if not np.isfinite(raw) or raw <= 0:
            return None
        return raw * (1.0 + self.cost_rate) if side == "buy" else raw * (1.0 - self.cost_rate)

    def _apply_fill(self, symbol: str, side: str, qty: float, price: float) -> None:
        held = self.holdings.get(symbol, 0.0)
        if side == "buy":
            self.cash -= qty * price
            self.holdings[symbol] = held + qty
        else:
            self.cash += qty * price
            self.holdings[symbol] = held - qty

    # ---- Broker interface --------------------------------------------------
    def account(self) -> Account:
        day, minute = self.clock.ny_day_minute()
        px = self._last_close_before(day, minute) or 0.0
        value = sum(q * px for s, q in self.holdings.items() if s == SYMBOL)
        for s, q in self.holdings.items():
            if s != SYMBOL:
                value += q * px
        return Account(equity=self.cash + value, cash=self.cash)

    def positions(self) -> dict[str, float]:
        return {s: q for s, q in self.holdings.items() if abs(q) > 1e-12}

    def calendar(self, start: str, end: str) -> dict[str, tuple[int, int]]:
        return {d: hrs for d, hrs in self.calendar_map.items() if start <= d <= end}

    def submit_order(
        self,
        symbol: str,
        side: str,
        client_order_id: str,
        notional: float | None = None,
        qty: float | None = None,
    ) -> dict:
        if (notional is None) == (qty is None):
            raise ValueError("give exactly one of notional or qty")
        self._submits += 1
        mode = self.failures.get(self._submits)
        if mode == "timeout_before":
            raise BrokerTimeout("simulated timeout before acceptance")
        if mode == "reject":
            raise OrderRejected("simulated rejection")
        if client_order_id in self.orders:
            raise DuplicateOrder(client_order_id)

        day, minute = self.clock.ny_day_minute()
        oid = f"fake-ia-{next(self._ids)}"
        px = self._fill_price_at_or_after(day, minute, side)
        order = {
            "id": oid,
            "client_order_id": client_order_id,
            "symbol": symbol,
            "side": side,
            "notional": notional,
            "qty": qty,
            "status": "accepted",
            "filled_qty": 0.0,
            "filled_price": None,
        }
        self.orders[client_order_id] = order

        if px is not None:
            total_qty = float(qty) if qty is not None else float(notional) / px
            if side == "sell":
                held = self.holdings.get(symbol, 0.0)
                if held > 0:
                    total_qty = min(total_qty, held)
            if mode == "partial":
                fq = total_qty * self.partial_fraction
                self._apply_fill(symbol, side, fq, px)
                order.update(status="partially_filled", filled_qty=fq, filled_price=px)
                self._partial_orders[client_order_id] = {
                    "broker_id": oid,
                    "symbol": symbol,
                    "side": side,
                    "fill_px": px,
                    "filled_qty": fq,
                }
            else:
                self._apply_fill(symbol, side, total_qty, px)
                order.update(status="filled", filled_qty=total_qty, filled_price=px)

        if mode == "timeout_after":
            raise BrokerTimeout("simulated timeout after acceptance")
        if mode == "crash":
            raise SimulatedCrash("simulated crash right after acceptance")
        return {"id": oid, "client_order_id": client_order_id, "status": order["status"]}

    def get_order(self, client_order_id: str) -> dict | None:
        if client_order_id in self.unknown_cids:
            return None
        o = self.orders.get(client_order_id)
        if o is None:
            return None
        if client_order_id in self._cancelling:
            if self._cancelling[client_order_id] <= 0:
                del self._cancelling[client_order_id]
                o["status"] = "canceled"
            else:
                self._cancelling[client_order_id] -= 1
        return {
            "id": o["id"],
            "client_order_id": o["client_order_id"],
            "status": o["status"],
            "filled_qty": o["filled_qty"],
            "filled_price": o["filled_price"],
        }

    def cancel_order(self, broker_id: str) -> None:
        for cid, o in self.orders.items():
            if o["id"] == broker_id and o["status"] not in ("filled", "canceled", "rejected", "expired"):
                if self.cancel_delay > 0:
                    o["status"] = "pending_cancel"
                    self._cancelling[cid] = self.cancel_delay
                else:
                    o["status"] = "canceled"
                self._partial_orders.pop(cid, None)
                return

    def dividends(self, start: str, end: str) -> list[dict]:
        return []

    # ---- MarketData interface ----------------------------------------------
    def history(self, day: str, calendar: dict[str, tuple[int, int]]) -> tuple[list[np.ndarray], list[float]]:
        if self.data_error:
            raise RuntimeError("simulated market data error")
        if self.force_stale_history:
            raise StaleData("simulated stale history")

        expected_days = sorted(d for d in calendar if d < day)
        if not expected_days:
            raise StaleData(f"no calendar session before {day}")
        expected_prev = expected_days[-1]

        seen_days = sorted(d for d in self.sessions if d < day and d in calendar)
        if not seen_days or seen_days[-1] != expected_prev:
            got = seen_days[-1] if seen_days else "none"
            raise StaleData(f"history ends at {got}, expected {expected_prev}")

        profiles: list[np.ndarray] = []
        closes: list[float] = []
        for d_str in seen_days:
            sess = self.sessions[d_str]
            open_m, close_m = calendar[d_str]
            mask = (sess.minute >= open_m) & (sess.minute < close_m)
            if not np.any(mask):
                continue
            cut = Session(
                minute=sess.minute[mask],
                open=sess.open[mask],
                high=sess.high[mask],
                low=sess.low[mask],
                close=sess.close[mask],
                volume=sess.volume[mask],
            )
            last_close = float(cut.close[-1])
            if np.isfinite(last_close) and last_close > 0:
                closes.append(last_close)
            if close_m == FULL_CLOSE_MINUTE:
                p = profile(cut)
                if p is not None:
                    profiles.append(p)
        return profiles, closes

    def today(self, day: str, now_minute: int) -> Session:
        if self.data_error:
            raise RuntimeError("simulated market data error")
        sess = self.sessions.get(day)
        if sess is None or len(sess.minute) == 0:
            empty = np.array([], dtype=float)
            return Session(np.array([], dtype=int), empty, empty, empty, empty, empty)
        mask = (sess.minute >= OPEN_MINUTE) & (sess.minute < now_minute)
        if self.data_outage is not None:
            a, b = self.data_outage
            mask = mask & ~((sess.minute >= a) & (sess.minute <= b))
        return Session(
            minute=sess.minute[mask],
            open=sess.open[mask],
            high=sess.high[mask],
            low=sess.low[mask],
            close=sess.close[mask],
            volume=sess.volume[mask],
        )

    def quote(self) -> tuple[float, float] | None:
        if self.quote_error:
            return None
        if self.quote_override is not None:
            return self.quote_override
        day, minute = self.clock.ny_day_minute()
        mid = self._last_close_before(day, minute)
        if mid is None or mid <= 0:
            return None
        half = self.spread_rate / 2.0
        return (mid * (1.0 - half), mid * (1.0 + half))
