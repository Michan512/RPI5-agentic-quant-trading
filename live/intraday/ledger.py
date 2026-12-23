"""SQLite ledger for the intraday QQQ engine."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

FINAL_STATUSES = frozenset({"filled", "canceled", "rejected", "expired", "missing"})

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    day TEXT PRIMARY KEY,
    start_equity REAL,
    end_equity REAL,
    stopped INTEGER NOT NULL DEFAULT 0,
    note TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    day TEXT NOT NULL,
    check_minute INTEGER NOT NULL,
    signal TEXT NOT NULL,
    price REAL,
    upper REAL,
    lower REAL,
    vwap REAL,
    sigma REAL,
    size REAL,
    action TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    PRIMARY KEY (day, check_minute)
);
CREATE TABLE IF NOT EXISTS orders (
    cid TEXT PRIMARY KEY,
    day TEXT NOT NULL,
    minute INTEGER NOT NULL,
    side TEXT NOT NULL,
    notional REAL,
    qty REAL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,
    broker_id TEXT,
    submitted_utc TEXT,
    filled_qty REAL,
    filled_price REAL,
    bid REAL,
    ask REAL,
    updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    ts_utc TEXT NOT NULL,
    day TEXT NOT NULL,
    level TEXT NOT NULL,
    kind TEXT NOT NULL,
    message TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_status(status: str) -> str:
    """Map broker order status text to the ledger's canonical status set."""
    s = str(status or "").strip().lower()
    if s in ("cancelled", "done_for_day"):
        return "canceled"
    if s in ("new", "accepted", "pending_new", "accepted_for_bidding", "pending_replace", "pending_cancel"):
        return "submitted"
    return s


class IntradayLedger:
    """Audit trail and state store for intraday paper trading."""

    def __init__(self, path: Path | str = ":memory:"):
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    @classmethod
    def read_only(cls, path: Path | str) -> "IntradayLedger":
        """Open an existing ledger read-only without creating or writing tables."""
        self = cls.__new__(cls)
        uri = f"file:{Path(path).resolve().as_posix()}?mode=ro"
        self.db = sqlite3.connect(uri, uri=True, timeout=5)
        self.db.row_factory = sqlite3.Row
        return self

    def close(self) -> None:
        self.db.close()

    def __del__(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass

    # ---- days ---------------------------------------------------------------
    def get_day(self, day: str) -> dict | None:
        r = self.db.execute("SELECT * FROM days WHERE day=?", (day,)).fetchone()
        return dict(r) if r else None

    def ensure_day(self, day: str, start_equity: float | None = None) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO days(day, start_equity, stopped) VALUES (?,?,0)",
                (day, start_equity),
            )

    def set_start_equity(self, day: str, equity: float) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO days(day, start_equity, stopped) VALUES (?,?,0)", (day, equity))
            self.db.execute("UPDATE days SET start_equity=? WHERE day=? AND start_equity IS NULL", (equity, day))

    def set_end_equity(self, day: str, equity: float) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO days(day, end_equity, stopped) VALUES (?,?,0)", (day, equity))
            self.db.execute("UPDATE days SET end_equity=? WHERE day=?", (equity, day))

    def set_day_stopped(self, day: str, stopped: bool = True, note: str | None = None) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO days(day, stopped) VALUES (?,0)", (day,))
            self.db.execute(
                "UPDATE days SET stopped=?, note=COALESCE(?, note) WHERE day=?",
                (int(bool(stopped)), note, day),
            )

    def recent_days(self, limit: int = 90) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM days ORDER BY day DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ---- decisions ----------------------------------------------------------
    def record_decision(
        self,
        day: str,
        check_minute: int,
        signal: str,
        price: float | None,
        upper: float | None,
        lower: float | None,
        vwap: float | None,
        sigma: float | None,
        size: float | None,
        action: str,
        ts_utc: str | None = None,
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO decisions("
                "day, check_minute, signal, price, upper, lower, vwap, sigma, size, action, ts_utc"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (day, int(check_minute), signal, price, upper, lower, vwap, sigma, size, action, ts_utc or _now_iso()),
            )

    def get_decision(self, day: str, check_minute: int) -> dict | None:
        r = self.db.execute(
            "SELECT * FROM decisions WHERE day=? AND check_minute=?",
            (day, int(check_minute)),
        ).fetchone()
        return dict(r) if r else None

    def decisions_for(self, day: str) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM decisions WHERE day=? ORDER BY check_minute",
                (day,),
            )
        ]

    def last_decision(self) -> dict | None:
        r = self.db.execute(
            "SELECT * FROM decisions ORDER BY day DESC, check_minute DESC LIMIT 1"
        ).fetchone()
        return dict(r) if r else None

    # ---- orders -------------------------------------------------------------
    def add_planned_order(
        self,
        cid: str,
        day: str,
        minute: int,
        side: str,
        notional: float | None,
        qty: float | None,
        reason: str,
        bid: float | None = None,
        ask: float | None = None,
        ts_utc: str | None = None,
    ) -> None:
        now = ts_utc or _now_iso()
        with self.db:
            self.db.execute(
                "INSERT INTO orders("
                "cid, day, minute, side, notional, qty, reason, status, bid, ask, updated_utc"
                ") VALUES (?,?,?,?,?,?,?, 'planned', ?,?,?)",
                (cid, day, int(minute), side, notional, qty, reason, bid, ask, now),
            )

    def mark_order_submitted(self, cid: str, broker_id: str | None = None, ts_utc: str | None = None) -> None:
        now = ts_utc or _now_iso()
        with self.db:
            self.db.execute(
                "UPDATE orders SET status='submitted', broker_id=COALESCE(?, broker_id), "
                "submitted_utc=COALESCE(submitted_utc, ?), updated_utc=? WHERE cid=?",
                (broker_id, now, now, cid),
            )

    def update_order_status(
        self,
        cid: str,
        status: str,
        broker_id: str | None = None,
        filled_qty: float | None = None,
        filled_price: float | None = None,
        ts_utc: str | None = None,
    ) -> None:
        st = normalize_status(status)
        now = ts_utc or _now_iso()
        with self.db:
            self.db.execute(
                "UPDATE orders SET status=?, broker_id=COALESCE(?, broker_id), "
                "filled_qty=COALESCE(?, filled_qty), filled_price=COALESCE(?, filled_price), "
                "updated_utc=? WHERE cid=?",
                (st, broker_id, filled_qty, filled_price, now, cid),
            )

    def get_order(self, cid: str) -> dict | None:
        r = self.db.execute("SELECT * FROM orders WHERE cid=?", (cid,)).fetchone()
        return dict(r) if r else None

    def orders_for(self, day: str) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM orders WHERE day=? ORDER BY minute, cid",
                (day,),
            )
        ]

    def non_final_orders(self, day: str | None = None) -> list[dict]:
        marks = ",".join("?" * len(FINAL_STATUSES))
        params: list = list(FINAL_STATUSES)
        q = f"SELECT * FROM orders WHERE status NOT IN ({marks})"
        if day is not None:
            q += " AND day=?"
            params.append(day)
        q += " ORDER BY day, minute, cid"
        return [dict(r) for r in self.db.execute(q, params)]

    def exit_order_count(self, day: str) -> int:
        r = self.db.execute(
            "SELECT COUNT(*) FROM orders WHERE day=? AND side='sell'",
            (day,),
        ).fetchone()
        return int(r[0]) if r else 0

    def recent_orders(self, limit: int = 5) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM orders ORDER BY day DESC, updated_utc DESC, cid DESC LIMIT ?",
                (limit,),
            )
        ]

    # ---- state --------------------------------------------------------------
    def get_state(self, key: str, default=None):
        r = self.db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def set_state(self, key: str, value) -> None:
        with self.db:
            if value is None:
                self.db.execute("DELETE FROM state WHERE key=?", (key,))
            else:
                self.db.execute(
                    "INSERT OR REPLACE INTO state(key, value) VALUES (?,?)",
                    (key, json.dumps(value)),
                )

    # ---- events -------------------------------------------------------------
    def log_event(self, day: str, level: str, kind: str, message: str, ts_utc: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO events(ts_utc, day, level, kind, message) VALUES (?,?,?,?,?)",
                (ts_utc or _now_iso(), day, level, kind, message),
            )

    def events_for(self, day: str) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM events WHERE day=? ORDER BY ts_utc, rowid",
                (day,),
            )
        ]

    def events_since(self, start_day: str) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM events WHERE day>=? ORDER BY day, ts_utc, rowid",
                (start_day,),
            )
        ]

    def recent_events(self, limit: int = 5) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM events ORDER BY day DESC, ts_utc DESC, rowid DESC LIMIT ?",
                (limit,),
            )
        ]
