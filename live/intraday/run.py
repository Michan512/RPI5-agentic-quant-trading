"""CLI entry point for the intraday QQQ timer engine (paper trading only)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import fcntl
except ImportError:                    # Windows
    fcntl = None

from live import config
from live.check_broker import load_pi_env
from live.intraday import settings as S
from live.intraday.engine import IntradayEngine
from live.intraday.ledger import IntradayLedger
from live.intraday.market import AlpacaMarket
from live.notify import Notifier, ping_heartbeat
from shared.noise_area import SYMBOL

NY = ZoneInfo("America/New_York")
LOCK_STALE_SECONDS = 55        # systemd kills a run after 50 s, so an older lock belongs to a dead run
CRASH_ALERT_EVERY_S = 3600     # at most one crash alert an hour (the timer calls about 80 times a day)


@contextmanager
def file_lock(lock_path: Path, stale_seconds: int = LOCK_STALE_SECONDS):
    """Yield True if this process got the lock. On the Pi the kernel holds it (flock), so it ends with the process and
    no clock is involved. Windows (tests only) uses a lock file that counts as abandoned after stale_seconds."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is not None:
        with open(lock_path, "a", encoding="utf-8") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                yield False
                return
            yield True                 # closing the file releases the lock; the file itself stays
        return
    fd = None
    for attempt in (1, 2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if attempt == 1 and age > stale_seconds:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
                continue
            yield False
            return
    try:
        if fd is not None:
            os.write(fd, f"{os.getpid()} {time.time():.0f}\n".encode("utf-8"))
            os.close(fd)
            fd = None
        yield True
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


class DryRunIntradayBroker:
    """Wraps a broker so reads pass through and orders are logged, never sent."""

    def __init__(self, inner, market):
        self.inner = inner
        self.market = market
        self._orders: dict[str, dict] = {}
        self._seq = 0

    def account(self):
        return self.inner.account()

    def positions(self):
        return self.inner.positions()

    def calendar(self, start: str, end: str) -> dict[str, tuple[int, int]]:
        return self.inner.calendar(start, end)

    def cancel_order(self, broker_id: str) -> None:
        print(f"  [dry-run] would cancel order {broker_id}")

    def submit_order(
        self,
        symbol: str,
        side: str,
        client_order_id: str,
        notional: float | None = None,
        qty: float | None = None,
    ) -> dict:
        self._seq += 1
        amount = f"${notional:,.2f}" if notional is not None else f"{qty:.6f} sh"
        print(f"  [dry-run] would {side.upper():4s} {symbol:6s} {amount:>14s}  id={client_order_id}")
        q = None
        try:
            q = self.market.quote()
        except Exception:
            pass
        px = (q[0] + q[1]) / 2.0 if q else 1.0
        fq = float(qty) if qty is not None else float(notional) / px
        oid = f"dry-{self._seq}"
        self._orders[client_order_id] = {
            "id": oid,
            "client_order_id": client_order_id,
            "status": "filled",
            "filled_qty": fq,
            "filled_price": px,
        }
        return {"id": oid, "client_order_id": client_order_id, "status": "filled"}

    def get_order(self, client_order_id: str) -> dict | None:
        if client_order_id in self._orders:
            return dict(self._orders[client_order_id])
        return self.inner.get_order(client_order_id)


def crash_alert_due(marker: Path, now: float | None = None) -> bool:
    """True at most once per CRASH_ALERT_EVERY_S; remembers the last alert in a marker file."""
    now = time.time() if now is None else now
    try:
        if now - float(marker.read_text(encoding="utf-8")) < CRASH_ALERT_EVERY_S:
            return False
    except (OSError, ValueError):
        pass
    try:
        marker.write_text(str(now), encoding="utf-8")
    except OSError:
        pass
    return True


def _market() -> AlpacaMarket:
    from live.intraday.broker import intraday_data_client

    return AlpacaMarket(intraday_data_client(), symbol=SYMBOL,
                        quote_client=intraday_data_client(S.DEFAULT.quote_timeout_s))


def _write_heartbeat(path: Path, res) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "status": res.status,
                "message": res.message,
                "orders": list(res.orders),
                "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ),
        encoding="utf-8",
    )


def _cmd_status(ledger_path: Path) -> int:
    day = datetime.now(NY).date().isoformat()
    if ledger_path.exists():
        ledger = IntradayLedger.read_only(ledger_path)
    else:
        ledger = IntradayLedger(":memory:")
    try:
        orders = ledger.orders_for(day)
        qty = 0.0
        for o in orders:
            fq = float(o.get("filled_qty") or 0.0)
            if fq > 0:
                qty += fq if o["side"] == "buy" else -fq
        payload = {
            "day": day,
            "position": round(qty, 6),
            "paused": bool(ledger.get_state("paused", False)),
            "last_decision": ledger.last_decision(),
            "last_orders": ledger.recent_orders(5),
            "last_events": ledger.recent_events(5),
        }
        print(json.dumps(payload, indent=2))
        return 0
    finally:
        ledger.close()


def _cmd_resume(ledger_path: Path) -> int:
    from live.intraday.broker import intraday_broker

    broker = intraday_broker()
    acct = broker.account()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = IntradayLedger(ledger_path)
    try:
        ledger.set_state("paused", False)
        ledger.set_state("peak_equity", acct.equity)
        day = datetime.now(NY).date().isoformat()
        ledger.log_event(day, "info", "resume", f"pause cleared; peak reset to ${acct.equity:,.2f}")
        print(f"[intraday] resumed: pause cleared, peak reset to ${acct.equity:,.2f}")
        return 0
    finally:
        ledger.close()


def _cmd_check() -> int:
    from live.intraday.broker import intraday_broker

    broker = intraday_broker()
    acct = broker.account()
    pos = broker.positions()
    now_ny = datetime.now(NY)
    day = now_ny.date().isoformat()
    start = (now_ny.date() - timedelta(days=45)).isoformat()
    cal = broker.calendar(start, day)
    print(f"[intraday] connected to Alpaca PAPER: equity ${acct.equity:,.2f}, cash ${acct.cash:,.2f}")
    print(f"[intraday] {len(pos)} open position(s)" + (": " + ", ".join(f"{k} {v}" for k, v in pos.items()) if pos else ""))
    print(f"[intraday] calendar today ({day}): {cal.get(day, 'closed')}")
    market = _market()
    print(f"[intraday] quote {SYMBOL}: {market.quote()}")
    try:
        profiles, closes = market.history(day, cal)
        print(f"[intraday] history OK: {len(profiles)} full profile(s), {len(closes)} close(s)")
    except Exception as e:
        print(f"[intraday] WARNING: history check failed: {type(e).__name__}: {e}")
    return 0


def _maybe_ping_eod(ledger: IntradayLedger, day: str) -> None:
    url = os.environ.get("INTRADAY_HEALTHCHECK_URL", "")
    if not url:
        return
    if ledger.get_state(f"eod_done:{day}") and not ledger.get_state(f"eod_pinged:{day}"):
        ping_heartbeat(True, url=url)
        ledger.set_state(f"eod_pinged:{day}", True)


def _run_tick(dry_run: bool) -> int:
    from live.intraday.broker import intraday_broker

    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    with file_lock(S.LOCK) as acquired:
        if not acquired:
            print("[intraday] locked; exiting")
            return 0

        notifier = Notifier()
        try:
            broker = intraday_broker()
            market = _market()
            if dry_run:
                tmp_dir = Path(tempfile.mkdtemp(prefix="intraday_dry_"))
                tmp_db = tmp_dir / "intraday.db"
                if S.LEDGER.exists():
                    shutil.copyfile(S.LEDGER, tmp_db)
                ledger = IntradayLedger(tmp_db)
                broker_used = DryRunIntradayBroker(broker, market)
            else:
                ledger = IntradayLedger(S.LEDGER)
                broker_used = broker

            try:
                engine = IntradayEngine(
                    broker=broker_used,
                    market=market,
                    ledger=ledger,
                    clock=lambda: datetime.now(timezone.utc),
                    sleep=time.sleep,
                    kill_switch_path=config.KILL_SWITCH,
                    settings=S.DEFAULT,
                    notify=notifier.send,
                )
                res = engine.tick()
                print(f"[intraday] {res.status}: {res.message}")
                if not dry_run:
                    _write_heartbeat(S.HEARTBEAT, res)
                    day = datetime.now(NY).date().isoformat()
                    _maybe_ping_eod(ledger, day)
                return 0
            finally:
                ledger.close()
        except Exception as e:
            msg = f"Intraday CRASHED: {type(e).__name__}: {e}"
            print(f"[intraday] {msg}", file=sys.stderr)
            if not dry_run and crash_alert_due(S.STATE_CRASH):
                notifier.send(msg + " (further crash alerts are held back for an hour)")
            return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Intraday QQQ noise-area paper engine")
    ap.add_argument("--broker", choices=["alpaca"], help="paper broker to run")
    ap.add_argument("--dry-run", action="store_true", help="run on a temp ledger copy; send no orders")
    ap.add_argument("--status", action="store_true", help="print status JSON")
    ap.add_argument("--resume", action="store_true", help="clear paused flag and reset peak to current equity")
    ap.add_argument("--check", action="store_true", help="read-only broker and market-data check")
    args = ap.parse_args(argv)

    load_pi_env()
    if args.status:
        return _cmd_status(S.LEDGER)
    if args.resume:
        return _cmd_resume(S.LEDGER)
    if args.check:
        return _cmd_check()
    if args.broker == "alpaca":
        return _run_tick(dry_run=args.dry_run)
    ap.error("choose one of --broker alpaca, --status, --resume, or --check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
