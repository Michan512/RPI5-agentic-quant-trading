"""
Read-only status snapshot for dashboards (e.g. pimon).

Never writes to the ledger, never places orders, and never prints secrets or .env values.

    python -m live.status [--fake] [--no-broker] [--pretty]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from live import config, payout
from live.engine.calendar import is_trading_day
from live.gate3_thresholds import MIN_MONTHS_FIRST_GO_LIVE
from live.ledger.db import Ledger
from live.risk.limits import DEFAULT_LIMITS, RiskLimits

NY = ZoneInfo("America/New_York")


def next_run(now: datetime | None = None) -> dict:
    """Next scheduled daily run (16:45 America/New_York on weekdays)."""
    now = now or datetime.now(timezone.utc)
    n = now.astimezone(NY)
    day = n.date()
    if datetime.combine(day, time(16, 45), tzinfo=NY) <= n:
        day += timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    cand = datetime.combine(day, time(16, 45), tzinfo=NY)
    return {
        "utc": cand.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "is_trading_day": bool(is_trading_day(pd.Timestamp(day))),
    }


def _latest_run(ledger: Ledger) -> dict | None:
    r = ledger.db.execute(
        "SELECT run_date, status, note, finished_utc, transition_pending "
        "FROM runs ORDER BY run_date DESC LIMIT 1"
    ).fetchone()
    return dict(r) if r else None


def _latest_ledger_equity(ledger: Ledger) -> tuple[float, float]:
    r = ledger.db.execute("SELECT equity, cash FROM equity ORDER BY run_date DESC LIMIT 1").fetchone()
    if r:
        return float(r[0]), float(r[1])
    dep = ledger.net_deposits()
    return dep, dep


def _broker_snapshot(broker, ledger: Ledger) -> tuple[str, float, float, float | None, list[dict], str | None]:
    if broker is None:
        eq, cash = _latest_ledger_equity(ledger)
        pos = [
            {
                "symbol": sym, "qty": qty, "avg_entry_price": None, "current_price": None,
                "market_value": None, "weight": None, "unrealized_pl": None,
                "unrealized_plpc": None, "change_today_pct": None,
            }
            for sym, qty in sorted(ledger.positions_from_fills().items())
        ]
        return "ledger", eq, cash, None, pos, None

    try:
        if hasattr(broker, "account_detail"):
            ad = broker.account_detail()
            eq, cash, last_eq = float(ad["equity"]), float(ad["cash"]), ad.get("last_equity")
        else:
            a = broker.account()
            eq, cash, last_eq = float(a.equity), float(a.cash), None

        if hasattr(broker, "position_details"):
            raw_pos = broker.position_details()
            pos = []
            for p in raw_pos:
                mv = p.get("market_value")
                pos.append({
                    "symbol": p["symbol"],
                    "qty": p.get("qty"),
                    "avg_entry_price": p.get("avg_entry_price"),
                    "current_price": p.get("current_price"),
                    "market_value": mv,
                    "weight": (mv / eq) if (mv is not None and eq > 0) else None,
                    "unrealized_pl": p.get("unrealized_pl"),
                    "unrealized_plpc": p.get("unrealized_plpc"),
                    "change_today_pct": p.get("change_today"),
                })
        else:
            marks = getattr(broker, "marks", {})
            pos = []
            for sym, qty in sorted(broker.positions().items()):
                px = marks.get(sym)
                mv = qty * px if px is not None else None
                pos.append({
                    "symbol": sym, "qty": qty, "avg_entry_price": None, "current_price": px,
                    "market_value": mv, "weight": (mv / eq) if (mv is not None and eq > 0) else None,
                    "unrealized_pl": None, "unrealized_plpc": None, "change_today_pct": None,
                })
        pos.sort(key=lambda x: x["symbol"])
        return "broker", eq, cash, last_eq, pos, None
    except Exception as e:
        eq, cash = _latest_ledger_equity(ledger)
        pos = [
            {
                "symbol": sym, "qty": qty, "avg_entry_price": None, "current_price": None,
                "market_value": None, "weight": None, "unrealized_pl": None,
                "unrealized_plpc": None, "change_today_pct": None,
            }
            for sym, qty in sorted(ledger.positions_from_fills().items())
        ]
        return "ledger", eq, cash, None, pos, f"{type(e).__name__}: {e}"[:300]


def _enrich_orders(ledger: Ledger, broker) -> list[dict]:
    rows = ledger.recent_orders(20)
    out = []
    lookups = 0
    for r in rows:
        status = r.get("broker_status") or r["status"]
        filled_qty = r.get("filled_qty")
        filled_price = r.get("filled_price")
        source = "ledger"
        if (
            broker is not None
            and lookups < 10
            and r["status"] == "submitted"
            and r.get("broker_status") not in Ledger.FINAL_STATUSES
        ):
            lookups += 1
            try:
                bo = broker.get_order(r["client_order_id"])
            except Exception:
                bo = None
            if bo:
                status = bo.get("status") or status
                if bo.get("filled_qty"):
                    filled_qty = bo.get("filled_qty")
                if bo.get("filled_price") is not None:
                    filled_price = bo.get("filled_price")
                source = "broker"
        out.append({
            "run_date": r["run_date"],
            "side": r["side"],
            "ticker": r["ticker"],
            "notional": r.get("notional"),
            "qty": r.get("qty"),
            "status": status,
            "filled_qty": filled_qty,
            "filled_price": filled_price,
            "source": source,
        })
    return out


def _state_banner(*, disabled: bool, kill_switch: bool, paused: bool, last_run: dict | None,
                  heartbeat: dict | None, broker_error: str | None, now: datetime) -> tuple[str, str]:
    if disabled:
        return "bad", "Hard stop hit: trading disabled"
    if kill_switch:
        return "bad", "Kill switch ON"
    if paused:
        return "warn", "Paused: manual resume needed"
    if last_run and last_run.get("status") == "failed":
        return "bad", "Last run failed"
    if heartbeat and heartbeat.get("written_utc"):
        try:
            hb_dt = datetime.fromisoformat(heartbeat["written_utc"])
            if hb_dt.tzinfo is None:
                hb_dt = hb_dt.replace(tzinfo=timezone.utc)
            age_days = (now - hb_dt).total_seconds() / 86400
            if age_days > 4:
                return "warn", f"No run for {int(age_days)} days"
        except ValueError:
            pass
    if broker_error:
        return "warn", "Broker unreachable: showing ledger values"
    return "ok", "Running normally"


def build_status(ledger: Ledger, broker, *, kill_switch: bool, heartbeat: dict | None,
                 approved: list, shadows: list, limits: RiskLimits = DEFAULT_LIMITS,
                 now: datetime | None = None, mode: str = "paper", version: str = "",
                 broker_init_error: str | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    raw_last = _latest_run(ledger)
    transition_pending = bool(raw_last and raw_last.get("transition_pending"))
    last_run = (
        {k: raw_last[k] for k in ("run_date", "status", "note", "finished_utc")}
        if raw_last else None
    )

    paused = ledger.get_flag("paused")
    disabled = ledger.get_flag("disabled")
    promotion = ledger.get_value("promotion")

    source, eq, cash, last_eq, positions, b_err = _broker_snapshot(broker, ledger)
    broker_error = b_err or broker_init_error
    if source == "broker":
        # Payouts set aside but not withdrawn sit in the broker's cash; the ledger already excludes them.
        held_amt = payout.held(ledger)
        eq, cash = eq - held_amt, cash - held_amt
        last_eq = last_eq - held_amt if last_eq is not None else None

    net_dep = ledger.net_deposits()
    total_pl = eq - net_dep
    total_pl_pct = (total_pl / net_dep) if net_dep else None
    today_pl = (eq - last_eq) if last_eq is not None else None
    today_pl_pct = (today_pl / last_eq) if (today_pl is not None and last_eq) else None

    hist = ledger.equity_history()
    adj_hist = payout.flow_adjusted_history(hist, ledger.cash_flows(), "9999-12-31")
    peak = max(adj_hist + [eq]) if hist else eq
    drawdown_pct = (eq / peak - 1.0) if peak > 0 else 0.0
    headroom = limits.hard_stop_loss + total_pl
    invested_pct = (1.0 - cash / eq) if eq > 0 else 0.0

    eq_history = [[d, v] for d, v in hist]
    today_ny = str(now.astimezone(NY).date())
    if source == "broker" and (not eq_history or today_ny > eq_history[-1][0]):
        eq_history.append([today_ny, round(eq, 2)])

    strat_names = [e["strategy"] for e in approved]
    if promotion and promotion.get("strategy") and promotion["strategy"] not in strat_names:
        strat_names.append(promotion["strategy"])
    targets = {}
    for name in strat_names:
        t = ledger.latest_targets(name)
        if t is not None:
            targets[name] = t

    shadow_rows = ledger.shadow_summary()
    shadow_list = []
    for s in shadow_rows:
        days_span = (pd.Timestamp(s["last"]) - pd.Timestamp(s["first"])).days
        shadow_list.append({
            "strategy": s["strategy"],
            "first": s["first"],
            "last": s["last"],
            "days": int(s["days"]),
            "months": round(days_span / 30.44, 1),
            "months_needed": MIN_MONTHS_FIRST_GO_LIVE,
        })

    level, text = _state_banner(
        disabled=disabled, kill_switch=kill_switch, paused=paused,
        last_run=last_run, heartbeat=heartbeat, broker_error=broker_error, now=now,
    )

    payout_list = payout.payouts(ledger)
    last_payout = (
        {"date": payout_list[-1][0], "amount": round(payout_list[-1][1], 2)}
        if payout_list else None
    )

    return {
        "ok": True,
        "generated_utc": now.isoformat(timespec="seconds"),
        "mode": mode,
        "version": version,
        "state": {
            "level": level,
            "text": text,
            "kill_switch": bool(kill_switch),
            "paused": bool(paused),
            "disabled": bool(disabled),
            "transition_pending": transition_pending,
            "promotion": promotion,
        },
        "last_run": last_run,
        "next_run": next_run(now),
        "heartbeat": heartbeat,
        "account": {
            "source": source,
            "equity": round(eq, 2),
            "cash": round(cash, 2),
            "last_equity": round(last_eq, 2) if last_eq is not None else None,
            "net_deposits": round(net_dep, 2),
            "total_pl": round(total_pl, 2),
            "total_pl_pct": total_pl_pct,
            "today_pl": round(today_pl, 2) if today_pl is not None else None,
            "today_pl_pct": today_pl_pct,
            "peak_equity": round(peak, 2),
            "drawdown_pct": drawdown_pct,
            "drawdown_pause_pct": limits.drawdown_pause,
            "hard_stop_loss": limits.hard_stop_loss,
            "hard_stop_headroom": round(headroom, 2),
            "invested_pct": invested_pct,
        },
        "broker_error": broker_error,
        "positions": positions,
        "targets": targets,
        "approved": approved,
        "equity_history": eq_history,
        "orders": _enrich_orders(ledger, broker),
        "events": ledger.recent_events(15),
        "shadows": shadow_list,
        "payout": {
            "floor": round(payout.floor(ledger), 2),
            "held": round(payout.held(ledger), 2),
            "paid_total": round(payout.paid_total(ledger), 2),
            "last_payout": last_payout,
            "paused": bool(ledger.get_flag("payout_paused")),
        },
    }


def _git_version() -> str:
    try:
        r = subprocess.run(
            ["git", "describe", "--tags", "--always"],
            cwd=config.LIVE_DIR.parent, capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Read-only trading status snapshot (JSON)")
    ap.add_argument("--fake", action="store_true", help="read the laptop simulated ledger/broker")
    ap.add_argument("--no-broker", action="store_true", help="skip broker query; use ledger values only")
    ap.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    args = ap.parse_args(argv)

    try:
        ledger_path = config.FAKE_LEDGER_PATH if args.fake else config.LEDGER_PATH
        if not ledger_path.exists():
            print(json.dumps({"ok": False, "error": "no ledger yet"}))
            return

        ledger = Ledger.read_only(ledger_path)
        try:
            broker = None
            broker_init_error = None
            if not args.no_broker:
                if args.fake:
                    from live.broker.fake import FakeBroker
                    broker = FakeBroker.load(config.FAKE_BROKER_PATH)
                else:
                    try:
                        from live.check_broker import pi_broker
                        broker = pi_broker()
                    except Exception as e:
                        broker_init_error = f"{type(e).__name__}: {e}"[:300]

            hb = None
            if config.HEARTBEAT.exists():
                try:
                    hb = json.loads(config.HEARTBEAT.read_text())
                except Exception:
                    hb = None

            out = build_status(
                ledger, broker,
                kill_switch=config.KILL_SWITCH.exists(),
                heartbeat=hb,
                approved=config.load_approved(),
                shadows=config.load_shadows(),
                mode="fake" if args.fake else "paper",
                version=_git_version(),
                broker_init_error=broker_init_error,
            )
        finally:
            ledger.close()

        print(json.dumps(out, default=str, indent=2 if args.pretty else None))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}))
        sys.exit(1)


if __name__ == "__main__":
    main()
