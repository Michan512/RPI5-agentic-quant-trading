"""Ledger-only report for the intraday QQQ paper account."""

from __future__ import annotations

import argparse

from live.intraday import settings as S
from live.intraday.engine import _measured_costs_bp
from live.intraday.ledger import IntradayLedger


def build_report(ledger: IntradayLedger, days: int = 90) -> str:
    """Summarize daily results, trades, win rate, measured cost/side, worst fall, and warnings."""
    day_rows = ledger.recent_days(days)
    if not day_rows:
        return "Intraday report: no trading days recorded."

    lines = [f"Intraday report (last {len(day_rows)} day(s))", ""]
    lines.append(f"{'Day':10s} {'Result $':>10s} {'Result %':>9s} {'Fills':>6s} {'Cost bp':>8s} {'Note'}")

    total_pnl = 0.0
    total_trades = 0
    traded_days = 0
    winning_days = 0
    all_costs: list[float] = []
    peak = 0.0
    worst_dd = 0.0
    first_start: float | None = None

    for r in day_rows:
        d = r["day"]
        start_eq = r.get("start_equity")
        end_eq = r.get("end_equity")
        orders = ledger.orders_for(d)
        filled = [o for o in orders if (o["filled_qty"] or 0.0) > 0.0]
        costs = _measured_costs_bp(filled)
        all_costs.extend(costs)
        total_trades += len(filled)

        if start_eq is not None and first_start is None:
            first_start = float(start_eq)

        pnl_str = "n/a"
        pct_str = "n/a"
        if start_eq is not None and end_eq is not None:
            pnl = float(end_eq) - float(start_eq)
            pct = (pnl / float(start_eq) * 100.0) if start_eq else 0.0
            total_pnl += pnl
            pnl_str = f"{pnl:+,.2f}"
            pct_str = f"{pct:+.2f}%"
            if filled:
                traded_days += 1
                if pnl > 0:
                    winning_days += 1
            peak = max(peak, float(start_eq), float(end_eq))
            if peak > 0:
                worst_dd = min(worst_dd, float(end_eq) / peak - 1.0)

        cost_str = f"{sum(costs) / len(costs):.1f}" if costs else "n/a"
        note = r.get("note") or ("stopped" if r.get("stopped") else "")
        lines.append(f"{d:10s} {pnl_str:>10s} {pct_str:>9s} {len(filled):>6d} {cost_str:>8s} {note}")

    total_pct = (total_pnl / first_start * 100.0) if first_start else 0.0
    win_rate = f"{winning_days / traded_days * 100.0:.1f}%" if traded_days else "n/a"
    avg_cost = f"{sum(all_costs) / len(all_costs):.1f} bp" if all_costs else "n/a"
    lines.append("")
    lines.append(
        f"Total: ${total_pnl:+,.2f} ({total_pct:+.2f}%) | fills (buys + sells): {total_trades} | "
        f"win rate (traded days): {win_rate} | avg cost/side: {avg_cost} | worst fall: {worst_dd * 100.0:.2f}%"
    )

    events = ledger.events_since(day_rows[0]["day"])
    warn_events = [e for e in events if e["level"] in ("warning", "error", "critical")]
    if warn_events:
        lines.append("")
        lines.append(f"Warnings / errors ({len(warn_events)}):")
        for e in warn_events:
            lines.append(f"  {e['day']} {e['level']:8s} {e['kind']}: {e['message']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Print the intraday QQQ ledger report.")
    ap.add_argument("--days", type=int, default=90, help="number of recent days to include")
    args = ap.parse_args(argv)
    if not S.LEDGER.exists():
        print("Intraday report: ledger does not exist yet.")
        return 0
    ledger = IntradayLedger.read_only(S.LEDGER)
    try:
        print(build_report(ledger, days=args.days))
        return 0
    finally:
        ledger.close()


if __name__ == "__main__":
    raise SystemExit(main())
