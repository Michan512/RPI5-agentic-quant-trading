"""
Historical study of the profit-payout rule on buy-and-hold SPY (the live rule pays yearly;
monthly, quarterly and half-yearly are shown for comparison).

This describes a cash-flow policy on an existing benchmark (buy-and-hold SPY);
it tests no strategy idea and tunes nothing, so it adds no trials.

Usage (from the repo root):
    python -m research.run_payout_study
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from live.payout import DEFAULT_PAYOUT
from research.data import deep_history
from research.data.loader import load_panel
from research.data.splits import PERIODS
from live.engine.calendar import trading_days
from research.engine import settings as S
from shared.universe import SURVIVORSHIP_NOTE, etf

OUT_DIR = Path(__file__).resolve().parent / "trials"
DEFAULT_COST_RATE = (S.FEE_BPS + S.SLIPPAGE_BPS) / 1e4
PERIOD_KEYS = {
    "monthly": lambda d: (d.year, d.month),
    "quarterly": lambda d: (d.year, (d.month - 1) // 3),
    "half-year": lambda d: (d.year, d.month > 6),
    "yearly": lambda d: d.year,
}


def simulate(
    close: pd.Series,
    open_: pd.Series,
    start,
    end,
    initial: float = S.INITIAL_CASH,
    min_payout: float = DEFAULT_PAYOUT.min_payout,
    cost_rate: float = DEFAULT_COST_RATE,
    frequency: str = DEFAULT_PAYOUT.frequency,
) -> dict:
    """Simulate buy-and-hold with profit payouts above `initial`, checked at the end of each
    period: "monthly", "quarterly", "half-year" or "yearly"."""
    period = PERIOD_KEYS[frequency]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    idx = close.index[(close.index >= start_ts) & (close.index <= end_ts)]
    c = close.loc[idx]
    o = open_.reindex(idx)
    valid = c.notna() & o.notna() & (c > 0) & (o > 0)
    dates = idx[valid]
    if len(dates) < 2:
        raise ValueError("simulation window has fewer than 2 valid trading days")

    open0 = float(o.loc[dates[0]])
    shares = initial / (open0 * (1.0 + cost_rate))
    bh_shares = shares
    cash = 0.0
    pending_payout = 0.0

    payouts: list[tuple[pd.Timestamp, float]] = []
    equity: dict[pd.Timestamp, float] = {}
    bh_equity: dict[pd.Timestamp, float] = {}

    # The window's last day can be a period end too: look up the next trading day on the exchange
    # calendar (dates only, no prices), so the final year's payout isn't silently skipped.
    after = trading_days(dates[-1] + pd.Timedelta(days=1), dates[-1] + pd.Timedelta(days=10))
    last_is_period_end = len(after) > 0 and period(dates[-1]) != period(after[0])

    for i, d in enumerate(dates):
        if pending_payout > 0.0:
            op = float(o.loc[d])
            q = min(shares, pending_payout / (op * (1.0 - cost_rate)))
            shares -= q
            pending_payout = 0.0

        cl = float(c.loc[d])
        value = shares * cl + cash
        equity[d] = value
        bh_equity[d] = bh_shares * cl

        period_end = period(d) != period(dates[i + 1]) if i < len(dates) - 1 else last_is_period_end
        if period_end:
            excess = value - initial
            if excess >= min_payout:
                amt = math.floor((excess + 1e-9) * 100) / 100.0
                payouts.append((d, amt))
                pending_payout = amt

    if pending_payout > 0.0:            # paid on the last day: the sale falls after the window
        equity[dates[-1]] -= pending_payout

    return {
        "payouts": payouts,
        "equity": pd.Series(equity, name="equity"),
        "buy_hold": pd.Series(bh_equity, name="buy_hold"),
    }


def _longest_dry_spell(dates: pd.DatetimeIndex, payouts: list[tuple[pd.Timestamp, float]]) -> tuple[str | None, str | None, int]:
    months = list(dates.to_period("M").unique())
    paying = {d.to_period("M") for d, _ in payouts}
    best_len = 0
    best_start: pd.Period | None = None
    best_end: pd.Period | None = None
    cur_len = 0
    cur_start: pd.Period | None = None

    for m in months:
        if m in paying:
            cur_len = 0
            cur_start = None
        else:
            if cur_len == 0:
                cur_start = m
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
                best_end = m

    return (
        str(best_start) if best_start is not None else None,
        str(best_end) if best_end is not None else None,
        best_len,
    )


def summarize_sim(res: dict) -> dict:
    """Compute summary metrics and calendar-year table for a simulate() result."""
    eq: pd.Series = res["equity"]
    bh: pd.Series = res["buy_hold"]
    plist: list[tuple[pd.Timestamp, float]] = res["payouts"]

    total_paid = sum(amt for _, amt in plist)
    ending = float(eq.iloc[-1])
    bh_ending = float(bh.iloc[-1])
    delivered = total_paid + ending

    months_total = len(eq.index.to_period("M").unique())
    months_paying = len(plist)
    avg_payout = (total_paid / months_paying) if months_paying else 0.0
    max_payout, max_date = max(((amt, d) for d, amt in plist), default=(0.0, None))
    dry_start, dry_end, dry_len = _longest_dry_spell(eq.index, plist)
    lowest_val = float(eq.min())
    lowest_date = eq.idxmin()

    paid_by_year: dict[int, float] = {}
    for d, amt in plist:
        paid_by_year[d.year] = paid_by_year.get(d.year, 0.0) + amt

    years = []
    for y in sorted(eq.index.year.unique()):
        year_end_bal = float(eq[eq.index.year == y].iloc[-1])
        if plist and plist[-1][0] == eq.index[-1] and y == eq.index[-1].year:
            year_end_bal += plist[-1][1]    # same basis as other rows: before that day's payout
        years.append({
            "year": int(y),
            "paid": paid_by_year.get(int(y), 0.0),
            "ending_balance": year_end_bal,
        })

    return {
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
        "total_paid": total_paid,
        "ending_balance": ending,
        "bh_ending": bh_ending,
        "total_delivered": delivered,
        "months_paying": months_paying,
        "months_total": months_total,
        "avg_payout": avg_payout,
        "max_payout": max_payout,
        "max_payout_date": str(max_date.date()) if max_date is not None else None,
        "dry_start": dry_start,
        "dry_end": dry_end,
        "dry_months": dry_len,
        "lowest_balance": lowest_val,
        "lowest_date": str(lowest_date.date()),
        "years": years,
    }


def _format_section(title: str, s: dict, note: str | None = None) -> list[str]:
    lines = [f"## {title} ({s['start']} to {s['end']})", ""]
    if note:
        lines += [note, ""]
    dry = (
        f"{s['dry_months']} months ({s['dry_start']} to {s['dry_end']})"
        if s["dry_months"] > 0
        else "0 months"
    )
    max_str = (
        f"${s['max_payout']:,.2f} ({s['max_payout_date']})"
        if s["max_payout_date"]
        else "$0.00"
    )
    diff = s["total_delivered"] - s["bh_ending"]
    lines += [
        f"- Total paid out: **${s['total_paid']:,.2f}**",
        f"- Ending balance (with payouts): **${s['ending_balance']:,.2f}**",
        f"- Ending balance (plain buy-and-hold): **${s['bh_ending']:,.2f}**",
        f"- Total value delivered (paid + ending): **${s['total_delivered']:,.2f}** "
        f"({diff:+,.2f} vs plain buy-and-hold)",
        f"- Paying months: **{s['months_paying']} / {s['months_total']}** "
        f"(average payout in paying months: ${s['avg_payout']:,.2f})",
        f"- Biggest single payout: **{max_str}**",
        f"- Longest stretch with no payout: **{dry}**",
        f"- Lowest balance: **${s['lowest_balance']:,.2f}** ({s['lowest_date']})",
        "",
        "| Year | Paid out | Balance on the last day (before that day's payout) |",
        "|---|---:|---:|",
    ]
    for row in s["years"]:
        lines.append(
            f"| {row['year']} | ${row['paid']:,.2f} | ${row['ending_balance']:,.2f} |"
        )
    lines.append("")
    return lines


def build_report() -> str:
    spy = etf("broad_index")
    panel = load_panel()

    runs: list[tuple[str, dict, str | None]] = []
    windows: list[tuple[str, pd.Series, pd.Series, object, object]] = []
    for label, (start, end) in (
        ("Research 2007-2019", PERIODS["research"]),
        ("Validation 2020-2023", PERIODS["validation"]),
    ):
        sim = simulate(panel["close"][spy], panel["open"][spy], start, end)
        runs.append((label, summarize_sim(sim), None))
        windows.append((label, panel["close"][spy], panel["open"][spy], start, end))
    windows.append(("Research + validation 2007-2023", panel["close"][spy], panel["open"][spy],
                    PERIODS["research"][0], PERIODS["validation"][1]))

    deep_note: str | None = None
    try:
        dp = deep_history.build_panel()
    except Exception as e:
        deep_note = f"Deep history runs skipped (data unavailable: {type(e).__name__}: {e})."
    else:
        for label, (start, end) in (
            ("Deep history 1962-2005", deep_history.DEEP_PERIOD),
            ("Deep history, starting Jan 2000", ("2000-01-01", "2005-12-31")),
        ):
            sim = simulate(dp["close"][spy], dp["open"][spy], start, end)
            windows.append((label, dp["close"][spy], dp["open"][spy], start, end))
            runs.append((
                label,
                summarize_sim(sim),
                "Note: deep-history data has no separate open prices (opens equal closes), "
                "so payout sales fill one day later at the next day's close.",
            ))

    lines = [
        "# Profit Payout Study (Buy-and-Hold SPY)",
        "",
        "Generated by `python -m research.run_payout_study`. Not a trial: this evaluates a fixed "
        "cash-flow rule on buy-and-hold SPY and tunes nothing.",
        "",
        "**Rule & assumptions:**",
        f"- Profits-only rule: floor = **${S.INITIAL_CASH:,.0f}** starting deposit (never touches deposited money).",
        f"- Live rule: **{DEFAULT_PAYOUT.frequency}** check on the last trading day of the period; minimum payout "
        f"**${DEFAULT_PAYOUT.min_payout:,.0f}** (smaller excesses stay invested). The sections below use it; the first "
        "table compares other check frequencies.",
        f"- Trading costs included ({S.FEE_BPS:.0f} bp fee + {S.SLIPPAGE_BPS:.0f} bp slippage per side); "
        "payout sales execute at the next trading day's open.",
        "- Figures are before tax, before any broker withdrawal or currency conversion fees, and in nominal "
        "US dollars (no inflation adjustment).",
        "",
    ]

    lines += ["## Which check frequency pays the most?", "",
              "Total = paid out + balance at the end. 'Years with $0' = calendar years with no payout.", ""]
    for label, close, open_, start, end in windows:
        lines += [f"**{label}**", "", "| Check | Paid out | End balance | Total | Years with $0 |",
                  "|---|---:|---:|---:|---:|"]
        for freq in PERIOD_KEYS:
            sm = summarize_sim(simulate(close, open_, start, end, frequency=freq))
            zero = sum(1 for r in sm["years"] if r["paid"] == 0)
            lines.append(f"| {freq} | ${sm['total_paid']:,.0f} | ${sm['ending_balance']:,.0f} | "
                         f"${sm['total_paid'] + sm['ending_balance']:,.0f} | {zero} of {len(sm['years'])} |")
        lines.append("")

    for title, summary, note in runs:
        lines.extend(_format_section(title, summary, note=note))

    if deep_note:
        lines += ["## Deep history", "", deep_note, ""]

    lines += ["---", "", SURVIVORSHIP_NOTE, ""]
    return "\n".join(lines)


def main() -> None:
    report = build_report()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "payout_study.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
