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
from research.data import deep_history, dividends as div_data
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
    dividends: pd.DataFrame | None = None,
    pay_dividends: bool = False,
    withholding: float = 0.15,
) -> dict:
    """Simulate buy-and-hold with profit (and optionally dividend) payouts above `initial`,
    checked at the end of each period: "monthly", "quarterly", "half-year" or "yearly"."""
    period = PERIOD_KEYS[frequency]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    idx = close.index[(close.index >= start_ts) & (close.index <= end_ts)]
    c = close.loc[idx]
    o = open_.reindex(idx)
    valid = c.notna() & o.notna() & (c > 0) & (o > 0)
    dates = idx[valid]
    if len(dates) < 2:
        raise ValueError("simulation window has fewer than 2 valid trading days")

    ex_events: dict[pd.Timestamp, list[tuple[float, pd.Timestamp]]] = {}
    if dividends is not None and not dividends.empty:
        div_idx = pd.to_datetime(dividends.index).normalize()
        for ex_d, y_val in zip(div_idx, dividends["yield"].astype(float)):
            if ex_d < dates[0] or ex_d > dates[-1] or y_val <= 0:
                continue
            pos = int(dates.searchsorted(ex_d, side="left"))
            if pos >= len(dates):
                continue
            ex_td = dates[pos]
            pay_target = ex_d + pd.Timedelta(days=42)
            pay_pos = int(dates.searchsorted(pay_target, side="left"))
            pay_td = dates[pay_pos] if pay_pos < len(dates) else dates[-1]
            ex_events.setdefault(ex_td, []).append((y_val, pay_td))

    open0 = float(o.loc[dates[0]])
    shares = initial / (open0 * (1.0 + cost_rate))
    bh_shares = shares
    cash = 0.0
    pending_sell = 0.0
    last_day_payout = 0.0
    pending_credits: dict[pd.Timestamp, float] = {}
    dividends_by_year: dict[int, float] = {}

    payouts: list[tuple[pd.Timestamp, float]] = []
    equity: dict[pd.Timestamp, float] = {}
    bh_equity: dict[pd.Timestamp, float] = {}

    # The window's last day can be a period end too: look up the next trading day on the exchange
    # calendar (dates only, no prices), so the final year's payout isn't silently skipped.
    after = trading_days(dates[-1] + pd.Timedelta(days=1), dates[-1] + pd.Timedelta(days=10))
    last_is_period_end = len(after) > 0 and period(dates[-1]) != period(after[0])

    for i, d in enumerate(dates):
        if pending_sell > 0.0:
            op = float(o.loc[d])
            q = min(shares, pending_sell / (op * (1.0 - cost_rate)))
            shares -= q
            pending_sell = 0.0

        cl = float(c.loc[d])
        for y_val, pay_td in ex_events.get(d, ()):
            value_before = shares * cl
            shares *= (1.0 - y_val)
            receivable = value_before * y_val * (1.0 - withholding)
            pending_credits[pay_td] = pending_credits.get(pay_td, 0.0) + receivable

        if d in pending_credits:
            credit = pending_credits.pop(d)
            cash += credit
            dividends_by_year[d.year] = dividends_by_year.get(d.year, 0.0) + credit

        value = shares * cl + cash
        equity[d] = value
        bh_equity[d] = bh_shares * cl

        period_end = period(d) != period(dates[i + 1]) if i < len(dates) - 1 else last_is_period_end
        if period_end:
            excess = value - initial
            profit = math.floor((excess + 1e-9) * 100) / 100.0 if excess >= min_payout else 0.0
            div_part = 0.0
            if pay_dividends:
                yr_div = dividends_by_year.get(d.year, 0.0)
                avail = min(yr_div, cash)
                if avail >= min_payout:
                    div_part = math.floor((avail + 1e-9) * 100) / 100.0
            amt = max(profit, div_part)
            if amt > 0.0:
                payouts.append((d, amt))
                from_cash = min(cash, amt)
                cash -= from_cash
                pending_sell = amt - from_cash
                if i == len(dates) - 1:
                    last_day_payout = amt

    if last_day_payout > 0.0:         # paid on the last day: reflected after the final close
        equity[dates[-1]] -= last_day_payout

    return {
        "payouts": payouts,
        "equity": pd.Series(equity, name="equity"),
        "buy_hold": pd.Series(bh_equity, name="buy_hold"),
        "dividends_by_year": dividends_by_year,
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

    div_df: pd.DataFrame | None = None
    div_note: str | None = None
    try:
        div_df = div_data.load(spy)
    except Exception as e:
        div_note = f"Dividend comparison skipped (data unavailable: {type(e).__name__}: {e})."

    runs: list[tuple[str, dict, str | None]] = []
    windows: list[tuple[str, pd.Series, pd.Series, object, object]] = []
    live_windows: list[tuple[str, pd.Series, pd.Series, object, object]] = []
    for label, (start, end) in (
        ("Research 2007-2019", PERIODS["research"]),
        ("Validation 2020-2023", PERIODS["validation"]),
    ):
        if div_df is not None:
            sim = simulate(panel["close"][spy], panel["open"][spy], start, end,
                           dividends=div_df, pay_dividends=True)
        else:
            sim = simulate(panel["close"][spy], panel["open"][spy], start, end)
        runs.append((label, summarize_sim(sim), div_note))
        w = (label, panel["close"][spy], panel["open"][spy], start, end)
        windows.append(w)
        live_windows.append(w)
    rv_window = ("Research + validation 2007-2023", panel["close"][spy], panel["open"][spy],
                 PERIODS["research"][0], PERIODS["validation"][1])
    windows.append(rv_window)
    live_windows.append(rv_window)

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
                "so payout sales fill one day later at the next day's close; dividends not modelled separately in deep history.",
            ))

    lines = [
        "# Profit Payout Study (Buy-and-Hold SPY)",
        "",
        "Generated by `python -m research.run_payout_study`. Not a trial: this evaluates a fixed "
        "cash-flow rule on buy-and-hold SPY and tunes nothing.",
        "",
        "**Rule & assumptions:**",
        f"- Floor = **${S.INITIAL_CASH:,.0f}** starting deposit (never sells shares below the floor).",
        f"- Live rule: **{DEFAULT_PAYOUT.frequency}** check on the last trading day of the year, paying the larger of "
        f"profit above the floor or dividends received that calendar year (from cash only); minimum payout "
        f"**${DEFAULT_PAYOUT.min_payout:,.0f}**. The Research and Validation sections below use this live rule "
        "(dividends modelled as uninvested cash); the frequency table compares profits-only check frequencies.",
        "- US dividend withholding tax assumed at **15%** (W-8BEN treaty rate; 30% without the form).",
        f"- Trading costs included ({S.FEE_BPS:.0f} bp fee + {S.SLIPPAGE_BPS:.0f} bp slippage per side); "
        "payout sales execute at the next trading day's open.",
        "- Figures are before local income tax, before any broker withdrawal or currency conversion fees, and in nominal "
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

    lines += ["## Yearly payout: profits only vs profits + dividends", ""]
    if div_df is None:
        lines += [div_note or "Dividend data unavailable.", ""]
    else:
        for label, close, open_, start, end in live_windows:
            sim_po = simulate(close, open_, start, end, dividends=div_df, pay_dividends=False)
            sim_pd = simulate(close, open_, start, end, dividends=div_df, pay_dividends=True)
            sm_po = summarize_sim(sim_po)
            sm_pd = summarize_sim(sim_pd)
            by_yr_po = {r["year"]: r["paid"] for r in sm_po["years"]}
            by_yr_pd = {r["year"]: r["paid"] for r in sm_pd["years"]}
            divs_yr = sim_pd["dividends_by_year"]
            lines += [
                f"**{label}**",
                "",
                "| Year | Profits only | Profits + dividends | Dividends received (after 15% US tax) |",
                "|---|---:|---:|---:|",
            ]
            years_list = [r["year"] for r in sm_pd["years"]]
            for y in years_list:
                lines.append(
                    f"| {y} | ${by_yr_po.get(y, 0.0):,.2f} | ${by_yr_pd.get(y, 0.0):,.2f} | "
                    f"${divs_yr.get(y, 0.0):,.2f} |"
                )
            z_po = sum(1 for y in years_list if by_yr_po.get(y, 0.0) == 0.0)
            z_pd = sum(1 for y in years_list if by_yr_pd.get(y, 0.0) == 0.0)
            lines += [
                "",
                f"Summary: Profits only total **${sm_po['total_paid']:,.2f}** ({z_po} of {len(years_list)} years with $0); "
                f"Profits + dividends total **${sm_pd['total_paid']:,.2f}** ({z_pd} of {len(years_list)} years with $0).",
                "",
            ]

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
