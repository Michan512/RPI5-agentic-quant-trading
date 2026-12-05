"""
Yearly profit & dividend payout rule for the live trading engine (owner, 2026-12-05:
yearly pays the most in the historical study, research/trials/payout_study.md).

Once a year, on the last trading day of the year (after the close), pay the LARGER of:
  (a) Profit above the floor (the total money the owner has deposited):
      - Recorded as a negative cash flow ("payout") and added to `payout_held`.
      - Effective account = broker equity - held; effective cash = broker cash - held.
      - Because effective cash is now negative, the engine sells just enough shares
        at the next open to raise that cash.
  (b) Dividends received in that calendar year (net of US withholding tax), capped
      at effective cash available (when `pay_dividends` is enabled and >= `min_payout`):
      - Never sells shares below the floor: comes strictly from cash already in the
        account.
  - If neither reaches `min_payout`, nothing is sold or paid. It never sells to pay
    out a loss and never touches deposited money.

On a paper account (Alpaca paper), money cannot be withdrawn, so payouts stay in
the broker's cash as `held` while the engine treats them as gone. On a future
live account, after withdrawing cash from the broker, run:

    python -m live.payout --withdrawn <amount>

CLI:
    python -m live.payout [--fake] --status
    python -m live.payout [--fake] --withdrawn X
    python -m live.payout [--fake] --deposited X
    python -m live.payout [--fake] --off
    python -m live.payout [--fake] --on
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from live import config
from live.engine.calendar import trading_days
from live.ledger.db import Ledger
from shared.strategy import is_rebalance_day


@dataclass(frozen=True)
class PayoutSettings:
    enabled: bool = True
    frequency: str = "yearly"           # "yearly" | "monthly" | "weekly"
    min_payout: float = 20.0
    pay_dividends: bool = True
    shortfall_tolerance_frac: float = 0.005
    shortfall_tolerance_min: float = 5.0


DEFAULT_PAYOUT = PayoutSettings()


def floor(ledger: Ledger) -> float:
    """Total owner deposits (sum of all non-payout cash flows)."""
    val = ledger.db.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM cash_flows WHERE COALESCE(kind, '') != 'payout'"
    ).fetchone()[0]
    return float(val)


def held(ledger: Ledger) -> float:
    """Payout cash set aside in the broker account but not yet withdrawn."""
    return float(ledger.get_value("payout_held") or 0.0)


def paid_total(ledger: Ledger) -> float:
    """Total profits set aside as payouts so far (positive number)."""
    val = ledger.db.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM cash_flows WHERE kind = 'payout'"
    ).fetchone()[0]
    return float(-val) if val else 0.0


def payouts(ledger: Ledger) -> list[tuple[str, float]]:
    """List of (date, positive_amount) for all payouts, oldest first."""
    rows = ledger.db.execute(
        "SELECT flow_date, amount FROM cash_flows WHERE kind = 'payout' ORDER BY flow_date, rowid"
    ).fetchall()
    return [(r[0], float(-r[1])) for r in rows]


def decide(equity_eff: float, floor_value: float, settings: PayoutSettings = DEFAULT_PAYOUT) -> float:
    """Amount to pay out (rounded down to cents), or 0.0 if disabled / below floor / below min."""
    if not settings.enabled:
        return 0.0
    excess = equity_eff - floor_value
    if excess < settings.min_payout:
        return 0.0
    return math.floor((excess + 1e-9) * 100) / 100.0


def dividends_received(broker, ds: str) -> float:
    """Net cash dividends credited in ds's calendar year up to ds (never negative)."""
    year = ds[:4]
    items = broker.dividends(f"{year}-01-01", ds)
    total = sum(float(x["net_amount"]) for x in items)
    return max(0.0, total)


def amount_due(
    equity_eff: float,
    cash_eff: float,
    floor_value: float,
    dividends_year: float,
    settings: PayoutSettings = DEFAULT_PAYOUT,
) -> tuple[float, str]:
    """Return (amount, source) where source is 'profit', 'dividends', or 'none'."""
    if not settings.enabled:
        return (0.0, "none")
    profit = decide(equity_eff, floor_value, settings)
    div_part = 0.0
    if settings.pay_dividends and dividends_year > 0:
        avail = min(dividends_year, max(cash_eff, 0.0))
        div_part = math.floor((avail + 1e-9) * 100) / 100.0
        if div_part < settings.min_payout:
            div_part = 0.0
    if profit >= div_part and profit > 0:
        return (profit, "profit")
    if div_part > 0:
        return (div_part, "dividends")
    return (0.0, "none")


def is_payout_day(d: pd.Timestamp, settings: PayoutSettings = DEFAULT_PAYOUT) -> bool:
    """True if d is the last trading day of the payout period."""
    d = pd.Timestamp(d).normalize()
    days = trading_days(d - timedelta(days=20), d + timedelta(days=20))
    if d not in days:
        return False
    i = days.get_loc(d)
    if settings.frequency == "yearly":
        return i < len(days) - 1 and days[i + 1].year != d.year
    return bool(is_rebalance_day(days, i, settings.frequency))


def record_payout(
    ledger: Ledger,
    ds: str,
    amount: float,
    source: str = "profit",
    dividends: float = 0.0,
    equity_eff: float | None = None,
) -> bool:
    """Record a profit or dividend payout for date ds (idempotent per day)."""
    if ledger.get_value("payout_last_date") == ds:
        return False
    floor_val = floor(ledger)
    new_held = round(held(ledger) + amount, 2)
    ledger.add_cash_flow(ds, -amount, "payout")
    ledger.set_value("payout_held", new_held)
    ledger.set_value("payout_last_date", ds)
    ledger.set_value("payout_last_source", source)
    eq_shown = equity_eff if equity_eff is not None else floor_val + amount
    if source == "dividends":
        why = (f"the account (${eq_shown:,.2f}) is not above the ${floor_val:,.2f} floor"
               if eq_shown <= floor_val else
               f"the profit above the ${floor_val:,.2f} floor (${eq_shown - floor_val:,.2f}) is smaller")
        msg = (
            f"Dividend payout ${amount:,.2f} set aside: {why}, so this year's dividends "
            f"(${dividends:,.2f} received, after US tax) are paid instead. Nothing is sold: it comes "
            f"from cash. Paper account: the money stays in the account, counted as paid out."
        )
    else:
        msg = (
            f"Profit payout ${amount:,.2f} set aside (account ${eq_shown:,.2f} above the "
            f"${floor_val:,.2f} floor). It is sold at the next open; withdraw it once the sale settles "
            f"(about 2 trading days). Paper account: the money stays in the account, counted as paid out."
        )
        if dividends > 0:
            msg += f" Dividends received this year: ${dividends:,.2f} (included in the account value)."
    ledger.log_event(ds, "info", "payout", msg)
    return True


def record_withdrawal(ledger: Ledger, ds: str, amount: float) -> None:
    """Lower held reserve after an actual cash withdrawal (adds no cash flow)."""
    cur = held(ledger)
    if amount <= 0 or amount > cur + 0.01:
        raise ValueError(f"withdrawal amount ${amount:,.2f} must be > 0 and <= held ${cur:,.2f}")
    new_held = max(0.0, round(cur - amount, 2))
    ledger.set_value("payout_held", new_held)
    ledger.log_event(
        ds,
        "info",
        "payout_withdrawn",
        f"Withdrew ${amount:,.2f} from payout reserve (${new_held:,.2f} remaining held).",
    )


def record_deposit(ledger: Ledger, ds: str, amount: float) -> None:
    """Record a new owner deposit, raising the floor."""
    if amount <= 0:
        raise ValueError(f"deposit amount ${amount:,.2f} must be > 0")
    ledger.add_cash_flow(ds, amount, "deposit")
    ledger.log_event(
        ds,
        "info",
        "deposit",
        f"Deposited ${amount:,.2f} (new floor ${floor(ledger):,.2f}).",
    )


def flow_adjusted_history(
    equity_history: list[tuple[str, float]],
    flows: list[tuple[str, float]],
    ds: str,
) -> list[float]:
    """Adjust past equity values for subsequent cash flows up to ds so payouts/deposits
    do not look like drawdowns or hide losses."""
    out: list[float] = []
    for day, e in equity_history:
        if day < ds:
            adj = sum(amount for fd, amount in flows if day < fd <= ds)
            out.append(e + adj)
    return out


def shortfall(
    ledger: Ledger,
    broker_cash: float,
    equity_eff: float,
    settings: PayoutSettings = DEFAULT_PAYOUT,
) -> float:
    """How far broker cash is below the held payout reserve."""
    return max(0.0, held(ledger) - broker_cash)


def _print_status(ledger: Ledger, settings: PayoutSettings = DEFAULT_PAYOUT) -> None:
    fl = floor(ledger)
    hd = held(ledger)
    pt = paid_total(ledger)
    plist = payouts(ledger)
    paused = ledger.get_flag("payout_paused")
    hist = ledger.equity_history()
    print(f"Floor (deposited):   ${fl:,.2f}")
    print(f"Held (to withdraw):  ${hd:,.2f}")
    print(f"Total paid out:      ${pt:,.2f}")
    print(f"Payouts paused:      {'yes' if paused else 'no'}")
    print(f"Pays dividends:      {'yes' if settings.pay_dividends else 'no'}")
    if hist:
        last_day, last_eq = hist[-1]
        excess = last_eq - fl
        print(f"Latest equity ({last_day}): ${last_eq:,.2f}  (excess over floor: ${excess:+,.2f})")
    else:
        print("Latest equity:       none recorded yet")
    recent = plist[-6:]
    if recent:
        print("Last payouts:")
        for d, amt in recent:
            print(f"  {d}  ${amt:,.2f}")
    else:
        print("Last payouts:        none yet")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Yearly profit payout controls and status")
    ap.add_argument("--fake", action="store_true", help="act on the simulated (laptop) ledger")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--status", action="store_true", help="show payout status")
    grp.add_argument("--withdrawn", type=float, metavar="AMOUNT", help="record a cash withdrawal from held reserve")
    grp.add_argument("--deposited", type=float, metavar="AMOUNT", help="record a new deposit (raises floor)")
    grp.add_argument("--off", action="store_true", help="pause future payouts")
    grp.add_argument("--on", action="store_true", help="resume payouts")
    a = ap.parse_args(argv)

    config.STATE_DIR.mkdir(exist_ok=True)
    ledger = Ledger(config.FAKE_LEDGER_PATH if a.fake else config.LEDGER_PATH)
    today = str(pd.Timestamp.today().date())
    try:
        if a.status:
            _print_status(ledger)
        elif a.withdrawn is not None:
            record_withdrawal(ledger, today, a.withdrawn)
            print(f"Recorded withdrawal of ${a.withdrawn:,.2f}; remaining held: ${held(ledger):,.2f}")
        elif a.deposited is not None:
            record_deposit(ledger, today, a.deposited)
            print(f"Recorded deposit of ${a.deposited:,.2f}; new floor: ${floor(ledger):,.2f}")
        elif a.off:
            ledger.set_flag("payout_paused", True)
            print("Payouts paused")
        elif a.on:
            ledger.set_flag("payout_paused", False)
            print("Payouts resumed")
    finally:
        ledger.close()


if __name__ == "__main__":
    main()
