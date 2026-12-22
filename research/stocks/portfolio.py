"""
Selection with a hold band, and the daily mark-to-market backtest of the stock-selection trials.

Order of a day: (a) chains whose last bar was the day before leave at that close; then, on an execution day,
(b) holdings move close-to-open, (c) names with no open cannot be traded, (d) trade to the targets at the
open (buys scaled so cash never goes below zero), (e) holdings move open-to-close. Other days they move
close-to-close. Cash earns nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.stocks.panel import Panel

N_NAMES = 25
BANDS = (50, 75, 100, 150)
MAX_BAND_TURNOVER = 2.00
COST_BPS = 6.0


def ranked(scores: pd.Series, dv63: pd.Series | None = None) -> list[str]:
    """Names best first: score descending, then dollar volume descending, then chain id."""
    f = pd.DataFrame({"score": scores, "dv": 0.0 if dv63 is None else dv63.reindex(scores.index),
                      "name": scores.index}, index=scores.index)
    return f.sort_values(["score", "dv", "name"], ascending=[False, False, True])["name"].tolist()


def select(scores: pd.Series, held: set, n: int = N_NAMES, band: int = 75,
           dv63: pd.Series | None = None) -> list[str]:
    """Held names ranked within the band stay; the best others fill up to n. Equal weight 1/n each."""
    order = ranked(scores, dv63)
    keep = [x for x in order[:band] if x in held][:n]
    fill = [x for x in order if x not in held][:n - len(keep)]
    return keep + fill


def band_check(score_by_month: dict, dv_by_month: dict | None = None) -> dict:
    """The narrowest band whose name changes stay within 200% one-way a year (else the widest). No returns."""
    months = sorted(score_by_month)
    turnover = {}
    for k in BANDS:
        held, entries = set(), 0
        for n, t in enumerate(months):
            new = set(select(score_by_month[t], held, band=k, dv63=(dv_by_month or {}).get(t)))
            if n:
                entries += len(new - held)
            held = new
        turnover[k] = entries / N_NAMES / (len(months) / 12)
    band = next((k for k in BANDS if turnover[k] <= MAX_BAND_TURNOVER), BANDS[-1])
    return {"band": band, "turnover_by_band": turnover}


@dataclass
class Result:
    equity: pd.Series         # at each close, from the day before the first execution
    traded: pd.Series         # value bought plus sold
    costs: pd.Series
    equity_open: pd.Series    # after exits and the overnight move, before trading (execution days)
    cash: pd.Series
    weights: pd.DataFrame     # holdings / equity at each close


def backtest(panel: Panel, targets: dict, cost_bps: float = COST_BPS, unknown: float = -0.30,
             capital: float = 1.0) -> Result:
    """`targets` maps an execution date to {chain: weight of equity at that open}."""
    execs = {panel.day(d): w for d, w in targets.items()}
    start = min(execs) - 1
    assert start >= 0
    days = panel.calendar[start:]
    n_days, n = len(days), len(panel.chains)
    equity, traded, costs, equity_open, cash_hist = (np.zeros(n_days) for _ in range(5))
    weights = np.zeros((n_days, n))
    rate = cost_bps / 1e4
    held, cash = np.zeros(n), float(capital)
    equity[0] = cash_hist[0] = cash
    for i in range(start + 1, len(panel.calendar)):
        r = i - start
        for j in np.flatnonzero((panel.exit_idx <= i) & (held > 0)):
            cash += held[j] * panel.exit_factor(j, unknown)
            held[j] = 0.0
        if i in execs:
            held *= 1 + panel.r_co[i]
            equity_open[r] = total = cash + held.sum()
            tradable = panel.has_open[i] & (panel.exit_idx > i)
            target = np.zeros(n)
            for name, w in execs[i].items():
                target[panel.column[name]] = w * total
            delta = np.where(tradable, target - held, 0.0)
            sells = -delta[delta < 0].sum()
            buys = delta[delta > 0].sum()
            available = cash + sells * (1 - rate)
            scale = min(1.0, available / (buys * (1 + rate))) if buys > 0 else 0.0
            delta = np.where(delta > 0, delta * scale, delta)
            buys *= scale
            held = np.maximum(held + delta, 0.0)
            traded[r] = sells + buys
            costs[r] = rate * traded[r]
            cash = max(available - buys * (1 + rate), 0.0)      # max: rounding only
            held *= 1 + panel.r_oc[i]
        else:
            held *= 1 + panel.r_cc[i]
        equity[r] = cash + held.sum()
        cash_hist[r] = cash
        if equity[r] > 0:
            weights[r] = held / equity[r]
    series = lambda x: pd.Series(x, index=days)
    return Result(series(equity), series(traded), series(costs), series(equity_open), series(cash_hist),
                  pd.DataFrame(weights, index=days, columns=panel.chains))
