"""
Sector momentum, always 100% in stocks (plan: research/trials/sector_rotation_plan.md).

At each month end, rank the US sector ETFs by 12-1 momentum (compounded return of months
t-11 .. t-1, skipping month t) and hold the top 4 at 25% each. With `buffer` (R2) a held
sector stays while it ranks in the top 6; empty slots go to the best-ranked sectors not held.
Before a rank exists (fewer than 13 completed month ends): equal weight in all sectors.

Stateless: R2's holdings are rebuilt by replaying the rule from 18 months back (or from the
first ranked month), so the backtest and the Pi compute the same thing from the same prices.

The month of the last visible row counts as completed only if the view holds at least 15 of
its trading days (the strategy can't see the next date).

`ranked_sectors` and `held_sectors` are also used by research/sector_design.py.
"""

import pandas as pd

from shared.strategy import PriceView, Strategy
from shared.universe import SECTOR_ETFS

TOP_N = 4
KEEP_RANK = 6
REPLAY_MONTHS = 18
FIRST_RANKED = 12           # index of the 13th month end
MIN_DAYS_COMPLETED = 15
WEIGHT = 0.25


def ranked_sectors(score: pd.Series) -> list:
    """Sectors from best to worst score; missing scores are left out, ties keep the given order."""
    return list(score.dropna().sort_values(ascending=False, kind="stable").index)


def held_sectors(window: list, buffer: bool) -> list | None:
    """
    `window` = the rankings of the month ends from REPLAY_MONTHS back up to now (oldest first;
    empty list = no rank that month). None if there is no rank now.
    """
    if not window or not window[-1]:
        return None
    if not buffer:
        return window[-1][:TOP_N]
    ranked_months = [r for r in window if r]
    held = ranked_months[0][:TOP_N]
    for ranked in ranked_months[1:]:
        keep = [s for s in held if s in ranked[:KEEP_RANK]]
        for s in ranked:
            if len(keep) >= TOP_N:
                break
            if s not in keep:
                keep.append(s)
        held = keep
    return held


def completed_month_closes(close: pd.DataFrame) -> pd.DataFrame:
    """Month-end closes of completed months only."""
    months = close.index.to_period("M")
    monthly = close.groupby(months).last()
    if len(months) and (months == months[-1]).sum() < MIN_DAYS_COMPLETED:
        monthly = monthly.iloc[:-1]
    return monthly


class SectorRotation(Strategy):
    name = "sector_rotation_mom"
    rebalance = "monthly"

    def __init__(self, buffer: bool = False):
        self.buffer = buffer

    def params(self) -> dict:
        return {"buffer": self.buffer, "lookback_months": 12, "skip_months": 1, "top_n": TOP_N,
                "keep_rank": KEEP_RANK if self.buffer else None,
                "replay_months": REPLAY_MONTHS if self.buffer else None, "weight_each": WEIGHT}

    def target_weights(self, data: PriceView) -> pd.Series:
        close = data.close[list(SECTOR_ETFS)]
        today = close.iloc[-1]
        monthly = completed_month_closes(close)
        last = len(monthly) - 1
        window = []
        for k in range(max(0, last - REPLAY_MONTHS), last + 1):
            if k < FIRST_RANKED:
                window.append([])
            else:
                window.append(ranked_sectors(monthly.iloc[k - 1] / monthly.iloc[k - 12] - 1))
        held = held_sectors(window, self.buffer)
        if held is None:
            w = pd.Series(1.0 / len(SECTOR_ETFS), index=list(SECTOR_ETFS))
        else:
            w = pd.Series(WEIGHT, index=held, dtype=float)
        # A sector with no close today can't be traded: its weight stays in cash.
        return w[today.reindex(w.index).notna()]


class SectorRotationBuffer(SectorRotation):
    """R2: the same rule with the holding buffer. Its own class, so rebuilding it with no
    arguments (research/run_overfit.py) gives R2, not R1."""
    name = "sector_rotation_mom_buffer"

    def __init__(self, buffer: bool = True):
        super().__init__(buffer=buffer)
