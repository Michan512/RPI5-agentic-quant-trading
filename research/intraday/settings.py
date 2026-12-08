"""
Fixed intraday backtest settings.

Fixed by the owner on 2026-12-06 before any result was seen.
Changing a value here invalidates prior comparisons and requires a new trial.
"""

from __future__ import annotations

from research.engine.settings import FEE_BPS, INITIAL_CASH, SLIPPAGE_BPS

# Position sizing and daily capital reuse limits (cash account, long only).
SLOT_FRACTION = 0.25                # each trade uses 25% of start-of-day equity
MAX_SLOTS = 4                       # 100% total; each dollar used once a day (no reuse after exit)

# Session timing (minute-of-day in America/New_York time).
FLAT_MINUTE = 15 * 60 + 55          # 15:55 forced flat
EARLY_CLOSE_LAST_BAR_BEFORE = 15 * 60  # sessions ending before 15:00 are early closes (no trades)
# NYSE 13:00 closes, published in advance. The last bar alone can't show them: after-hours trades fill
# 13:00-15:59 on those days (found 2026-12-08, after rounds 1 and 2 had traded them as full days).
NYSE_EARLY_CLOSES = frozenset({
    "2016-11-25", "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23", "2018-12-24", "2019-07-03", "2019-11-29",
    "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24",
})

__all__ = [
    "EARLY_CLOSE_LAST_BAR_BEFORE",
    "FEE_BPS",
    "FLAT_MINUTE",
    "INITIAL_CASH",
    "MAX_SLOTS",
    "NYSE_EARLY_CLOSES",
    "SLIPPAGE_BPS",
    "SLOT_FRACTION",
]
