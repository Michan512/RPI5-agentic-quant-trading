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

__all__ = [
    "EARLY_CLOSE_LAST_BAR_BEFORE",
    "FEE_BPS",
    "FLAT_MINUTE",
    "INITIAL_CASH",
    "MAX_SLOTS",
    "SLIPPAGE_BPS",
    "SLOT_FRACTION",
]
