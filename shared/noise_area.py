"""
QQQ noise-area rule `noise_area_qqq_v1`: the pure decision code, shared by the backtest
(research/intraday/noise_area.py) and the Pi (live/intraday/), so both run the same logic.

Fixed in research/intraday/NOISE_AREA_PLAN.md before any result. No I/O here. Times are minutes of the day in
New York (09:30 = 570); a bar is stamped with the minute it starts. Changing a value is a new trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

NAME = "noise_area_qqq_v1"
SYMBOL = "QQQ"
OPEN_MINUTE = 9 * 60 + 30
CHECKS = tuple(range(10 * 60, 15 * 60 + 31, 30))     # 10:00, 10:30, ..., 15:30
FLAT_MINUTE = 15 * 60 + 55                           # out at the open of this bar
LOOKBACK = 14                                        # usable sessions for sigma, returns for sd
DAILY_VOL_TARGET = 0.02
MAX_SIZE = 1.0                                       # no leverage
MAX_PRICE_AGE = 5                                    # minutes between the last bar's start and the check
DAILY_LOSS_STOP = -0.02                              # of the day's starting equity
STOP_STEP = 5                                        # the loss stop is looked at every 5 minutes


@dataclass(frozen=True)
class Session:
    """One day's regular-session 1-minute bars, sorted by minute."""

    minute: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    @property
    def open_price(self) -> float | None:
        """The 09:30 bar's open, or None without a valid 09:30 bar."""
        if len(self.minute) == 0 or int(self.minute[0]) != OPEN_MINUTE:
            return None
        p = float(self.open[0])
        return p if np.isfinite(p) and p > 0 else None


@dataclass(frozen=True)
class Decision:
    check: int
    signal: str                  # "long" | "flat" | "no_price"
    price: float | None = None
    upper: float | None = None
    lower: float | None = None
    vwap: float | None = None
    sigma: float | None = None


def price_before(s: Session, t: int, max_age: int | None = None) -> float | None:
    """Close of the last bar starting before minute t (None if there is none, or it is older than max_age)."""
    i = int(np.searchsorted(s.minute, t, side="left")) - 1
    if i < 0 or (max_age is not None and t - int(s.minute[i]) > max_age):
        return None
    p = float(s.close[i])
    return p if np.isfinite(p) and p > 0 else None


def vwap_before(s: Session, t: int) -> float | None:
    """Volume-weighted typical price over the bars starting before minute t."""
    n = int(np.searchsorted(s.minute, t, side="left"))
    typical = (s.high[:n] + s.low[:n] + s.close[:n]) / 3.0
    vol = s.volume[:n]
    ok = np.isfinite(typical) & np.isfinite(vol) & (vol > 0)
    total = float(vol[ok].sum())
    return float((typical[ok] * vol[ok]).sum() / total) if total > 0 else None


def profile(s: Session) -> np.ndarray | None:
    """|price(T)/open - 1| at every check of a finished full session; None if the session isn't usable."""
    o = s.open_price
    if o is None:
        return None
    out = np.empty(len(CHECKS))
    for j, t in enumerate(CHECKS):
        p = price_before(s, t)
        if p is None:
            return None
        out[j] = abs(p / o - 1.0)
    return out


def sigma_at(profiles: Sequence[np.ndarray], t: int) -> float | None:
    """Mean move from the open at check t over the last LOOKBACK usable sessions (oldest first)."""
    if len(profiles) < LOOKBACK:
        return None
    return float(np.mean([p[CHECKS.index(t)] for p in list(profiles)[-LOOKBACK:]]))


def position_size(session_closes: Sequence[float]) -> float | None:
    """min(1, 2% / sd) from the last LOOKBACK close-to-close returns before today; None if there are too few."""
    c = np.asarray(list(session_closes)[-(LOOKBACK + 1):], dtype=float)
    if len(c) < LOOKBACK + 1 or not np.all(np.isfinite(c)) or np.any(c <= 0):
        return None
    sd = float(np.std(c[1:] / c[:-1] - 1.0, ddof=1))
    return MAX_SIZE if sd <= 0 else min(MAX_SIZE, DAILY_VOL_TARGET / sd)


def decide(today: Session, prev_close: float | None, profiles: Sequence[np.ndarray], t: int) -> Decision:
    """The rule at check t: long above both the band and VWAP, otherwise flat."""
    if t not in CHECKS:
        raise ValueError(f"{t} is not a check minute")
    o, sig = today.open_price, sigma_at(profiles, t)
    if o is None or sig is None or prev_close is None or not np.isfinite(prev_close) or prev_close <= 0:
        return Decision(t, "no_price")
    p, vwap = price_before(today, t, MAX_PRICE_AGE), vwap_before(today, t)
    upper = max(o, prev_close) * (1.0 + sig)
    lower = min(o, prev_close) * (1.0 - sig)
    if p is None or vwap is None:
        return Decision(t, "no_price", None, upper, lower, vwap, sig)
    return Decision(t, "long" if p > max(upper, vwap) else "flat", p, upper, lower, vwap, sig)
