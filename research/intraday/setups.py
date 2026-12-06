"""
Intraday day-trading setups and per-day bar container.

All four setups are parameter-fixed per research/intraday/PLAN.md and operate
causally on numpy arrays in DayBars: a decision at bar i may only inspect bars
0..i, and fills occur at the open of bar i+1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DayBars:
    """One symbol's regular-session minute bars for a single NY trading day, sorted by time."""

    times: np.ndarray       # int64 minute-of-day of bar start in NY time (e.g. 570 = 09:30)
    open: np.ndarray        # float64
    high: np.ndarray        # float64
    low: np.ndarray         # float64
    close: np.ndarray       # float64
    volume: np.ndarray      # float64
    vwap: np.ndarray        # float64 (NaN allowed)
    prev_close: float | None
    date: Any


@dataclass(frozen=True)
class Decision:
    """Causal entry/exit bar indices for a single symbol-day."""

    entry: int | None
    exit: int | None
    reason: str


class IntradaySetup(ABC):
    """Base class for causal intraday setups."""

    name: str
    needs_prev_close: bool

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Return the fixed parameter dict for this setup."""

    @abstractmethod
    def decide(self, day: DayBars) -> Decision:
        """Decide entry and exit bar indices using only causal bar information."""


class OpeningRangeBreakout(IntradaySetup):
    """Buy first 10:00-14:59 close above the 09:30-09:59 high; stop on close below range low."""

    name = "orb"
    needs_prev_close = False

    def __init__(self, range_end: int = 600, entry_end: int = 900) -> None:
        self.range_end = range_end
        self.entry_end = entry_end

    def params(self) -> dict[str, Any]:
        return {"range_end": self.range_end, "entry_end": self.entry_end}

    def decide(self, day: DayBars) -> Decision:
        times = day.times
        if len(times) == 0:
            return Decision(None, None, "none")

        range_mask = times < self.range_end
        if not np.any(range_mask):
            return Decision(None, None, "none")

        range_high = float(np.max(day.high[range_mask]))
        range_low = float(np.min(day.low[range_mask]))

        entry_mask = (
            (times >= self.range_end)
            & (times < self.entry_end)
            & (day.close > range_high)
        )
        entry_idxs = np.flatnonzero(entry_mask)
        if len(entry_idxs) == 0:
            return Decision(None, None, "none")

        entry = int(entry_idxs[0])
        if entry + 1 >= len(times):
            return Decision(entry, None, "forced")

        exit_idxs = np.flatnonzero(day.close[entry + 1 :] < range_low)
        if len(exit_idxs) == 0:
            return Decision(entry, None, "forced")

        exit_idx = int(entry + 1 + exit_idxs[0])
        return Decision(entry, exit_idx, "stop")


class GapDownFade(IntradaySetup):
    """Fade an opening gap down of at least `gap`: buy at the first close at/after 09:34; exit at prev_close or stop."""

    name = "gap_fade"
    needs_prev_close = True

    def __init__(
        self,
        gap: float = 0.02,
        stop: float = 0.02,
        entry_minute: int = 574,
    ) -> None:
        self.gap = gap
        self.stop = stop
        self.entry_minute = entry_minute

    def params(self) -> dict[str, Any]:
        return {"gap": self.gap, "stop": self.stop, "entry_minute": self.entry_minute}

    def decide(self, day: DayBars) -> Decision:
        times = day.times
        if len(times) == 0 or day.prev_close is None or day.prev_close <= 0.0:
            return Decision(None, None, "none")

        if int(times[0]) != 570:
            return Decision(None, None, "none")

        if day.open[0] / day.prev_close - 1.0 > -self.gap:
            return Decision(None, None, "none")

        # Decide at the first bar at or after 09:34 (normally the 09:34 bar itself). Causal: once
        # such a bar exists, later bars can't change which one it is.
        entry_idxs = np.flatnonzero(times >= self.entry_minute)
        if len(entry_idxs) == 0:
            return Decision(None, None, "none")

        entry = int(entry_idxs[0])
        if entry + 1 >= len(times):
            return Decision(entry, None, "forced")

        fill_ref = float(day.open[entry + 1])
        c_post = day.close[entry + 1 :]
        filled = c_post >= day.prev_close
        stopped = c_post <= fill_ref * (1.0 - self.stop)
        hit = filled | stopped
        if not np.any(hit):
            return Decision(entry, None, "forced")

        rel_j = int(np.flatnonzero(hit)[0])
        j = entry + 1 + rel_j
        reason = "gap_filled" if filled[rel_j] else "stop"
        return Decision(entry, j, reason)


class VWAPReversion(IntradaySetup):
    """Buy from 10:00 on when close <= VWAP*(1 - band); exit at VWAP or stop."""

    name = "vwap_rev"
    needs_prev_close = False

    def __init__(
        self,
        band: float = 0.01,
        stop: float = 0.015,
        entry_start: int = 600,
    ) -> None:
        self.band = band
        self.stop = stop
        self.entry_start = entry_start

    def params(self) -> dict[str, Any]:
        return {"band": self.band, "stop": self.stop, "entry_start": self.entry_start}

    def decide(self, day: DayBars) -> Decision:
        times = day.times
        n = len(times)
        if n == 0:
            return Decision(None, None, "none")

        tp = (day.high + day.low + day.close) / 3.0
        p = np.where(np.isnan(day.vwap), tp, day.vwap)
        vol = np.where(np.isnan(day.volume), 0.0, day.volume)
        pv = np.where(vol > 0.0, p * vol, 0.0)

        cum_vol = np.cumsum(vol)
        cum_pv = np.cumsum(pv)
        valid_vwap = cum_vol > 0.0
        vwap = np.full(n, np.nan, dtype=float)
        vwap[valid_vwap] = cum_pv[valid_vwap] / cum_vol[valid_vwap]

        entry_mask = (
            (times >= self.entry_start)
            & valid_vwap
            & (day.close <= vwap * (1.0 - self.band))
        )
        entry_idxs = np.flatnonzero(entry_mask)
        if len(entry_idxs) == 0:
            return Decision(None, None, "none")

        entry = int(entry_idxs[0])
        if entry + 1 >= n:
            return Decision(entry, None, "forced")

        fill_ref = float(day.open[entry + 1])
        c_post = day.close[entry + 1 :]
        v_post = vwap[entry + 1 :]
        valid_post = valid_vwap[entry + 1 :]

        at_vwap = valid_post & (c_post >= v_post)
        stopped = c_post <= fill_ref * (1.0 - self.stop)
        hit = at_vwap | stopped
        if not np.any(hit):
            return Decision(entry, None, "forced")

        rel_j = int(np.flatnonzero(hit)[0])
        j = entry + 1 + rel_j
        reason = "vwap" if at_vwap[rel_j] else "stop"
        return Decision(entry, j, reason)


class IntradayMomentum(IntradaySetup):
    """
    Market intraday momentum (Gao, Han, Li & Zhou 2018): if prev_close -> 10:00
    return is positive, buy at the first close at/after 15:29 (fill normally 15:30).

    The plan's "sell at the close" is superseded by the global "flat by 15:55"
    rule, so this setup also exits at the 15:55 forced flat.
    """

    name = "intraday_mom"
    needs_prev_close = True

    def __init__(self, entry_minute: int = 929) -> None:
        self.entry_minute = entry_minute

    def params(self) -> dict[str, Any]:
        return {"entry_minute": self.entry_minute}

    def decide(self, day: DayBars) -> Decision:
        times = day.times
        if len(times) == 0 or day.prev_close is None or day.prev_close <= 0.0:
            return Decision(None, None, "none")

        pre_mask = times < 600
        if not np.any(pre_mask):
            return Decision(None, None, "none")

        p10 = float(day.close[np.flatnonzero(pre_mask)[-1]])
        if p10 / day.prev_close - 1.0 <= 0.0:
            return Decision(None, None, "none")

        # Decide at the first bar at or after 15:29 (normally the 15:29 bar itself); causal.
        entry_idxs = np.flatnonzero(times >= self.entry_minute)
        if len(entry_idxs) == 0:
            return Decision(None, None, "none")

        return Decision(int(entry_idxs[0]), None, "forced")
