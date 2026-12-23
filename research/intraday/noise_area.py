"""
Backtest engine for the QQQ noise-area rule `noise_area_qqq_v1`.

Uses the pure decision code in `shared/noise_area.py` unchanged.
Fixed in `research/intraday/NOISE_AREA_PLAN.md` before any result.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from research.intraday.engine import _to_ny_index, session_days
from shared.noise_area import (
    CHECKS,
    DAILY_LOSS_STOP,
    FLAT_MINUTE,
    LOOKBACK,
    OPEN_MINUTE,
    STOP_STEP,
    Session,
    decide,
    position_size,
    profile,
    price_before,
)

EARLY_CLOSE_MINUTE = 13 * 60  # 780: NYSE early closes end at 13:00 NY
_CHECK_SET = frozenset(CHECKS)
_STOP_MARKS = tuple(range(OPEN_MINUTE + STOP_STEP, FLAT_MINUTE, STOP_STEP))  # 575, 580, ..., 950

TRADE_COLUMNS = [
    "date",
    "side",
    "entry_minute",
    "entry",
    "exit_minute",
    "exit",
    "size",
    "gross",
    "net",
    "reason",
]


@dataclass(frozen=True)
class DaySession:
    """One trading day's regular-session minute bars plus early-close flag."""

    date: pd.Timestamp
    early_close: bool
    session: Session

    @property
    def session_close(self) -> float | None:
        """Close of the last kept bar, or None if missing/non-positive/non-finite."""
        if len(self.session.close) == 0:
            return None
        p = float(self.session.close[-1])
        return p if np.isfinite(p) and p > 0.0 else None


def build_sessions(bars: pd.DataFrame) -> list[DaySession]:
    """
    Split 1-minute bars into per-day `DaySession` objects using numpy slices.

    On early-close days (from `engine.session_days`), only bars starting before
    13:00 (minute 780) are kept.
    """
    if bars.empty:
        return []

    df = bars if bars.index.is_monotonic_increasing else bars.sort_index()
    cal = session_days(df)
    early_map = {pd.Timestamp(d): bool(e) for d, e in zip(cal.index, cal["early_close"])}

    idx = _to_ny_index(df.index)
    dates = idx.tz_localize(None).normalize()
    date_i8 = dates.asi8

    splits = np.flatnonzero(date_i8[1:] != date_i8[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(df)]))

    times_arr = (idx.hour * 60 + idx.minute).to_numpy(dtype=np.int64)
    open_arr = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=float)
    high_arr = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    low_arr = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    close_arr = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    vol_arr = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=float)

    out: list[DaySession] = []
    for s, e in zip(starts, ends):
        d = pd.Timestamp(dates[s])
        is_early = early_map.get(d, False)
        t_day = times_arr[s:e]
        end_i = int(e)
        if is_early:
            cut = int(np.searchsorted(t_day, EARLY_CLOSE_MINUTE, side="left"))
            end_i = int(s) + cut
        sess = Session(
            minute=times_arr[s:end_i],
            open=open_arr[s:end_i],
            high=high_arr[s:end_i],
            low=low_arr[s:end_i],
            close=close_arr[s:end_i],
            volume=vol_arr[s:end_i],
        )
        out.append(DaySession(date=d, early_close=is_early, session=sess))
    return out


def _empty_info() -> dict[str, int]:
    return {
        "days_total": 0,
        "days_eligible": 0,
        "days_traded": 0,
        "early_close_days": 0,
        "days_no_open_bar": 0,
        "days_no_prev_close": 0,
        "days_no_sigma": 0,
        "days_no_size": 0,
        "loss_stops": 0,
    }


def _entry_fill(s: Session, trigger_min: int) -> tuple[int, float] | None:
    """First bar starting at or after `trigger_min` and strictly before FLAT_MINUTE."""
    i = int(np.searchsorted(s.minute, trigger_min, side="left"))
    if i >= len(s.minute):
        return None
    m = int(s.minute[i])
    if m >= FLAT_MINUTE:
        return None
    px = float(s.open[i])
    if not np.isfinite(px) or px <= 0.0:
        return None
    return m, px


def _exit_fill(s: Session, trigger_min: int) -> tuple[int, float]:
    """Open of the first bar starting at or after `trigger_min`, else the last bar's close."""
    i = int(np.searchsorted(s.minute, trigger_min, side="left"))
    if i < len(s.minute):
        px = float(s.open[i])
        if np.isfinite(px) and px > 0.0:
            return int(s.minute[i]), px
    return int(s.minute[-1]), float(s.close[-1])


def _trade_returns(pos_side: int, entry_px: float, exit_px: float, c: float) -> tuple[float, float]:
    """Return (gross, net) trade return on invested capital."""
    if pos_side > 0:
        gross = exit_px / entry_px - 1.0
        net = (exit_px * (1.0 - c)) / (entry_px * (1.0 + c)) - 1.0
    else:
        gross = 1.0 - exit_px / entry_px
        net = (entry_px * (1.0 - c) - exit_px * (1.0 + c)) / entry_px
    return float(gross), float(net)


def _open_return(pos_side: int, entry_px: float, mark_px: float, c: float) -> float:
    """Return on invested capital for an open position (entry cost included, exit cost excluded)."""
    if pos_side > 0:
        return float(mark_px / (entry_px * (1.0 + c)) - 1.0)
    return float((entry_px * (1.0 - c) - mark_px) / entry_px)


def simulate(
    sessions: list[DaySession],
    *,
    side: str = "long",
    cost_bps: float = 1.0,
    loss_stop: bool = True,
    control: bool = False,
) -> tuple[pd.Series, pd.DataFrame, dict[str, int]]:
    """
    Simulate `noise_area_qqq_v1` over ordered `sessions`.

    Returns `(daily_returns, trades, info)`. `daily_returns` contains every
    session date (0.0 when no trade occurred).
    """
    if side not in ("long", "long_short"):
        raise ValueError(f"side must be 'long' or 'long_short', got {side!r}")

    info = _empty_info()
    c = float(cost_bps) / 1e4

    profiles: deque[np.ndarray] = deque(maxlen=LOOKBACK)
    closes: deque[float] = deque(maxlen=LOOKBACK + 1)
    prev_close: float | None = None

    daily_dates: list[pd.Timestamp] = []
    daily_rets: list[float] = []
    trades: list[dict[str, Any]] = []

    for ds in sessions:
        info["days_total"] += 1
        s = ds.session
        equity = 1.0
        traded_today = False

        # Eligibility uses only strictly earlier sessions' profiles, closes, and prev_close.
        size: float | None = None
        if ds.early_close:
            info["early_close_days"] += 1
        elif s.open_price is None:
            info["days_no_open_bar"] += 1
        elif prev_close is None:
            info["days_no_prev_close"] += 1
        elif len(profiles) < LOOKBACK:
            info["days_no_sigma"] += 1
        else:
            size = position_size(closes)
            if size is None:
                info["days_no_size"] += 1

        if size is not None:
            info["days_eligible"] += 1
            pos_side = 0  # 0 flat, +1 long, -1 short
            entry_min = 0
            entry_px = 0.0
            no_price_streak = 0
            stopped = False

            def close_position(trigger_min: int, reason: str) -> None:
                nonlocal equity, pos_side, traded_today
                exit_min, exit_px = _exit_fill(s, trigger_min)
                gross, net = _trade_returns(pos_side, entry_px, exit_px, c)
                equity *= 1.0 + size * net
                traded_today = True
                trades.append(
                    {
                        "date": ds.date,
                        "side": "long" if pos_side > 0 else "short",
                        "entry_minute": int(entry_min),
                        "entry": float(entry_px),
                        "exit_minute": int(exit_min),
                        "exit": float(exit_px),
                        "size": float(size),
                        "gross": gross,
                        "net": net,
                        "reason": reason,
                    }
                )
                pos_side = 0

            def open_position(new_side: int, trigger_min: int) -> None:
                nonlocal pos_side, entry_min, entry_px
                fill = _entry_fill(s, trigger_min)
                if fill is None:
                    return
                entry_min, entry_px = fill
                pos_side = new_side

            for m in _STOP_MARKS:
                # Loss stop is evaluated first when m is also a check minute.
                # An entry filled in a bar starting at or after m is not open at m.
                if loss_stop and pos_side != 0 and entry_min < m:
                    mark_px = price_before(s, m)
                    if mark_px is not None:
                        open_ret = _open_return(pos_side, entry_px, mark_px, c)
                        day_result = equity * (1.0 + size * open_ret) - 1.0
                        if day_result <= DAILY_LOSS_STOP:
                            close_position(m, "loss_stop")
                            info["loss_stops"] += 1
                            stopped = True
                            break

                if control:
                    if m == CHECKS[0] and pos_side == 0:
                        open_position(1, m)
                    continue

                if m in _CHECK_SET:
                    dec = decide(s, prev_close, profiles, m)
                    if dec.signal == "no_price":
                        if pos_side != 0:
                            no_price_streak += 1
                            if no_price_streak >= 2:
                                close_position(m, "no_price")
                                no_price_streak = 0
                        continue

                    no_price_streak = 0
                    if dec.signal == "long":
                        target_side = 1
                    elif (
                        side == "long_short"
                        and dec.price is not None
                        and dec.lower is not None
                        and dec.vwap is not None
                        and dec.price < min(dec.lower, dec.vwap)
                    ):
                        target_side = -1
                    else:
                        target_side = 0

                    if target_side == pos_side:
                        continue
                    if pos_side != 0:
                        close_position(m, "signal")
                    if target_side != 0:
                        open_position(target_side, m)

            if not stopped and pos_side != 0:
                close_position(FLAT_MINUTE, "flat_time")

        if traded_today:
            info["days_traded"] += 1
        daily_dates.append(ds.date)
        daily_rets.append(equity - 1.0)

        # Update history ONLY after today is completely finished.
        if not ds.early_close:
            prof = profile(s)
            if prof is not None:
                profiles.append(prof)
        sc = ds.session_close
        if sc is not None:
            closes.append(sc)
        prev_close = sc

    idx = pd.DatetimeIndex(daily_dates, name="date")
    daily_returns = pd.Series(daily_rets, index=idx, dtype=float, name="return")
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else pd.DataFrame(columns=TRADE_COLUMNS)
    return daily_returns, trades_df, info


def verdict(
    research_trades: pd.DataFrame,
    validation_trades: pd.DataFrame,
    full_cagr_net: float,
) -> dict[str, Any]:
    """
    Judge `noise_area_qqq_v1` against the two frozen plan conditions:
    1. Mean gross return per trade > 0 in both research and validation.
    2. Full-period (2016-2023) CAGR after 1 bp per side > 0.
    """
    res_gross = float(research_trades["gross"].mean()) if not research_trades.empty else float("nan")
    val_gross = float(validation_trades["gross"].mean()) if not validation_trades.empty else float("nan")
    gross_res_ok = bool(np.isfinite(res_gross) and res_gross > 0.0)
    gross_val_ok = bool(np.isfinite(val_gross) and val_gross > 0.0)
    cagr_ok = bool(np.isfinite(full_cagr_net) and full_cagr_net > 0.0)
    return {
        "research_mean_gross": res_gross,
        "validation_mean_gross": val_gross,
        "positive_gross_research": gross_res_ok,
        "positive_gross_validation": gross_val_ok,
        "positive_gross_both": gross_res_ok and gross_val_ok,
        "full_cagr_net": float(full_cagr_net),
        "positive_full_cagr": cagr_ok,
        "passed": gross_res_ok and gross_val_ok and cagr_ok,
    }
