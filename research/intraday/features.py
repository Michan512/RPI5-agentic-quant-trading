"""
Causal intraday feature engineering for the round-2 XGBoost model.

Every feature at decision time T uses only bars strictly before T on day D
and completed previous session days.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from research.intraday.engine import _forced_flat, _minute_ts, split_days
from research.intraday.settings import FLAT_MINUTE

DECISION_MINUTES = tuple(range(600, 901, 30))  # 10:00 .. 15:00 NY time (11/day)
LOOKBACKS = (5, 15, 30, 60)
REL_VOL_DAYS = 20
REL_VOL_MIN_DAYS = 5
DAILY_VOL_DAYS = 20
MARKET_SYMBOLS = ("SPY", "QQQ")

OWN_FEATURES = [
    "r_5",
    "r_15",
    "r_30",
    "r_60",
    "r_open",
    "gap",
    "prev_ret",
    "vwap_dist",
    "range_pos",
    "rel_vol",
    "vol_today",
    "vol_20d",
    "minutes_since_open",
]
MARKET_FEATURES = ["r_15", "r_60", "r_open", "vwap_dist"]
MARKET_FEATURE_COLUMNS = [
    f"{sym.lower()}_{name}"
    for sym in MARKET_SYMBOLS
    for name in MARKET_FEATURES
]
FEATURE_COLUMNS = OWN_FEATURES + MARKET_FEATURE_COLUMNS

_META_COLUMNS = [
    "date",
    "symbol",
    "decision_minute",
    "entry_time",
    "entry_price",
    "exit_time",
    "exit_price",
    "exit_reason",
    "target",
]
_ROW_COLUMNS = _META_COLUMNS + OWN_FEATURES


def _empty_rows() -> pd.DataFrame:
    df = pd.DataFrame(columns=_ROW_COLUMNS)
    for col in OWN_FEATURES:
        df[col] = df[col].astype(np.float32)
    return df


def build_rows(
    symbol: str,
    bars: pd.DataFrame,
    calendar: pd.DataFrame,
    decision_minutes: tuple[int, ...] = DECISION_MINUTES,
) -> pd.DataFrame:
    """Build causal feature and target rows for one symbol across session days."""
    if bars.empty or calendar.empty:
        return _empty_rows()

    cal_pos_by_date = {d: i for i, d in enumerate(calendar.index)}
    early_arr = calendar["early_close"].to_numpy(dtype=bool)

    vol_history: deque[tuple[float, ...]] = deque(maxlen=REL_VOL_DAYS)
    daily_rets: deque[float] = deque(maxlen=DAILY_VOL_DAYS)
    last_yielded_cal_pos: int | None = None
    last_yielded_close: float | None = None
    last_yielded_prev_close: float | None = None

    records: list[dict[str, Any]] = []

    for day in split_days(bars, calendar):
        times = day.times
        n = len(times)
        if n == 0:
            continue

        cal_pos = cal_pos_by_date[day.date]
        open_ = day.open
        high = day.high
        low = day.low
        close = day.close
        volume = day.volume
        vwap = day.vwap

        # Determine previous session's close-to-close return without leaking today.
        prev_ret = float("nan")
        intervening_early = False
        if day.prev_close is not None and day.prev_close > 0.0 and last_yielded_cal_pos is not None:
            if cal_pos == last_yielded_cal_pos + 1:
                if last_yielded_prev_close is not None and last_yielded_prev_close > 0.0:
                    prev_ret = day.prev_close / last_yielded_prev_close - 1.0
            elif (
                cal_pos == last_yielded_cal_pos + 2
                and bool(early_arr[last_yielded_cal_pos + 1])
                and last_yielded_close is not None
                and last_yielded_close > 0.0
            ):
                prev_ret = day.prev_close / last_yielded_close - 1.0
                intervening_early = True

        if intervening_early and np.isfinite(prev_ret):
            daily_rets.append(prev_ret)

        vol_20d = (
            float(np.std(list(daily_rets), ddof=1))
            if len(daily_rets) >= REL_VOL_MIN_DAYS
            else float("nan")
        )

        # Precompute cumulative arrays for O(1) lookup at each decision time.
        cum_vol = np.cumsum(volume)
        tp = np.where(np.isnan(vwap), (high + low + close) / 3.0, vwap)
        cum_pv = np.cumsum(tp * volume)
        cum_high = np.maximum.accumulate(high)
        cum_low = np.minimum.accumulate(low)

        has_open_bar = int(times[0]) == 570
        open_0 = float(open_[0])
        gap = (
            open_0 / day.prev_close - 1.0
            if has_open_bar and day.prev_close is not None and day.prev_close > 0.0
            else float("nan")
        )

        forced_idx, forced_price, forced_reason = _forced_flat(day)
        exit_min = int(times[forced_idx]) if forced_idx is not None else int(times[-1])
        day_exit_time = _minute_ts(day.date, exit_min)

        cumvol_today: list[float] = []

        for t_idx, t_min in enumerate(decision_minutes):
            idx = int(np.searchsorted(times, t_min, side="left"))
            vol_before = float(cum_vol[idx - 1]) if idx > 0 else 0.0
            cumvol_today.append(vol_before)

            if idx == 0:
                continue

            # Skip rows whose fill bar is at or after the 15:55 forced flat.
            if idx < n and int(times[idx]) >= FLAT_MINUTE:
                continue

            if idx < n:
                entry_price = float(open_[idx])
                entry_time: Any = _minute_ts(day.date, int(times[idx]))
                exit_price = forced_price
                exit_time: Any = day_exit_time
                exit_reason = forced_reason
                target = exit_price / entry_price - 1.0 if entry_price > 0.0 else float("nan")
            else:
                entry_price = float("nan")
                entry_time = pd.NaT
                exit_price = float("nan")
                exit_time = pd.NaT
                exit_reason = ""
                target = float("nan")

            p_t = float(close[idx - 1])

            rets_k: dict[int, float] = {}
            for k in LOOKBACKS:
                idx_k = int(np.searchsorted(times[:idx], t_min - k, side="left"))
                if idx_k == 0:
                    rets_k[k] = float("nan")
                else:
                    p_k = float(close[idx_k - 1])
                    rets_k[k] = p_t / p_k - 1.0 if p_k > 0.0 else float("nan")

            r_open = p_t / open_0 - 1.0 if has_open_bar and open_0 > 0.0 else float("nan")

            if vol_before > 0.0:
                vwap_before = float(cum_pv[idx - 1]) / vol_before
                vwap_dist = p_t / vwap_before - 1.0 if vwap_before > 0.0 else float("nan")
            else:
                vwap_dist = float("nan")

            high_before = float(cum_high[idx - 1])
            low_before = float(cum_low[idx - 1])
            span = high_before - low_before
            range_pos = (p_t - low_before) / span if span > 0.0 else float("nan")

            if len(vol_history) >= REL_VOL_MIN_DAYS:
                mean_hist = float(np.mean([h[t_idx] for h in vol_history]))
                rel_vol = vol_before / mean_hist if mean_hist > 0.0 else float("nan")
            else:
                rel_vol = float("nan")

            if idx >= 3:
                c_slice = close[:idx]
                vol_today = (
                    float(np.std(np.diff(np.log(c_slice)), ddof=1))
                    if np.all(c_slice > 0.0)
                    else float("nan")
                )
            else:
                vol_today = float("nan")

            records.append(
                {
                    "date": day.date,
                    "symbol": symbol,
                    "decision_minute": int(t_min),
                    "entry_time": entry_time,
                    "entry_price": entry_price,
                    "exit_time": exit_time,
                    "exit_price": exit_price,
                    "exit_reason": exit_reason,
                    "target": target,
                    "r_5": rets_k[5],
                    "r_15": rets_k[15],
                    "r_30": rets_k[30],
                    "r_60": rets_k[60],
                    "r_open": r_open,
                    "gap": gap,
                    "prev_ret": prev_ret,
                    "vwap_dist": vwap_dist,
                    "range_pos": range_pos,
                    "rel_vol": rel_vol,
                    "vol_today": vol_today,
                    "vol_20d": vol_20d,
                    "minutes_since_open": float(t_min - 570),
                }
            )

        # Append today's values to history only after today's rows are built.
        vol_history.append(tuple(cumvol_today))
        today_close = float(close[-1])
        if day.prev_close is not None and day.prev_close > 0.0:
            daily_rets.append(today_close / day.prev_close - 1.0)
        last_yielded_cal_pos = cal_pos
        last_yielded_close = today_close
        last_yielded_prev_close = day.prev_close

    if not records:
        return _empty_rows()

    df = pd.DataFrame(records, columns=_ROW_COLUMNS)
    for col in OWN_FEATURES:
        df[col] = df[col].astype(np.float32)
    return df


def add_market_features(
    rows: pd.DataFrame,
    market_rows: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Left-join SPY and QQQ context features onto `rows` by (date, decision_minute)."""
    out = rows.copy()
    for sym in MARKET_SYMBOLS:
        prefixed = {name: f"{sym.lower()}_{name}" for name in MARKET_FEATURES}
        mkt = market_rows.get(sym)
        if mkt is None or mkt.empty:
            for col in prefixed.values():
                out[col] = np.float32(np.nan)
            continue

        sub = (
            mkt[["date", "decision_minute"] + MARKET_FEATURES]
            .drop_duplicates(subset=["date", "decision_minute"])
            .rename(columns=prefixed)
        )
        out = out.merge(sub, on=["date", "decision_minute"], how="left")

    for col in FEATURE_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype(np.float32)
    return out
