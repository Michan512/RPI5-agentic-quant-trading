"""
SPY intraday step-out overlay (pure functions, no file IO).

Holds SPY by default (including overnight) and steps out to cash intraday on
full trading days when the last VIX close before the day is >= 20 and price
breaks below the volatility band at a half-hour check. Re-enters at a later
check when price recovers above min(band, VWAP), or at the 15:55 flat.

Rules are fixed in research/intraday/SPY_STEPOUT_PLAN.md.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from research.intraday.engine import _to_ny_index
from research.intraday.settings import FLAT_MINUTE

VERSION = "spy_stepout_v1"
VIX_MIN = 20.0
SIGMA_DAYS = 14
CHECKS = range(600, 901, 30)  # 10:00 .. 15:00 NY, minute-of-day
LAST_REBUY_CHECK = 930  # 15:30 NY
MAX_STALE_MIN = 5
VIX_MAX_AGE_DAYS = 5
EARLY_CLOSE_MINUTE = 780  # 13:00 NY

_OPEN_MINUTE = 570  # 09:30 NY
_PROFILE_CHECKS = tuple(range(600, LAST_REBUY_CHECK + 1, 30))  # 600 .. 930 (12 checks)
_TRADING_DAYS_PER_YEAR = 252

TRADE_COLUMNS = [
    "date",
    "sell_check",
    "sell_minute",
    "sell_price",
    "buy_minute",
    "buy_price",
    "reason",
    "band",
    "vix",
    "gross",
]


def _empty_info() -> dict[str, int]:
    return {
        "early_close_days": 0,
        "days_no_open_bar": 0,
        "days_no_sigma": 0,
        "days_vix_below": 0,
        "days_no_vix": 0,
        "days_no_prev_close": 0,
        "days_eligible": 0,
    }


def _prepare_vix(vix_close: pd.Series | None) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if vix_close is None or len(vix_close) == 0:
        return pd.DatetimeIndex([]), np.array([], dtype=float)
    vals = pd.to_numeric(vix_close, errors="coerce").to_numpy(dtype=float)
    idx = pd.DatetimeIndex(vix_close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    finite = np.isfinite(vals)
    if not finite.any():
        return pd.DatetimeIndex([]), np.array([], dtype=float)
    s = pd.Series(vals[finite], index=idx[finite]).sort_index()
    return pd.DatetimeIndex(s.index), s.to_numpy(dtype=float)


def _lookup_vix(
    vix_dates: pd.DatetimeIndex,
    vix_vals: np.ndarray,
    cal_date: pd.Timestamp,
) -> float | None:
    if len(vix_dates) == 0:
        return None
    pos = int(vix_dates.searchsorted(cal_date, side="left")) - 1
    if pos < 0:
        return None
    if (cal_date - vix_dates[pos]).days > VIX_MAX_AGE_DAYS:
        return None
    return float(vix_vals[pos])


def step_outs(
    bars: pd.DataFrame,
    calendar: pd.DataFrame,
    vix_close: pd.Series,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Compute intraday SPY step-out trades over `calendar`.

    Parameters
    ----------
    bars : DataFrame
        1-minute bars with a NY (or tz-aware) DatetimeIndex and open/high/low/close/volume columns.
    calendar : DataFrame
        From engine.session_days (tz-naive date index, columns last_minute, early_close).
    vix_close : Series
        Daily VIX close series indexed by tz-naive dates.

    Returns
    -------
    (trades, info)
        trades DataFrame with TRADE_COLUMNS and info dict of session eligibility counts.
    """
    info = _empty_info()
    if bars.empty or calendar.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS), info

    df = bars if bars.index.is_monotonic_increasing else bars.sort_index()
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

    slices_by_date: dict[pd.Timestamp, tuple[int, int]] = {
        dates[s]: (int(s), int(e)) for s, e in zip(starts, ends)
    }

    cal = calendar if calendar.index.is_monotonic_increasing else calendar.sort_index()
    vix_dates, vix_vals = _prepare_vix(vix_close)

    profiles: deque[np.ndarray] = deque(maxlen=SIGMA_DAYS)
    prev_close: float | None = None
    trades: list[dict[str, Any]] = []
    n_sell_checks = len(CHECKS)
    n_prof_checks = len(_PROFILE_CHECKS)

    for raw_date, is_early in zip(cal.index, cal["early_close"]):
        cal_date = pd.Timestamp(raw_date)
        if cal_date.tzinfo is not None:
            cal_date = cal_date.tz_localize(None)
        cal_date = cal_date.normalize()

        bounds = slices_by_date.get(cal_date)
        if bool(is_early):
            info["early_close_days"] += 1
            if bounds is not None:
                s, e = bounds
                t_day = times_arr[s:e]
                c_day = close_arr[s:e]
                cut = int(np.searchsorted(t_day, EARLY_CLOSE_MINUTE, side="left"))
                if cut > 0 and np.isfinite(c_day[cut - 1]):
                    prev_close = float(c_day[cut - 1])
                else:
                    prev_close = None
            else:
                prev_close = None
            continue

        if bounds is None:
            info["days_no_open_bar"] += 1
            prev_close = None
            continue

        s, e = bounds
        t = times_arr[s:e]
        o = open_arr[s:e]
        h = high_arr[s:e]
        l = low_arr[s:e]
        c = close_arr[s:e]
        v = vol_arr[s:e]

        next_prev_close = float(c[-1]) if len(c) > 0 and np.isfinite(c[-1]) else None

        open_pos = int(np.searchsorted(t, _OPEN_MINUTE, side="left"))
        has_open = (
            open_pos < len(t)
            and int(t[open_pos]) == _OPEN_MINUTE
            and np.isfinite(o[open_pos])
            and o[open_pos] > 0.0
        )

        # Build today's profile from bars strictly before each check minute;
        # appended ONLY after today's decision so sigma uses strictly earlier sessions.
        today_prof: np.ndarray | None = None
        if has_open:
            open_px = float(o[open_pos])
            prof = np.empty(n_prof_checks, dtype=float)
            last_idxs = np.searchsorted(t, _PROFILE_CHECKS, side="left") - 1
            valid_prof = True
            for j, bi in enumerate(last_idxs):
                if bi >= 0 and np.isfinite(c[bi]):
                    prof[j] = abs(c[bi] / open_px - 1.0)
                else:
                    valid_prof = False
                    break
            if valid_prof:
                today_prof = prof

        if not has_open:
            info["days_no_open_bar"] += 1
        elif len(profiles) < SIGMA_DAYS:
            info["days_no_sigma"] += 1
        elif prev_close is None or not np.isfinite(prev_close):
            info["days_no_prev_close"] += 1
        else:
            vix_today = _lookup_vix(vix_dates, vix_vals, cal_date)
            if vix_today is None:
                info["days_no_vix"] += 1
            elif vix_today < VIX_MIN:
                info["days_vix_below"] += 1
            else:
                info["days_eligible"] += 1
                sigma = np.mean(profiles, axis=0)
                anchor = min(float(o[open_pos]), prev_close)
                band = anchor * (1.0 - sigma)

                # Sell search over CHECKS (10:00 .. 15:00)
                sell_j: int | None = None
                sell_fill_i: int | None = None
                sell_check = 0
                sell_minute = 0
                sell_price = 0.0
                sell_band = 0.0

                check_pos = np.searchsorted(t, _PROFILE_CHECKS, side="left")
                for j in range(n_sell_checks):
                    T = _PROFILE_CHECKS[j]
                    fill_i = int(check_pos[j])
                    last_i = fill_i - 1
                    if last_i < 0:
                        continue
                    if T - int(t[last_i]) > MAX_STALE_MIN:
                        continue
                    px = float(c[last_i])
                    if not np.isfinite(px):
                        continue
                    if px < band[j]:
                        if fill_i >= len(t) or int(t[fill_i]) >= FLAT_MINUTE:
                            break
                        sell_j = j
                        sell_fill_i = fill_i
                        sell_check = T
                        sell_minute = int(t[fill_i])
                        sell_price = float(o[fill_i])
                        sell_band = float(band[j])
                        break

                if sell_j is not None and sell_fill_i is not None:
                    # Precompute cumulative VWAP once for buy-back checks.
                    typical = (h + l + c) / 3.0
                    valid_v = np.isfinite(typical) & np.isfinite(v)
                    cum_pv = np.cumsum(np.where(valid_v, typical * v, 0.0))
                    cum_v = np.cumsum(np.where(valid_v, v, 0.0))

                    buy_minute = 0
                    buy_price = 0.0
                    reason = ""

                    for j2 in range(sell_j + 1, n_prof_checks):
                        T2 = _PROFILE_CHECKS[j2]
                        fill_i = int(check_pos[j2])
                        last_i = fill_i - 1
                        if last_i < 0:
                            continue
                        if T2 - int(t[last_i]) > MAX_STALE_MIN:
                            continue
                        px = float(c[last_i])
                        if not np.isfinite(px):
                            continue
                        level = float(band[j2])
                        if cum_v[last_i] > 0.0:
                            vwap_t = float(cum_pv[last_i] / cum_v[last_i])
                            if vwap_t < level:
                                level = vwap_t
                        if px > level:
                            if fill_i <= sell_fill_i:
                                continue
                            if fill_i < len(t) and int(t[fill_i]) < FLAT_MINUTE:
                                buy_minute = int(t[fill_i])
                                buy_price = float(o[fill_i])
                                reason = "signal"
                                break

                    if not reason:
                        flat_i = int(np.searchsorted(t, FLAT_MINUTE, side="left"))
                        if flat_i < len(t):
                            buy_minute = int(t[flat_i])
                            buy_price = float(o[flat_i])
                            reason = "flat"
                        else:
                            buy_minute = int(t[-1])
                            buy_price = float(c[-1])
                            reason = "lastbar"

                    trades.append(
                        {
                            "date": cal_date,
                            "sell_check": int(sell_check),
                            "sell_minute": int(sell_minute),
                            "sell_price": float(sell_price),
                            "buy_minute": int(buy_minute),
                            "buy_price": float(buy_price),
                            "reason": reason,
                            "band": float(sell_band),
                            "vix": float(vix_today),
                            "gross": float(sell_price / buy_price - 1.0),
                        }
                    )

        if today_prof is not None:
            profiles.append(today_prof)
        prev_close = next_prev_close

    if not trades:
        return pd.DataFrame(columns=TRADE_COLUMNS), info
    return pd.DataFrame(trades, columns=TRADE_COLUMNS), info


def overlay_returns(
    spy_ret: pd.Series,
    trades: pd.DataFrame,
    fee_bps: float,
    slippage_bps: float,
    cost_multiplier: float = 1.0,
) -> pd.Series:
    """
    Apply intraday step-out trades to a daily SPY total-return series.

    Non-trade days equal `spy_ret` exactly. Trade days return
    (1 + spy_ret) * (sell_price / buy_price) * (1 - c) / (1 + c) - 1.
    """
    out = spy_ret.astype(float).copy()
    if trades.empty:
        return out

    trade_dates = pd.DatetimeIndex(trades["date"])
    missing = trade_dates.difference(out.index)
    if len(missing) > 0:
        raise ValueError(f"Trade date(s) not in spy_ret: {list(missing[:5])}")

    c = (fee_bps + slippage_bps) * cost_multiplier / 1e4
    sell = trades["sell_price"].to_numpy(dtype=float)
    buy = trades["buy_price"].to_numpy(dtype=float)
    factor = pd.Series((sell / buy) * (1.0 - c) / (1.0 + c), index=trade_dates)
    out.loc[trade_dates] = (1.0 + out.loc[trade_dates]) * factor - 1.0
    return out


def period_metrics(
    ret: pd.Series,
    start: Any,
    end: Any,
    trades: pd.DataFrame,
) -> dict[str, Any]:
    """Compute portfolio and trade metrics over [start, end] (same formulas for overlay and benchmark)."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    years = (end_ts - start_ts).days / 365.25

    daily = ret.astype(float)
    if len(daily) == 0:
        total_return = 0.0
        max_dd = 0.0
    else:
        eq = (1.0 + daily).cumprod().to_numpy(dtype=float)
        total_return = float(eq[-1] - 1.0)
        eq_with_start = np.concatenate(([1.0], eq))
        peak = np.maximum.accumulate(eq_with_start)
        max_dd = float(np.min(eq_with_start / peak - 1.0))

    if years > 0 and (1.0 + total_return) > 0.0:
        cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0)
    elif years > 0 and (1.0 + total_return) <= 0.0:
        cagr = -1.0
    else:
        cagr = float("nan")

    ann_vol = float(daily.std() * np.sqrt(_TRADING_DAYS_PER_YEAR)) if len(daily) > 1 else 0.0
    sharpe = (
        float((daily.mean() * _TRADING_DAYS_PER_YEAR) / ann_vol)
        if ann_vol > 0.0
        else float("nan")
    )

    n_trades = int(len(trades))
    trades_per_year = float(n_trades / years) if years > 0 else float("nan")
    if n_trades > 0 and "net" in trades.columns:
        avg_trade_ret = float(trades["net"].mean())
    elif n_trades > 0 and "gross" in trades.columns:
        avg_trade_ret = float(trades["gross"].mean())
    else:
        avg_trade_ret = float("nan")

    yearly: dict[int, float] = {}
    if len(daily) > 0:
        for yr in sorted(daily.index.year.unique()):
            yr_rets = daily[daily.index.year == yr]
            yearly[int(yr)] = float((1.0 + yr_rets).prod() - 1.0)

    return {
        "cagr": cagr,
        "total_return": total_return,
        "ann_vol": ann_vol,
        "sharpe_rf0": sharpe,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "trades_per_year": trades_per_year,
        "avg_trade_ret": avg_trade_ret,
        "yearly": yearly,
    }


def without_best(trades: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Drop the `n` trades with the largest gross gain (so those days revert to SPY)."""
    if trades.empty or n <= 0:
        return trades.copy()
    return (
        trades.sort_values("gross", ascending=False, kind="mergesort")
        .iloc[n:]
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )


def gain_stats(
    trades: pd.DataFrame,
    fee_bps: float,
    slippage_bps: float,
) -> dict[str, Any]:
    """Return n, mean_gross, mean_net, and t_gross (nan if n < 2) for step-out trades."""
    n = int(len(trades))
    if n == 0:
        return {
            "n": 0,
            "mean_gross": float("nan"),
            "mean_net": float("nan"),
            "t_gross": float("nan"),
        }

    gross = trades["gross"].to_numpy(dtype=float)
    c = (fee_bps + slippage_bps) / 1e4
    net = (1.0 + gross) * (1.0 - c) / (1.0 + c) - 1.0
    mean_gross = float(np.mean(gross))
    mean_net = float(np.mean(net))

    if n < 2:
        t_gross = float("nan")
    else:
        sd = float(np.std(gross, ddof=1))
        t_gross = float(mean_gross / (sd / np.sqrt(n))) if sd > 0.0 else float("nan")

    return {
        "n": n,
        "mean_gross": mean_gross,
        "mean_net": mean_net,
        "t_gross": t_gross,
    }
