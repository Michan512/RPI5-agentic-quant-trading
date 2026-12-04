"""
Position-state helper for stateless strategies.

Strategies receive a PriceView cut at today's close and cannot persist state
across calls. ``track_position`` replays simulated entries and exits over a
fixed trailing window so a rule can depend on its own simulated entry price or
peak since entry while remaining stateless and giving identical answers on live
(~3 years of history) and backtest (18+ years of history):

    st = track_position(px, enter=px > px.rolling(200).mean(), trailing_stop=0.10)
    if st["in_position"].iloc[-1]: ...hold...
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_LOOKBACK = 500       # live keeps ~756 trading days; leave room for indicator warm-up (e.g. a 200-day average)
DEFAULT_LOOKBACK = 378   # ~1.5 years

COLUMNS = (
    "in_position",
    "entry_date",
    "entry_price",
    "return_since_entry",
    "peak_since_entry",
    "drawdown_from_peak",
    "days_held",
    "exit_reason",
)


def _validate_threshold(name: str, value: float | None) -> None:
    if value is not None and not (value > 0):
        raise ValueError(f"{name} must be a positive fraction or None, got {value!r}")


def _to_bool_array(series: pd.Series, index: pd.Index) -> np.ndarray:
    aligned = series.reindex(index)
    arr = aligned.to_numpy()
    return np.where(pd.isna(arr), False, arr).astype(bool)


def track_position(
    close: pd.Series,
    enter: pd.Series,
    exit: pd.Series | None = None,
    *,
    take_profit: float | None = None,
    stop_loss: float | None = None,
    trailing_stop: float | None = None,
    cooldown_days: int = 0,
    rearm: bool = True,
    lookback: int = DEFAULT_LOOKBACK,
) -> pd.DataFrame:
    """Replay simulated position state over the last ``lookback`` rows of ``close``.

    Parameters
    ----------
    close : pd.Series
        Close prices indexed by date. Only the last ``lookback`` rows are used,
        starting flat at the first row of that window so live and backtest
        produce identical results for the same recent history.
    enter : pd.Series
        Boolean entry signal aligned to ``close`` by date (missing/NaN -> False).
    exit : pd.Series | None
        Optional boolean exit signal aligned to ``close`` by date (missing/NaN -> False).
    take_profit : float | None
        Positive fraction (e.g. 0.2 = +20%). Exit when ``close / entry_price - 1 >= take_profit``.
    stop_loss : float | None
        Positive fraction (e.g. 0.1 = -10%). Exit when ``close / entry_price - 1 <= -stop_loss``.
    trailing_stop : float | None
        Positive fraction (e.g. 0.1 = -10%). Updates ``peak_since_entry`` with
        today's close first, then exits when ``close / peak_since_entry - 1 <= -trailing_stop``.
    cooldown_days : int
        Minimum number of trading days (rows) strictly after an exit day before
        re-entry is allowed (0 allows re-entry on the day after an exit, never on
        the exit day itself).
    rearm : bool
        If True (default), after an exit the ``enter`` signal must be False on at
        least one day after the exit day before it can trigger again.
    lookback : int
        Number of trailing rows of ``close`` to inspect (1 to ``MAX_LOOKBACK``).

    Notes
    -----
    ``entry_price`` is recorded as that day's close; the engine fills at the next
    open, so the real fill differs slightly; thresholds are percentages so this
    rarely matters.

    When ``close`` is NaN on a day, the previous day's position state is carried
    forward unchanged with no entry or exit.

    Exit priority on any day in position:
    1. ``take_profit``
    2. ``stop_loss``
    3. ``trailing_stop``
    4. ``exit_signal`` (from ``exit``)

    Returns
    -------
    pd.DataFrame
        Indexed by the window dates with columns: ``in_position``, ``entry_date``,
        ``entry_price``, ``return_since_entry``, ``peak_since_entry``,
        ``drawdown_from_peak``, ``days_held`` (0 on entry day and when flat, +1 per
        row held after entry), and ``exit_reason`` (``""`` except on exit days).
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or not (1 <= lookback <= MAX_LOOKBACK):
        raise ValueError(f"lookback must be an integer between 1 and {MAX_LOOKBACK}, got {lookback!r}")
    if isinstance(cooldown_days, bool) or not isinstance(cooldown_days, int) or cooldown_days < 0:
        raise ValueError(f"cooldown_days must be a non-negative integer, got {cooldown_days!r}")
    _validate_threshold("take_profit", take_profit)
    _validate_threshold("stop_loss", stop_loss)
    _validate_threshold("trailing_stop", trailing_stop)

    if len(close) == 0:
        return pd.DataFrame(
            {
                "in_position": pd.Series(dtype=bool),
                "entry_date": pd.Series(dtype="datetime64[ns]"),
                "entry_price": pd.Series(dtype=float),
                "return_since_entry": pd.Series(dtype=float),
                "peak_since_entry": pd.Series(dtype=float),
                "drawdown_from_peak": pd.Series(dtype=float),
                "days_held": pd.Series(dtype=int),
                "exit_reason": pd.Series(dtype=object),
            },
            index=close.index,
        )

    win = close.iloc[-lookback:]
    win_idx = win.index
    n = len(win)

    close_arr = win.to_numpy(dtype=float)
    enter_arr = _to_bool_array(enter, win_idx)
    exit_arr = _to_bool_array(exit, win_idx) if exit is not None else None

    out_in_pos = np.zeros(n, dtype=bool)
    out_entry_date: list = [pd.NaT] * n
    out_entry_price = np.full(n, np.nan, dtype=float)
    out_ret = np.full(n, np.nan, dtype=float)
    out_peak = np.full(n, np.nan, dtype=float)
    out_dd = np.full(n, np.nan, dtype=float)
    out_days = np.zeros(n, dtype=int)
    out_reason = [""] * n

    in_pos = False
    cur_entry_date = pd.NaT
    cur_entry_price = np.nan
    cur_peak = np.nan
    cur_ret = np.nan
    cur_dd = np.nan
    cur_days = 0
    last_exit_idx = -1
    armed = True

    for i in range(n):
        px = close_arr[i]
        if np.isnan(px):
            out_in_pos[i] = in_pos
            out_entry_date[i] = cur_entry_date
            out_entry_price[i] = cur_entry_price
            out_ret[i] = cur_ret
            out_peak[i] = cur_peak
            out_dd[i] = cur_dd
            out_days[i] = cur_days
            continue

        if in_pos:
            ret = px / cur_entry_price - 1.0
            if px > cur_peak:
                cur_peak = px
            dd = px / cur_peak - 1.0

            reason = ""
            if take_profit is not None and ret >= take_profit:
                reason = "take_profit"
            elif stop_loss is not None and ret <= -stop_loss:
                reason = "stop_loss"
            elif trailing_stop is not None and dd <= -trailing_stop:
                reason = "trailing_stop"
            elif exit_arr is not None and exit_arr[i]:
                reason = "exit_signal"

            if reason:
                in_pos = False
                cur_entry_date = pd.NaT
                cur_entry_price = np.nan
                cur_peak = np.nan
                cur_ret = np.nan
                cur_dd = np.nan
                cur_days = 0
                last_exit_idx = i
                armed = not rearm
                out_reason[i] = reason
            else:
                cur_days += 1
                cur_ret = ret
                cur_dd = dd
                out_in_pos[i] = True
                out_entry_date[i] = cur_entry_date
                out_entry_price[i] = cur_entry_price
                out_ret[i] = cur_ret
                out_peak[i] = cur_peak
                out_dd[i] = cur_dd
                out_days[i] = cur_days
        else:
            if not armed and not enter_arr[i]:
                armed = True
            cooldown_ok = last_exit_idx < 0 or (i - last_exit_idx) > cooldown_days
            if enter_arr[i] and armed and cooldown_ok:
                in_pos = True
                cur_entry_date = win_idx[i]
                cur_entry_price = px
                cur_peak = px
                cur_ret = 0.0
                cur_dd = 0.0
                cur_days = 0
                out_in_pos[i] = True
                out_entry_date[i] = cur_entry_date
                out_entry_price[i] = cur_entry_price
                out_ret[i] = cur_ret
                out_peak[i] = cur_peak
                out_dd[i] = cur_dd
                out_days[i] = cur_days

    return pd.DataFrame(
        {
            "in_position": out_in_pos,
            "entry_date": pd.to_datetime(out_entry_date),
            "entry_price": out_entry_price,
            "return_since_entry": out_ret,
            "peak_since_entry": out_peak,
            "drawdown_from_peak": out_dd,
            "days_held": out_days,
            "exit_reason": out_reason,
        },
        index=win_idx,
    )
