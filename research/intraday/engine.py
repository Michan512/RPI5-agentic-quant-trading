"""
Intraday backtest engine.

Rules:
- Decide on a bar's close; fill at the next bar's open.
- Flat every day by 15:55 New York time (no overnight positions).
- No trades on early-close days (NYSE's published 13:00 closes, or last bar before 15:00 NY).
- Cash account, long only: 25% of start-of-day equity per slot, at most 4 slots
  per day, each dollar used at most once per day (no reuse after an exit).
- Costs (fee + slippage) charged per side on every trade.

Known limits:
- Next-bar-open fills ignore order-book queueing and partial fills.
- Minute bars are split-adjusted but not dividend-adjusted, so a large
  ex-dividend drop can look like an overnight gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from research.data.minute import MINUTE_DIR, load_minute
from research.intraday.settings import (
    EARLY_CLOSE_LAST_BAR_BEFORE,
    FEE_BPS,
    FLAT_MINUTE,
    INITIAL_CASH,
    MAX_SLOTS,
    NYSE_EARLY_CLOSES,
    SLIPPAGE_BPS,
    SLOT_FRACTION,
)
from research.intraday.setups import DayBars, IntradaySetup

_NY_TZ = "America/New_York"
_TRADING_DAYS_PER_YEAR = 252
_CANDIDATE_COLUMNS = [
    "date",
    "symbol",
    "entry_time",
    "entry_price",
    "exit_time",
    "exit_price",
    "reason",
    "plain_entry_price",
    "plain_exit_price",
]


@dataclass
class IntradayResult:
    """Output of a single intraday portfolio simulation."""

    name: str
    equity: pd.Series
    daily_returns: pd.Series
    trades: pd.DataFrame
    costs_bps_per_side: float
    dropped: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)


def _to_ny_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        return index.tz_localize(_NY_TZ)
    return index.tz_convert(_NY_TZ)


def _minute_ts(date: pd.Timestamp, minute_of_day: int) -> pd.Timestamp:
    return (date + pd.Timedelta(minutes=int(minute_of_day))).tz_localize(_NY_TZ)


def session_days(reference_bars: pd.DataFrame) -> pd.DataFrame:
    """
    Build the session calendar from a reference symbol's bars (e.g. SPY).

    Returns a DataFrame indexed by tz-naive NY date with columns:
    - last_minute: minute-of-day of the last bar
    - early_close: True on a date in NYSE_EARLY_CLOSES or if last_minute < EARLY_CLOSE_LAST_BAR_BEFORE
    """
    if reference_bars.empty:
        return pd.DataFrame(
            {"last_minute": pd.Series(dtype="int64"), "early_close": pd.Series(dtype="bool")},
            index=pd.DatetimeIndex([], name="date"),
        )

    idx = _to_ny_index(reference_bars.index)
    minutes = pd.Series(idx.hour * 60 + idx.minute, index=idx.tz_localize(None).normalize())
    last_min = minutes.groupby(level=0).max().sort_index().astype("int64")
    cal = pd.DataFrame(
        {
            "last_minute": last_min,
            "early_close": (last_min < EARLY_CLOSE_LAST_BAR_BEFORE)
            | last_min.index.strftime("%Y-%m-%d").isin(NYSE_EARLY_CLOSES),
        }
    )
    cal.index.name = "date"
    return cal


def split_days(bars: pd.DataFrame, calendar: pd.DataFrame) -> Iterator[DayBars]:
    """
    Yield DayBars for one symbol over non-early-close calendar dates.

    prev_close is the close of this symbol's last bar on the immediately
    preceding calendar row (including early-close days), or None if absent.
    """
    if bars.empty or calendar.empty:
        return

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
    if "vwap" in df.columns:
        vwap_arr = pd.to_numeric(df["vwap"], errors="coerce").to_numpy(dtype=float)
    else:
        vwap_arr = np.full(len(df), np.nan, dtype=float)

    slices_by_date: dict[pd.Timestamp, tuple[int, int]] = {
        dates[s]: (int(s), int(e)) for s, e in zip(starts, ends)
    }

    prev_close: float | None = None
    for cal_date, is_early in zip(calendar.index, calendar["early_close"]):
        bounds = slices_by_date.get(cal_date)
        if bounds is not None:
            s, e = bounds
            if not bool(is_early):
                yield DayBars(
                    times=times_arr[s:e],
                    open=open_arr[s:e],
                    high=high_arr[s:e],
                    low=low_arr[s:e],
                    close=close_arr[s:e],
                    volume=vol_arr[s:e],
                    vwap=vwap_arr[s:e],
                    prev_close=prev_close,
                    date=cal_date,
                )
            prev_close = float(close_arr[e - 1])
        else:
            prev_close = None


def _forced_flat(day: DayBars) -> tuple[int | None, float, str]:
    forced_idxs = np.flatnonzero(day.times >= FLAT_MINUTE)
    if len(forced_idxs) > 0:
        f_idx = int(forced_idxs[0])
        return f_idx, float(day.open[f_idx]), "forced"
    return None, float(day.close[-1]), "forced_lastbar"


def candidate_trades(
    setup: IntradaySetup,
    symbol: str,
    bars: pd.DataFrame,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """Run `setup` across one symbol's days and return candidate trades."""
    rows: list[dict[str, Any]] = []
    for day in split_days(bars, calendar):
        dec = setup.decide(day)
        if dec.entry is None or dec.entry + 1 >= len(day.times):
            continue

        entry_idx_fill = dec.entry + 1
        forced_idx, forced_price, forced_reason = _forced_flat(day)

        if forced_idx is not None and entry_idx_fill >= forced_idx:
            continue
        if forced_idx is None and entry_idx_fill >= len(day.times) - 1:
            continue

        entry_price = float(day.open[entry_idx_fill])
        entry_time = _minute_ts(day.date, int(day.times[entry_idx_fill]))

        if (
            dec.exit is not None
            and dec.exit + 1 < len(day.times)
            and (forced_idx is None or dec.exit + 1 < forced_idx)
        ):
            exit_idx_fill = dec.exit + 1
            exit_price = float(day.open[exit_idx_fill])
            exit_time = _minute_ts(day.date, int(day.times[exit_idx_fill]))
            reason = dec.reason
        else:
            exit_price = forced_price
            reason = forced_reason
            exit_min = int(day.times[forced_idx]) if forced_idx is not None else int(day.times[-1])
            exit_time = _minute_ts(day.date, exit_min)

        plain_entry = float(day.open[0]) if int(day.times[0]) == 570 else float("nan")
        rows.append(
            {
                "date": day.date,
                "symbol": symbol,
                "entry_time": entry_time,
                "entry_price": entry_price,
                "exit_time": exit_time,
                "exit_price": exit_price,
                "reason": reason,
                "plain_entry_price": plain_entry,
                "plain_exit_price": forced_price,
            }
        )

    if not rows:
        return pd.DataFrame(columns=_CANDIDATE_COLUMNS)
    return pd.DataFrame(rows, columns=_CANDIDATE_COLUMNS)


def allocate(
    candidates: pd.DataFrame,
    rank: list[str],
    max_slots: int = MAX_SLOTS,
) -> pd.DataFrame:
    """
    Keep up to `max_slots` candidates per day: earliest entry_time first,
    ties broken by position in `rank` (unranked symbols last, alphabetically).
    """
    if candidates.empty:
        return candidates.copy()

    rank_pos = {sym: i for i, sym in enumerate(rank)}
    n_rank = len(rank)
    df = candidates.copy()
    df["_rank"] = df["symbol"].map(lambda s: rank_pos.get(s, n_rank))
    df = df.sort_values(
        by=["date", "entry_time", "_rank", "symbol"],
        ascending=[True, True, True, True],
        kind="mergesort",
    )
    kept = df.groupby("date", sort=False).head(max_slots).drop(columns=["_rank"])
    return kept.reset_index(drop=True)


def trade_return(
    entry_price: float | pd.Series | np.ndarray,
    exit_price: float | pd.Series | np.ndarray,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
) -> float | pd.Series | np.ndarray:
    """Round-trip net return with per-side fee + slippage."""
    c = (fee_bps + slippage_bps) / 1e4
    return exit_price / entry_price * (1.0 - c) / (1.0 + c) - 1.0


def simulate(
    trades: pd.DataFrame,
    sessions_index: pd.DatetimeIndex,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    cost_multiplier: float = 1.0,
    initial_cash: float = INITIAL_CASH,
    plain: bool = False,
    name: str = "",
) -> IntradayResult:
    """Simulate daily-compounding slot-allocated trades over `sessions_index`."""
    eff_fee = fee_bps * cost_multiplier
    eff_slip = slippage_bps * cost_multiplier
    costs_bps = float(eff_fee + eff_slip)

    sessions = pd.DatetimeIndex(sessions_index, name="date").sort_values()
    session_set = set(sessions)

    df = trades.copy()
    if not df.empty:
        bad_dates = set(df["date"]) - session_set
        if bad_dates:
            raise ValueError(f"Trade date(s) not in sessions_index: {sorted(bad_dates)[:5]}")
        counts = df.groupby("date").size()
        if (counts > MAX_SLOTS).any():
            bad = counts[counts > MAX_SLOTS]
            raise ValueError(f"Date(s) exceed MAX_SLOTS={MAX_SLOTS}: {bad.to_dict()}")

    if plain:
        if df.empty:
            dropped = 0
            df["ret"] = pd.Series(dtype=float)
        else:
            valid = df["plain_entry_price"].notna() & df["plain_exit_price"].notna()
            dropped = int((~valid).sum())
            df = df.loc[valid].copy()
            df["ret"] = trade_return(
                df["plain_entry_price"], df["plain_exit_price"], eff_fee, eff_slip
            )
    else:
        dropped = 0
        if df.empty:
            df["ret"] = pd.Series(dtype=float)
        else:
            df["ret"] = trade_return(df["entry_price"], df["exit_price"], eff_fee, eff_slip)

    if df.empty or len(sessions) == 0:
        daily_returns = pd.Series(0.0, index=sessions, dtype=float)
    else:
        daily_sum = df.groupby("date")["ret"].sum()
        daily_returns = (SLOT_FRACTION * daily_sum).reindex(sessions, fill_value=0.0)
    daily_returns.index.name = "date"

    equity = initial_cash * (1.0 + daily_returns).cumprod()
    equity.index.name = "date"

    return IntradayResult(
        name=name,
        equity=equity,
        daily_returns=daily_returns,
        trades=df,
        costs_bps_per_side=costs_bps,
        dropped=dropped,
    )


def summarize(result: IntradayResult, start: Any, end: Any) -> dict[str, Any]:
    """Compute portfolio, trade, and calendar-year summary metrics."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    years = (end_ts - start_ts).days / 365.25

    eq = result.equity
    daily = result.daily_returns

    if len(eq) == 0:
        start_eq = INITIAL_CASH
        total_return = 0.0
        max_dd = 0.0
    else:
        r0 = float(daily.iloc[0])
        start_eq = float(eq.iloc[0]) / (1.0 + r0) if (1.0 + r0) != 0.0 else INITIAL_CASH
        total_return = float(eq.iloc[-1] / start_eq - 1.0)
        eq_with_start = np.concatenate(([start_eq], eq.to_numpy(dtype=float)))
        peak = np.maximum.accumulate(eq_with_start)
        max_dd = float(np.min(eq_with_start / peak - 1.0))

    if years > 0 and (1.0 + total_return) > 0:
        cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0)
    elif years > 0 and (1.0 + total_return) <= 0:
        cagr = -1.0
    else:
        cagr = float("nan")

    ann_vol = float(daily.std() * np.sqrt(_TRADING_DAYS_PER_YEAR)) if len(daily) > 1 else 0.0
    sharpe = float((daily.mean() * _TRADING_DAYS_PER_YEAR) / ann_vol) if ann_vol > 0 else float("nan")

    n_trades = int(len(result.trades))
    trades_per_year = float(n_trades / years) if years > 0 else float("nan")
    win_rate = float((result.trades["ret"] > 0).mean()) if n_trades > 0 else float("nan")
    avg_trade_ret = float(result.trades["ret"].mean()) if n_trades > 0 else float("nan")

    if len(daily) == 0:
        avg_invested = 0.0
        days_traded_share = 0.0
    else:
        counts_by_day = (
            result.trades.groupby("date").size().reindex(daily.index, fill_value=0)
            if n_trades > 0
            else pd.Series(0, index=daily.index)
        )
        avg_invested = float((SLOT_FRACTION * counts_by_day).mean())
        days_traded_share = float((counts_by_day > 0).mean())

    yearly: dict[int, float] = {}
    if len(daily) > 0:
        for yr in sorted(daily.index.year.unique()):
            yr_rets = daily[daily.index.year == yr]
            yearly[int(yr)] = float((1.0 + yr_rets).prod() - 1.0)
    years_positive = sum(1 for v in yearly.values() if v > 0.0)
    years_total = len(yearly)

    return {
        "cagr": cagr,
        "total_return": total_return,
        "ann_vol": ann_vol,
        "sharpe_rf0": sharpe,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "trades_per_year": trades_per_year,
        "win_rate": win_rate,
        "avg_trade_ret": avg_trade_ret,
        "avg_invested": avg_invested,
        "days_traded_share": days_traded_share,
        "yearly": yearly,
        "years_positive": years_positive,
        "years_total": years_total,
    }


def hold_ratios(bars: pd.DataFrame, calendar: pd.DataFrame) -> pd.Series:
    """Per day, forced-flat price / 09:30 open for one symbol (gross, before costs).

    Days without a 09:30 bar and early-close days are absent.
    """
    out: dict[pd.Timestamp, float] = {}
    for day in split_days(bars, calendar):
        if int(day.times[0]) != 570:
            continue
        _, flat_price, _ = _forced_flat(day)
        out[day.date] = flat_price / float(day.open[0])
    return pd.Series(out, dtype=float, name="ratio")


def intraday_hold_returns(
    bars: pd.DataFrame,
    calendar: pd.DataFrame,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
) -> pd.Series:
    """Net return of buying one symbol at the 09:30 open and selling at the forced flat, per day."""
    return trade_return(1.0, hold_ratios(bars, calendar), fee_bps, slippage_bps).rename("ret")


def exposure_matched_hold(
    allocated: pd.DataFrame,
    bars_by_symbol: dict[str, pd.DataFrame],
    calendar: pd.DataFrame,
    sessions_index: pd.DatetimeIndex,
    avg_invested: float,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    cost_multiplier: float = 1.0,
    initial_cash: float = INITIAL_CASH,
    name: str = "",
) -> IntradayResult:
    """
    The screen's timing benchmark (owner decision 2026-12-07, replacing the matched plain trade).

    Every session day, hold the symbols the setup traded in the period, from the 09:30 open to the
    15:55 flat, weighted by how often the setup traded each one (re-normalised over the symbols with a
    09:30 bar that day), at the setup's average invested share and with the same per-side costs.
    No day is chosen with information from later in that day, so a setup beats it only if its timing
    adds something beyond being in the same stocks during the day.
    """
    traded = set(allocated["symbol"]) if not allocated.empty else set()
    ratios = {sym: hold_ratios(bars_by_symbol[sym], calendar) for sym in traded if sym in bars_by_symbol}
    return exposure_matched_hold_from_ratios(allocated, ratios, sessions_index, avg_invested, fee_bps,
                                             slippage_bps, cost_multiplier, initial_cash, name)


def exposure_matched_hold_from_ratios(
    allocated: pd.DataFrame,
    ratios: dict[str, pd.Series],
    sessions_index: pd.DatetimeIndex,
    avg_invested: float,
    fee_bps: float = FEE_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    cost_multiplier: float = 1.0,
    initial_cash: float = INITIAL_CASH,
    name: str = "",
) -> IntradayResult:
    """exposure_matched_hold from precomputed hold_ratios (lets a runner load one symbol at a time)."""
    eff_fee = fee_bps * cost_multiplier
    eff_slip = slippage_bps * cost_multiplier
    sessions = pd.DatetimeIndex(sessions_index, name="date").sort_values()
    weights = allocated["symbol"].value_counts() if not allocated.empty else pd.Series(dtype=float)

    rets = {sym: trade_return(1.0, ratios[sym], eff_fee, eff_slip)
            for sym in weights.index if sym in ratios}
    if rets:
        panel = pd.DataFrame(rets).reindex(sessions)
        w = pd.Series({sym: float(weights[sym]) for sym in panel.columns})
        avail = panel.notna()
        wsum = avail.mul(w, axis=1).sum(axis=1)
        avg = panel.fillna(0.0).mul(w, axis=1).sum(axis=1) / wsum.where(wsum > 0)
        daily_returns = (float(avg_invested) * avg.fillna(0.0)).astype(float)
    else:
        daily_returns = pd.Series(0.0, index=sessions, dtype=float)
    daily_returns.index.name = "date"
    equity = initial_cash * (1.0 + daily_returns).cumprod()
    return IntradayResult(name=name, equity=equity, daily_returns=daily_returns,
                          trades=pd.DataFrame(columns=["date", "symbol", "ret"]),
                          costs_bps_per_side=float(eff_fee + eff_slip))


def run_setup(
    setup: IntradaySetup,
    bars_by_symbol: dict[str, pd.DataFrame],
    calendar: pd.DataFrame,
    rank: list[str],
    start: Any,
    end: Any,
    cost_multiplier: float = 1.0,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
) -> dict[str, Any]:
    """Run candidate generation, slot allocation, setup + matched plain simulation."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    cand_frames = [
        c
        for sym, bars in bars_by_symbol.items()
        if not (c := candidate_trades(setup, sym, bars, calendar)).empty
    ]
    if cand_frames:
        all_cands = pd.concat(cand_frames, ignore_index=True)
        all_cands = all_cands[
            (all_cands["date"] >= start_ts) & (all_cands["date"] <= end_ts)
        ].reset_index(drop=True)
    else:
        all_cands = pd.DataFrame(columns=_CANDIDATE_COLUMNS)

    n_candidates = int(len(all_cands))
    allocated = allocate(all_cands, rank, max_slots=MAX_SLOTS)

    sessions_index = calendar.index[(calendar.index >= start_ts) & (calendar.index <= end_ts)]
    eff_fee = FEE_BPS if fee_bps is None else fee_bps
    eff_slip = SLIPPAGE_BPS if slippage_bps is None else slippage_bps

    setup_res = simulate(
        allocated,
        sessions_index,
        fee_bps=eff_fee,
        slippage_bps=eff_slip,
        cost_multiplier=cost_multiplier,
        plain=False,
        name=setup.name,
    )
    setup_res.metrics = summarize(setup_res, start_ts, end_ts)

    plain_res = simulate(
        allocated,
        sessions_index,
        fee_bps=eff_fee,
        slippage_bps=eff_slip,
        cost_multiplier=cost_multiplier,
        plain=True,
        name=f"{setup.name}_plain",
    )
    plain_res.metrics = summarize(plain_res, start_ts, end_ts)

    hold_res = exposure_matched_hold(
        allocated,
        bars_by_symbol,
        calendar,
        sessions_index,
        avg_invested=setup_res.metrics["avg_invested"],
        fee_bps=eff_fee,
        slippage_bps=eff_slip,
        cost_multiplier=cost_multiplier,
        name=f"{setup.name}_hold",
    )
    hold_res.metrics = summarize(hold_res, start_ts, end_ts)

    return {
        "setup": setup_res,
        "hold": hold_res,    # the screen's timing benchmark (owner decision 2026-12-07)
        "plain": plain_res,  # superseded matched plain trade: look-ahead for intraday-picked days; not judged
        "candidates": n_candidates,
    }


def load_bars(
    symbols: list[str],
    start: Any,
    end: Any,
    minute_dir: Path = MINUTE_DIR,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Load non-holdout minute bars for `symbols`, returning (bars_by_symbol, missing)."""
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for sym in symbols:
        try:
            bars_by_symbol[sym] = load_minute(sym, start, end, minute_dir=minute_dir)
        except FileNotFoundError:
            missing.append(sym)
    return bars_by_symbol, missing
