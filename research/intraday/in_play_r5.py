"""
Long + short walk-forward XGBoost model, Rule 201 / ETB filters, stop-aware
trade returns, and portfolio simulation for round 5 ("stocks in play").
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import xgboost

from deploy.fetch_in_play import GAP_DAYS
from research.intraday import in_play as IP
from research.intraday import in_play_r4 as R4
from research.intraday.engine import IntradayResult
from research.intraday.settings import (
    FEE_BPS,
    INITIAL_CASH,
    MAX_SLOTS,
    SLIPPAGE_BPS,
    SLOT_FRACTION,
)

VERSION = "inplay_r5_ls_0952"
HHMM = "0952"
ENTRY_COL = "entry_0952"
TARGET_COL = "target_0952"
SPREAD_TIME = "09:36"
ENTRY_TIME = "09:52"

NET_THRESHOLD = 0.0005
STOP_MULT = 1.10
SSR_DROP = 0.10
ETB_MIN_DOLLAR_VOL = 20e6
ADV_DAYS = 20

EARLY_FIRST_MIN = 570    # 09:30
EARLY_LAST_MIN = 575     # 09:35
LATE_FIRST_MIN = 576     # 09:36
LATE_LAST_MIN = 591      # 09:51
STOP_FIRST_MIN = 593     # 09:53
STOP_LAST_MIN = 954      # 15:54

FEATURE_COLUMNS: list[str] = list(R4.FEATURE_COLUMNS)

_FLAG_COLUMNS = ["date", "symbol", "adv20", "ssr_prior", "prev_adj_close"]
_PICK_COLUMNS = ["date", "symbol", "side", "pred", "edge"]


def _norm_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.tz_localize(None).dt.normalize()


def daily_flags(
    daily: pd.DataFrame,
    calendar: pd.DatetimeIndex | pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute causal prior-day shortability flags per (date, symbol).

    Returns columns [date, symbol, adv20, ssr_prior, prev_adj_close]:
    - adv20: rolling mean of raw close * volume over the 20 previous rows
      within (symbol, seg), min_periods=20.
    - ssr_prior: True if yesterday's adj_low <= 0.90 * adj_close[t-2], or if
      either t-1 or t-2 is not the immediately preceding NYSE session in
      (symbol, seg), or if either price is missing / <= 0.
    - prev_adj_close: adj_close[t-1] when t-1 is the immediately preceding
      NYSE session in (symbol, seg), else NaN.
    """
    if daily is None or daily.empty:
        empty = pd.DataFrame(columns=_FLAG_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        empty["ssr_prior"] = empty["ssr_prior"].astype(bool)
        return empty

    cal_raw = calendar.index if isinstance(calendar, pd.DataFrame) else calendar
    cal_idx = (
        pd.DatetimeIndex(pd.to_datetime(cal_raw))
        .tz_localize(None)
        .normalize()
        .unique()
        .sort_values()
    )
    cal_pos = pd.Series(np.arange(len(cal_idx), dtype=np.int64), index=cal_idx)

    d = daily[["symbol", "date", "close", "volume", "adj_low", "adj_close"]].copy()
    d["symbol"] = d["symbol"].astype(str)
    d["date"] = _norm_dates(d["date"])
    d = d.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)

    gap = d.groupby("symbol", sort=False)["date"].diff().dt.days
    d["seg"] = (gap > GAP_DAYS).groupby(d["symbol"], sort=False).cumsum().astype(np.int64)

    d["_dv"] = (
        pd.to_numeric(d["close"], errors="coerce").to_numpy(dtype=np.float64)
        * pd.to_numeric(d["volume"], errors="coerce").to_numpy(dtype=np.float64)
    )
    grp = d.groupby(["symbol", "seg"], sort=False)
    d["_dv_prev"] = grp["_dv"].shift(1)
    d["adv20"] = (
        d.groupby(["symbol", "seg"], sort=False)["_dv_prev"]
        .rolling(ADV_DAYS, min_periods=ADV_DAYS)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .sort_index()
    )

    d["_pos"] = d["date"].map(cal_pos).to_numpy(dtype=np.float64)
    grp = d.groupby(["symbol", "seg"], sort=False)
    pos = d["_pos"].to_numpy(dtype=np.float64)
    prev_pos = grp["_pos"].shift(1).to_numpy(dtype=np.float64)
    prev2_pos = grp["_pos"].shift(2).to_numpy(dtype=np.float64)

    prev_ok = np.isfinite(pos) & np.isfinite(prev_pos) & (prev_pos == pos - 1.0)
    prev2_ok = prev_ok & np.isfinite(prev2_pos) & (prev2_pos == pos - 2.0)

    prev_adj_low = pd.to_numeric(grp["adj_low"].shift(1), errors="coerce").to_numpy(
        dtype=np.float64
    )
    prev_adj_close_raw = pd.to_numeric(
        grp["adj_close"].shift(1), errors="coerce"
    ).to_numpy(dtype=np.float64)
    prev2_adj_close = pd.to_numeric(
        grp["adj_close"].shift(2), errors="coerce"
    ).to_numpy(dtype=np.float64)

    prev_adj_close = np.where(prev_ok, prev_adj_close_raw, np.nan)
    prices_ok = (
        np.isfinite(prev_adj_low)
        & (prev_adj_low > 0.0)
        & np.isfinite(prev2_adj_close)
        & (prev2_adj_close > 0.0)
    )
    triggered = prev_adj_low <= (1.0 - SSR_DROP) * prev2_adj_close
    ssr_prior = np.where(prev2_ok & prices_ok, triggered, True)

    d["ssr_prior"] = ssr_prior.astype(bool)
    d["prev_adj_close"] = prev_adj_close
    return d[_FLAG_COLUMNS]


def short_ok(rows: pd.DataFrame) -> pd.Series:
    """Boolean mask of rows eligible to be shorted as of 09:51 (using data through 09:35)."""
    if rows.empty:
        return pd.Series(dtype=bool, index=rows.index)

    hs = pd.to_numeric(rows["half_spread_0936"], errors="coerce").to_numpy(dtype=np.float64)
    adv20 = pd.to_numeric(rows["adv20"], errors="coerce").to_numpy(dtype=np.float64)
    ssr_prior = rows["ssr_prior"].fillna(True).astype(bool).to_numpy()
    prev_c = pd.to_numeric(rows["prev_adj_close"], errors="coerce").to_numpy(dtype=np.float64)
    n_early = pd.to_numeric(rows["n_early"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    low_early = pd.to_numeric(rows["low_early"], errors="coerce").to_numpy(dtype=np.float64)

    ok = (
        np.isfinite(hs)
        & np.isfinite(adv20)
        & (adv20 >= ETB_MIN_DOLLAR_VOL)
        & (~ssr_prior)
        & np.isfinite(prev_c)
        & (prev_c > 0.0)
        & (n_early > 0.0)
        & np.isfinite(low_early)
        & (low_early > (1.0 - SSR_DROP) * prev_c)
    )
    return pd.Series(ok, index=rows.index, dtype=bool)


def late_ssr(rows: pd.DataFrame) -> pd.Series:
    """Boolean mask of rows that trigger Rule 201 during 09:36..09:51."""
    if rows.empty:
        return pd.Series(dtype=bool, index=rows.index)

    prev_c = pd.to_numeric(rows["prev_adj_close"], errors="coerce").to_numpy(dtype=np.float64)
    low_late = pd.to_numeric(rows["low_late"], errors="coerce").to_numpy(dtype=np.float64)
    hit = (
        np.isfinite(prev_c)
        & (prev_c > 0.0)
        & np.isfinite(low_late)
        & (low_late <= (1.0 - SSR_DROP) * prev_c)
    )
    return pd.Series(hit, index=rows.index, dtype=bool)


def expected_cost(rows: pd.DataFrame) -> pd.Series:
    """Round-trip expected cost as a fraction, using 09:36 half-spread when finite."""
    if rows.empty:
        return pd.Series(dtype=float, index=rows.index)

    hs = pd.to_numeric(rows["half_spread_0936"], errors="coerce").to_numpy(dtype=np.float64)
    eff_hs = np.where(
        np.isfinite(hs),
        np.maximum(float(SLIPPAGE_BPS), hs),
        float(IP.FALLBACK_HALF_SPREAD_BPS),
    )
    c = (float(FEE_BPS) + eff_hs + float(FEE_BPS + SLIPPAGE_BPS)) / 1e4
    return pd.Series(c, index=rows.index, dtype=float)


def walk_forward(
    rows: pd.DataFrame,
    first_month: str | pd.Timestamp,
    last_month: str | pd.Timestamp,
    params: dict[str, Any] | None = None,
    min_train_months: int | None = None,
    done: dict[str, pd.Series] | None = None,
    on_month: Callable[[dict[str, pd.Series]], None] | None = None,
) -> pd.Series:
    """Expanding-window monthly walk-forward XGBoost predictions on plain target_0952."""
    xgb_params = IP.XGB_PARAMS if params is None else params
    min_months = IP.MIN_TRAIN_MONTHS if min_train_months is None else min_train_months

    preds = pd.Series(np.nan, index=rows.index, dtype=float)
    if rows.empty:
        return preds

    cache = done if done is not None else {}
    m_start = pd.Timestamp(first_month).to_period("M").to_timestamp()
    m_end = pd.Timestamp(last_month).to_period("M").to_timestamp()
    months = pd.date_range(m_start, m_end, freq="MS")

    row_dates = pd.to_datetime(rows["date"])
    row_months = row_dates.dt.to_period("M").dt.to_timestamp()
    valid_target = np.isfinite(rows[TARGET_COL])

    for m in months:
        m_str = m.strftime("%Y-%m")
        if m_str in cache:
            cached_s = cache[m_str]
            preds.loc[cached_s.index] = cached_s.to_numpy(dtype=float)
            continue

        pred_mask = row_months == m
        if not bool(pred_mask.any()):
            continue

        train_mask = (row_dates < m) & valid_target
        if not bool(train_mask.any()):
            continue
        if int(row_months.loc[train_mask].nunique()) < min_months:
            continue

        X_train = rows.loc[train_mask, FEATURE_COLUMNS]
        y_train = rows.loc[train_mask, TARGET_COL].clip(-IP.TARGET_CLIP, IP.TARGET_CLIP)

        reg = xgboost.XGBRegressor(**xgb_params)
        reg.fit(X_train, y_train)
        month_preds = pd.Series(
            reg.predict(rows.loc[pred_mask, FEATURE_COLUMNS]),
            index=rows.index[pred_mask],
            dtype=float,
        )
        preds.loc[pred_mask] = month_preds
        cache[m_str] = month_preds
        if on_month is not None:
            on_month(cache)

    return preds


def pick_ls(
    rows: pd.DataFrame,
    preds: pd.Series,
    threshold: float = NET_THRESHOLD,
    max_slots: int = MAX_SLOTS,
    top_rank: int = IP.TRADE_TOP,
) -> tuple[pd.DataFrame, int]:
    """
    Pick up to max_slots long/short trades per day without looking at entry_0952.

    Returns (picks_df, late_drops), where picked shorts triggering late Rule 201
    (09:36..09:51) are dropped without replacement.
    """
    if rows.empty:
        empty = pd.DataFrame(columns=_PICK_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty, 0

    aligned = preds.reindex(rows.index)
    base_mask = (rows["rank"] <= top_rank) & np.isfinite(aligned)
    if not bool(base_mask.any()):
        empty = pd.DataFrame(columns=_PICK_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty, 0

    sub = rows.loc[base_mask].copy()
    p = aligned.loc[base_mask].to_numpy(dtype=np.float64)
    c = expected_cost(sub).to_numpy(dtype=np.float64)
    sok = short_ok(sub).to_numpy(dtype=bool)
    lssr = late_ssr(sub).to_numpy(dtype=bool)

    long_edge = p - c
    short_edge = np.where(sok, -p - c, -np.inf)
    is_short = short_edge > long_edge
    edge = np.where(is_short, short_edge, long_edge)
    side = np.where(is_short, "short", "long")

    keep = edge > threshold
    if not np.any(keep):
        empty = pd.DataFrame(columns=_PICK_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty, 0

    cand = pd.DataFrame(
        {
            "date": _norm_dates(sub.loc[keep, "date"]).to_numpy(),
            "symbol": sub.loc[keep, "symbol"].astype(str).to_numpy(),
            "side": side[keep],
            "pred": p[keep],
            "edge": edge[keep],
            "_late_ssr": lssr[keep],
        }
    )
    cand = cand.sort_values(
        by=["date", "edge", "symbol"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    picked = cand.groupby("date", sort=False).head(max_slots)

    drop_mask = (picked["side"] == "short") & picked["_late_ssr"]
    late_drops = int(drop_mask.sum())
    kept = picked.loc[~drop_mask, _PICK_COLUMNS].reset_index(drop=True)
    return kept, late_drops


def trade_returns(
    trades: pd.DataFrame,
    cost_multiplier: float = 1.0,
    use_stop: bool = True,
) -> pd.DataFrame:
    """
    Compute per-trade net returns and exit reasons for long and short trades.

    Picks without a finite positive entry_price are skipped.
    """
    out = trades.copy()
    if out.empty:
        out["ret"] = pd.Series(dtype=np.float64, index=out.index)
        out["exit_reason"] = pd.Series(dtype=object, index=out.index)
        return out

    entry_px = pd.to_numeric(out["entry_price"], errors="coerce").to_numpy(dtype=np.float64)
    valid_entry = np.isfinite(entry_px) & (entry_px > 0.0)
    out = out.loc[valid_entry].copy()
    if out.empty:
        out["ret"] = pd.Series(dtype=np.float64, index=out.index)
        out["exit_reason"] = pd.Series(dtype=object, index=out.index)
        return out

    entry = pd.to_numeric(out["entry_price"], errors="coerce").to_numpy(dtype=np.float64)
    exit_px = pd.to_numeric(out["exit_price"], errors="coerce").to_numpy(dtype=np.float64)
    exit_kind = out["exit_kind"].astype(str).to_numpy()
    stop_fill = pd.to_numeric(out["stop_fill"], errors="coerce").to_numpy(dtype=np.float64)
    side = out["side"].astype(str).to_numpy()
    ce = (
        pd.to_numeric(out["entry_cost_bps"], errors="coerce").to_numpy(dtype=np.float64)
        * float(cost_multiplier)
        / 1e4
    )
    cx = (
        pd.to_numeric(out["exit_cost_bps"], errors="coerce").to_numpy(dtype=np.float64)
        * float(cost_multiplier)
        / 1e4
    )

    ret = np.full(len(out), np.nan, dtype=np.float64)
    reason = exit_kind.copy()

    is_long = side == "long"
    if np.any(is_long):
        ret[is_long] = (
            exit_px[is_long] / entry[is_long] * (1.0 - cx[is_long]) / (1.0 + ce[is_long])
            - 1.0
        )

    is_short = side == "short"
    if np.any(is_short):
        has_stop = np.isfinite(stop_fill) if use_stop else np.zeros(len(out), dtype=bool)
        m_stop = is_short & has_stop
        m_flat = is_short & (~has_stop) & (exit_kind == "flat")
        m_later = is_short & (~has_stop) & (exit_kind == "later_day")
        m_loss = is_short & (~has_stop) & (exit_kind == "total_loss")

        if np.any(m_stop):
            ret[m_stop] = (1.0 - ce[m_stop]) - (
                stop_fill[m_stop] / entry[m_stop]
            ) * (1.0 + ce[m_stop])
            reason[m_stop] = "stop"
        if np.any(m_flat):
            ret[m_flat] = (1.0 - ce[m_flat]) - (
                exit_px[m_flat] / entry[m_flat]
            ) * (1.0 + cx[m_flat])
            reason[m_flat] = "flat"
        if np.any(m_later):
            ret[m_later] = (1.0 - ce[m_later]) - (
                exit_px[m_later] / entry[m_later]
            ) * (1.0 + ce[m_later])
            reason[m_later] = "later_day"
        if np.any(m_loss):
            ret[m_loss] = -1.0
            reason[m_loss] = "total_loss"

    out["ret"] = ret
    out["exit_reason"] = reason
    return out


def _apply_ruin_floor(daily_returns: pd.Series) -> pd.Series:
    """From the first day with daily <= -1.0, set that day to -1.0 and later days to 0.0."""
    out = daily_returns.astype(float).copy()
    arr = out.to_numpy(dtype=np.float64)
    ruined = np.flatnonzero(arr <= -1.0)
    if len(ruined) > 0:
        first = int(ruined[0])
        arr[first] = -1.0
        if first + 1 < len(arr):
            arr[first + 1 :] = 0.0
        out.iloc[:] = arr
    return out


def simulate_ls(
    trades_with_ret: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    name: str = "",
    initial_cash: float = INITIAL_CASH,
) -> IntradayResult:
    """Simulate daily-compounding 25%-slot long/short trades with a zero-equity floor."""
    sess = pd.DatetimeIndex(sessions, name="date").sort_values()
    sess_set = set(sess)

    df = trades_with_ret.copy()
    if not df.empty:
        df["date"] = _norm_dates(df["date"])
        bad_dates = set(df["date"]) - sess_set
        if bad_dates:
            raise ValueError(f"Trade date(s) not in sessions: {sorted(bad_dates)[:5]}")
        counts = df.groupby("date").size()
        if (counts > MAX_SLOTS).any():
            bad = counts[counts > MAX_SLOTS]
            raise ValueError(f"Date(s) exceed MAX_SLOTS={MAX_SLOTS}: {bad.to_dict()}")

    if df.empty or len(sess) == 0:
        daily_returns = pd.Series(0.0, index=sess, dtype=float)
        costs_bps = 0.0
    else:
        daily_sum = df.groupby("date")["ret"].sum()
        daily_returns = _apply_ruin_floor(
            (SLOT_FRACTION * daily_sum).reindex(sess, fill_value=0.0)
        )
        if "entry_cost_bps" in df.columns and "exit_cost_bps" in df.columns:
            costs_bps = float((df["entry_cost_bps"].mean() + df["exit_cost_bps"].mean()) * 0.5)
        else:
            costs_bps = 0.0

    daily_returns.index.name = "date"
    equity = initial_cash * (1.0 + daily_returns).cumprod()
    equity.index.name = "date"

    return IntradayResult(
        name=name,
        equity=equity,
        daily_returns=daily_returns,
        trades=df.reset_index(drop=True),
        costs_bps_per_side=costs_bps,
    )


def without_best_ls(
    trades_with_ret: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    n: int = 10,
    name: str = "",
) -> IntradayResult:
    """Zero the n largest trade returns and re-run simulate_ls."""
    if trades_with_ret.empty or n <= 0:
        return simulate_ls(trades_with_ret, sessions, name=name)

    t = trades_with_ret.copy()
    best_idx = t["ret"].nlargest(min(n, len(t))).index
    t.loc[best_idx, "ret"] = 0.0
    return simulate_ls(t, sessions, name=name)


def matched_basket(
    rows: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    long_share: float,
    short_share: float,
    long_costs: tuple[float, float],
    short_costs: tuple[float, float],
    mult: float = 1.0,
) -> IntradayResult:
    """
    Equal-weight daily long and short candidate baskets scaled to the model's period shares.

    Short basket includes only rank <= 20 rows with finite entry_0952 > 0, short_ok,
    and not late_ssr, with stops and total losses applied via trade_returns.
    """
    sess = pd.DatetimeIndex(sessions, name="date").sort_values()
    if rows.empty or len(sess) == 0:
        daily_returns = pd.Series(0.0, index=sess, dtype=float)
        daily_returns.index.name = "date"
        equity = INITIAL_CASH * (1.0 + daily_returns).cumprod()
        equity.index.name = "date"
        return IntradayResult(
            name="matched_basket",
            equity=equity,
            daily_returns=daily_returns,
            trades=pd.DataFrame(columns=["date", "symbol", "side", "ret"]),
            costs_bps_per_side=0.0,
        )

    r_dates = _norm_dates(rows["date"])
    entry_vals = pd.to_numeric(rows[ENTRY_COL], errors="coerce")
    valid = (
        (rows["rank"] <= IP.TRADE_TOP)
        & np.isfinite(entry_vals)
        & (entry_vals > 0.0)
        & r_dates.isin(set(sess))
    )

    if not bool(valid.any()):
        daily_returns = pd.Series(0.0, index=sess, dtype=float)
    else:
        sub = rows.loc[valid].copy()
        sub["date"] = r_dates.loc[valid]
        long_entry_bps, long_exit_bps = long_costs
        short_entry_bps, short_exit_bps = short_costs

        long_in = pd.DataFrame(
            {
                "date": sub["date"],
                "side": "long",
                "entry_price": sub[ENTRY_COL],
                "exit_price": sub["exit_price"],
                "exit_kind": sub["exit_kind"],
                "stop_fill": np.nan,
                "entry_cost_bps": float(long_entry_bps),
                "exit_cost_bps": float(long_exit_bps),
            }
        )
        long_ret = trade_returns(long_in, cost_multiplier=mult, use_stop=False)
        long_mean = long_ret.groupby("date")["ret"].mean().reindex(sess, fill_value=0.0)

        short_mask = short_ok(sub) & (~late_ssr(sub))
        if bool(short_mask.any()):
            ssub = sub.loc[short_mask]
            short_in = pd.DataFrame(
                {
                    "date": ssub["date"],
                    "side": "short",
                    "entry_price": ssub[ENTRY_COL],
                    "exit_price": ssub["exit_price"],
                    "exit_kind": ssub["exit_kind"],
                    "stop_fill": ssub["stop_fill"],
                    "entry_cost_bps": float(short_entry_bps),
                    "exit_cost_bps": float(short_exit_bps),
                }
            )
            short_ret = trade_returns(short_in, cost_multiplier=mult, use_stop=True)
            short_mean = short_ret.groupby("date")["ret"].mean().reindex(sess, fill_value=0.0)
        else:
            short_mean = pd.Series(0.0, index=sess, dtype=float)

        daily_returns = _apply_ruin_floor(
            (float(long_share) * long_mean + float(short_share) * short_mean).astype(float)
        )

    daily_returns.index.name = "date"
    equity = INITIAL_CASH * (1.0 + daily_returns).cumprod()
    equity.index.name = "date"
    return IntradayResult(
        name="matched_basket",
        equity=equity,
        daily_returns=daily_returns,
        trades=pd.DataFrame(columns=["date", "symbol", "side", "ret"]),
        costs_bps_per_side=0.0,
    )
