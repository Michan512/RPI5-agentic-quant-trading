"""
Cost-aware walk-forward XGBoost model and trade selection for round 4 ("stocks in play").
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import xgboost

from research.intraday import in_play as IP
from research.intraday.settings import FEE_BPS, SLIPPAGE_BPS

VERSION = "inplay_r4_net_0952"
HHMM = "0952"
ENTRY_COL = "entry_0952"
TARGET_COL = "target_net_0952"
SPREAD_TIME = "09:36"
ENTRY_TIME = "09:52"
NET_THRESHOLD = 0.0005

SPREAD_FEATURES: list[str] = ["half_spread_0936", "log_quotes_0936"]
FEATURE_COLUMNS: list[str] = IP.FEATURE_COLUMNS + SPREAD_FEATURES


def add_spread_features(rows: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Keep rank <= TRADE_TOP rows and attach 09:36 spread features from quotes."""
    out = rows.loc[rows["rank"] <= IP.TRADE_TOP].copy()
    if out.empty:
        out["half_spread_0936"] = pd.Series(dtype=float, index=out.index)
        out["log_quotes_0936"] = pd.Series(dtype=float, index=out.index)
        return out

    orig_index = out.index
    out["date"] = IP._norm_dates(out["date"])
    out["symbol"] = out["symbol"].astype(str)

    q = quotes.loc[
        quotes["entry_time"].astype(str) == SPREAD_TIME,
        ["date", "symbol", "n_quotes", "median_half_spread_bps"],
    ].copy()
    q["date"] = IP._norm_dates(q["date"])
    q["symbol"] = q["symbol"].astype(str)
    q = q.drop_duplicates(subset=["date", "symbol"], keep="last")

    merged = out.merge(q, on=["date", "symbol"], how="left")
    merged.index = orig_index

    missing_mask = merged["n_quotes"].isna()
    if bool(missing_mask.any()):
        missing = merged.loc[missing_mask, ["date", "symbol"]].head(5).to_dict("records")
        raise ValueError(f"Missing quote rows for entry_time={SPREAD_TIME}: {missing}")

    nq = merged["n_quotes"].to_numpy(dtype=np.float64)
    med = merged["median_half_spread_bps"].to_numpy(dtype=np.float64)
    valid_spread = (nq > 0) & np.isfinite(med)

    merged["half_spread_0936"] = np.where(valid_spread, med, np.nan)
    merged["log_quotes_0936"] = np.log1p(nq)
    return merged.drop(columns=["n_quotes", "median_half_spread_bps"])


def add_net_target(rows: pd.DataFrame) -> pd.DataFrame:
    """Compute after-cost 09:52-to-15:55 target using 09:36 spread as entry cost proxy."""
    out = rows.copy()
    if out.empty:
        out["train_entry_cost_bps"] = pd.Series(dtype=float, index=out.index)
        out[TARGET_COL] = pd.Series(dtype=float, index=out.index)
        return out

    hs = out["half_spread_0936"].to_numpy(dtype=np.float64)
    eff_hs = np.where(
        np.isfinite(hs),
        np.maximum(float(SLIPPAGE_BPS), hs),
        float(IP.FALLBACK_HALF_SPREAD_BPS),
    )
    entry_bps = float(FEE_BPS) + eff_hs
    exit_bps = float(FEE_BPS + SLIPPAGE_BPS)

    entry_px = out[ENTRY_COL].to_numpy(dtype=np.float64)
    exit_px = out["exit_price"].to_numpy(dtype=np.float64)
    valid = np.isfinite(entry_px) & (entry_px > 0) & np.isfinite(exit_px)

    net_ret = np.full(len(out), np.nan, dtype=np.float64)
    net_ret[valid] = (
        exit_px[valid]
        / entry_px[valid]
        * (1.0 - exit_bps / 1e4)
        / (1.0 + entry_bps[valid] / 1e4)
        - 1.0
    )

    out["train_entry_cost_bps"] = entry_bps
    out[TARGET_COL] = net_ret
    return out


def walk_forward(
    rows: pd.DataFrame,
    first_month: str | pd.Timestamp,
    last_month: str | pd.Timestamp,
    params: dict[str, Any] | None = None,
    min_train_months: int | None = None,
    done: dict[str, pd.Series] | None = None,
    on_month: Callable[[dict[str, pd.Series]], None] | None = None,
) -> pd.Series:
    """Expanding-window monthly walk-forward XGBoost predictions on net target."""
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


def pick(rows: pd.DataFrame, preds: pd.Series) -> pd.DataFrame:
    """Select up to MAX_SLOTS picks per day from rank <= 20 with pred > NET_THRESHOLD."""
    return IP.pick(rows, preds, ENTRY_COL, threshold=NET_THRESHOLD)
