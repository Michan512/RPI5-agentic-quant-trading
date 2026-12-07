"""
Walk-forward XGBoost regressor, trading rule, and diagnostics for round 2.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import xgboost

from research.intraday.engine import _CANDIDATE_COLUMNS
from research.intraday.settings import MAX_SLOTS

XGB_PARAMS: dict[str, Any] = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=100,
    tree_method="hist",
    random_state=0,
    n_jobs=6,
)
MIN_TRAIN_MONTHS = 12
TARGET_CLIP = 0.05
ENTRY_THRESHOLD = 0.0025

_TRADE_COLUMNS = list(_CANDIDATE_COLUMNS) + ["pred", "decision_minute"]


def walk_forward(
    rows: pd.DataFrame,
    feature_cols: list[str],
    first_month: str | pd.Timestamp,
    last_month: str | pd.Timestamp,
    params: dict[str, Any] = XGB_PARAMS,
    min_train_months: int = MIN_TRAIN_MONTHS,
    progress: Callable[[str], None] | None = None,
) -> pd.Series:
    """Expanding-window monthly walk-forward XGBoost predictions."""
    preds = pd.Series(np.nan, index=rows.index, dtype=float)
    if rows.empty:
        return preds

    m_start = pd.Timestamp(first_month).to_period("M").to_timestamp()
    m_end = pd.Timestamp(last_month).to_period("M").to_timestamp()
    months = pd.date_range(m_start, m_end, freq="MS")

    row_dates = pd.to_datetime(rows["date"])
    row_months = row_dates.dt.to_period("M").dt.to_timestamp()
    valid_target = rows["target"].notna() & np.isfinite(rows["target"])

    for m in months:
        pred_mask = row_months == m
        if not bool(pred_mask.any()):
            continue

        train_mask = (row_dates < m) & valid_target
        if not bool(train_mask.any()):
            continue
        if int(row_months.loc[train_mask].nunique()) < min_train_months:
            continue

        X_train = rows.loc[train_mask, feature_cols]
        y_train = rows.loc[train_mask, "target"].clip(-TARGET_CLIP, TARGET_CLIP)

        reg = xgboost.XGBRegressor(**params)
        reg.fit(X_train, y_train)
        preds.loc[pred_mask] = reg.predict(rows.loc[pred_mask, feature_cols])

        if progress is not None:
            progress(f"{m.strftime('%Y-%m')} trained on {int(train_mask.sum())} rows")

    return preds


def select_trades(
    rows: pd.DataFrame,
    preds: pd.Series,
    threshold: float = ENTRY_THRESHOLD,
    max_slots: int = MAX_SLOTS,
) -> pd.DataFrame:
    """Apply the fixed trading rule and slot cap to walk-forward predictions."""
    if rows.empty:
        return pd.DataFrame(columns=_TRADE_COLUMNS)

    aligned = preds.reindex(rows.index)
    mask = (
        (aligned > threshold)
        & np.isfinite(rows["entry_price"])
        & np.isfinite(rows["exit_price"])
    )
    if not bool(mask.any()):
        return pd.DataFrame(columns=_TRADE_COLUMNS)

    df = rows.loc[mask].copy()
    df["pred"] = aligned.loc[mask].astype(float)

    # At most one trade per (date, symbol): its earliest qualifying decision time.
    df = df.sort_values(
        by=["date", "symbol", "decision_minute"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["date", "symbol"], keep="first")

    # Earlier decision times take slots first; ties broken by higher prediction, then symbol.
    df = df.sort_values(
        by=["date", "decision_minute", "pred", "symbol"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    df = df.groupby("date", sort=False).head(max_slots).reset_index(drop=True)

    return pd.DataFrame(
        {
            "date": df["date"],
            "symbol": df["symbol"],
            "entry_time": df["entry_time"],
            "entry_price": df["entry_price"].astype(float),
            "exit_time": df["exit_time"],
            "exit_price": df["exit_price"].astype(float),
            "reason": df["exit_reason"],
            "plain_entry_price": np.nan,
            "plain_exit_price": np.nan,
            "pred": df["pred"],
            "decision_minute": df["decision_minute"].astype(int),
        },
        columns=_TRADE_COLUMNS,
    )


def rank_ic_by_month(rows: pd.DataFrame, preds: pd.Series) -> pd.Series:
    """Monthly Spearman rank correlation between predictions and realised target."""
    if rows.empty:
        return pd.Series(dtype=float)

    aligned = preds.reindex(rows.index)
    valid = np.isfinite(aligned) & np.isfinite(rows["target"])
    if not bool(valid.any()):
        return pd.Series(dtype=float)

    df = pd.DataFrame(
        {
            "month": pd.to_datetime(rows.loc[valid, "date"]).dt.to_period("M").dt.to_timestamp(),
            "pred": aligned.loc[valid].astype(float),
            "target": rows.loc[valid, "target"].astype(float),
        }
    )

    ics: dict[pd.Timestamp, float] = {}
    for month, grp in df.groupby("month", sort=True):
        if len(grp) < 2 or grp["pred"].nunique() < 2 or grp["target"].nunique() < 2:
            ics[month] = float("nan")
        else:
            res = spearmanr(grp["pred"], grp["target"])
            ics[month] = float(res.statistic)

    return pd.Series(ics, dtype=float).sort_index()


def bucket_returns(rows: pd.DataFrame, preds: pd.Series) -> dict[str, Any]:
    """Mean realised target and counts for top 1%, top 10%, bottom 10%, and all rows."""
    aligned = preds.reindex(rows.index) if not rows.empty else pd.Series(dtype=float)
    valid = (
        (np.isfinite(aligned) & np.isfinite(rows["target"]))
        if not rows.empty
        else pd.Series(dtype=bool)
    )
    if not bool(valid.any()):
        return {
            "top_1pct_mean": float("nan"),
            "top_10pct_mean": float("nan"),
            "bottom_10pct_mean": float("nan"),
            "all_mean": float("nan"),
            "top_1pct_count": 0,
            "top_10pct_count": 0,
            "bottom_10pct_count": 0,
            "all_count": 0,
        }

    p = aligned.loc[valid].to_numpy(dtype=float)
    y = rows.loc[valid, "target"].to_numpy(dtype=float)

    q99 = float(np.quantile(p, 0.99))
    q90 = float(np.quantile(p, 0.90))
    q10 = float(np.quantile(p, 0.10))

    m_top1 = p >= q99
    m_top10 = p >= q90
    m_bot10 = p <= q10

    return {
        "top_1pct_mean": float(np.mean(y[m_top1])),
        "top_10pct_mean": float(np.mean(y[m_top10])),
        "bottom_10pct_mean": float(np.mean(y[m_bot10])),
        "all_mean": float(np.mean(y)),
        "top_1pct_count": int(np.sum(m_top1)),
        "top_10pct_count": int(np.sum(m_top10)),
        "bottom_10pct_count": int(np.sum(m_bot10)),
        "all_count": int(len(y)),
    }
